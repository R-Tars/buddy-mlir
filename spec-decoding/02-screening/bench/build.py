"""Generate and cross-compile the Qwen4 K3 kernel benchmark."""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

from buddy.compiler.graph.transform import k3_w4

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools/buddy-codegen"))

import compile_pipeline  # noqa: E402

OUT = Path(sys.argv[1]).resolve()
OVERLAP = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
BUILD = REPO / "build-riscv/qwen4_moe-k3_w4g32"
MLIR = BUILD / "models/qwen4_moe/k3_kernels-w4g32.mlir"
names = set(re.findall(r"func.func @(\w+)", MLIR.read_text()))
WIDTHS = (1, 2, 3, 4, 8)
expert_counts = json.loads(OVERLAP.read_text())["all"]


def moe(width):
    spec = k3_w4.moe_spec(width, 2048, 512, 256, 8, 8, shared=True, ime=True)
    spec["router_bf16"] = True
    spec["name"] += "_rb"
    return spec


def gdr(width):
    return k3_w4.gdr_spec(width, 16, 32, 128, 128, 8, 1e-6)


def dense(width):
    return k3_w4.kernel_spec("multi", width, 2048, [8192, 4096], False, 8)


for constructor in (moe, gdr, dense):
    assert constructor(1)["name"] in names
specs = [make(w) for make in (moe, gdr) for w in WIDTHS]
specs += [dense(w) for w in (1, 4, 8)]

commands = subprocess.check_output(
    ["ninja", "-C", str(BUILD), "-t", "commands", "qwen4_moe_rax"],
    text=True,
).splitlines()
pipeline_cmd = next(line for line in commands if "--compile-all" in line)
attrs = next(
    x.split("=", 1)[1]
    for x in shlex.split(pipeline_cmd)
    if x.startswith("--llc-attrs=")
)
runtime_cmd = next(line for line in commands if "BuddyThreadPool.c" in line)
clang_and_flags = shlex.split(runtime_cmd.split(" && ", 1)[1])[:4]
assert clang_and_flags[1].startswith("--target=riscv64")
assert clang_and_flags[2].startswith("--sysroot=")
assert clang_and_flags[3].startswith("--gcc-toolchain=")
llvm_bin = str(REPO / "llvm/build/bin")
buddy_opt = str(BUILD / "bin/buddy-opt")

for part, pipeline in (("main", "kernels_a100"), ("ime", "kernels_ime")):
    mlir = OUT / f"{part}.mlir"
    mlir.write_text(k3_w4.gen_kernels(specs, part))
    compile_pipeline.run_pipeline(
        compile_pipeline.build_stages(pipeline, 8, attrs, "w4g32", arena=True),
        str(mlir),
        str(OUT / f"{part}.o"),
        buddy_opt,
        llvm_bin,
    )

with (OUT / "kernels.h").open("w") as header:
    header.write("/* Generated from the Qwen4 kernel specifications. */\n")
    for kind, make, widths, signature in (
        ("moe", moe, WIDTHS, "M2 *, M2 *, M1 *, M1 *, M1 *, M1 *"),
        (
            "gdr",
            gdr,
            WIDTHS,
            "GdrResult *, M2 *, M2 *, M2 *, M2 *, M2 *, M4 *, M2 *, M1 *",
        ),
        ("dense", dense, (1, 4, 8), "DenseResult *, M2 *, M1 *"),
    ):
        symbols = ["_mlir_ciface_" + make(w)["name"] for w in widths]
        for symbol in symbols:
            header.write(f"extern void {symbol}({signature});\n")
        header.write(f"static {kind.title()}Fn const {kind}_funcs[] = {{")
        header.write(", ".join(symbols) + "};\n")
    counts = ", ".join(str(round(expert_counts[str(w)])) for w in WIDTHS)
    header.write(f"static const int routed_experts[] = {{{counts}}};\n")

sources = Path(__file__).resolve().parent
subprocess.run(
    [
        *clang_and_flags,
        "-O2",
        "-march=rv64gcv_zfh_zvfh",
        "-fopenmp",
        "-c",
        "-I",
        str(OUT),
        str(sources / "driver.c"),
        "-o",
        str(OUT / "driver.o"),
    ],
    check=True,
)
subprocess.run(
    [
        *clang_and_flags,
        "-O2",
        "-fPIC",
        "-march=rv64gcv_zfh_zvfh",
        str(OUT / "driver.o"),
        str(OUT / "main.o"),
        str(OUT / "ime.o"),
        str(sources / "pack.c"),
        str(REPO / "runtime/threadpool/BuddyThreadPool.c"),
        str(REPO / "runtime/spacemit/BuddySpacemitTcm.c"),
        str(REPO / "runtime/arena/BuddyArena.c"),
        "-lpthread",
        "-lm",
        "-ldl",
        "-o",
        str(OUT / "qwen4-kernel-bench"),
    ],
    check=True,
)
