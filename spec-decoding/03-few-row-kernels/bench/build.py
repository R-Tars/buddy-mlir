"""Cross-compile only the few-row K3 microbenchmark and its stock baselines."""

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

from buddy.compiler.graph.transform import k3_w4

REPO = Path(__file__).resolve().parents[3]
BUILD = REPO / "build-riscv/qwen4_moe-k3_w4g32"
sys.path.insert(0, str(REPO / "tools/buddy-codegen"))
import compile_pipeline  # noqa: E402

MOE_WIDTHS = (1, 2, 3, 4, 8)
DENSE_WIDTHS = (1, 2, 3, 4)
DENSE = {
    "qkvz": ("multi", 2048, [8192, 4096], (6, 8)),
    "out": ("plain", 4096, [2048], (8,)),
    "head": ("plain", 2048, [248320], (6, 8)),
    "low_rank": ("plain", 8192, [256], (8,)),
}


def symbol(spec):
    return "_mlir_ciface_" + spec["name"]


def inputs(overlap, ime_dense, k_split_only):
    mlir = BUILD / "models/qwen4_moe/k3_kernels-w4g32.mlir"
    production = set(re.findall(r"func.func @(\w+)", mlir.read_text()))
    expert_counts = json.loads(overlap.read_text())["all"]
    specs = []
    header = [
        "/* Generated from the K3 kernel specifications. */",
        f"#define BENCH_IME_DENSE {int(ime_dense)}",
    ]
    moe = []
    for threads in () if ime_dense or k_split_only else (6, 8):
        names = []
        for width in MOE_WIDTHS:
            spec = k3_w4.moe_spec(
                width,
                2048,
                512,
                256,
                8,
                threads,
                shared=True,
                ime=True,
                few=width > 1,
            )
            spec.update(router_bf16=True, name=spec["name"] + "_rb")
            if width == 1:
                assert spec["name"] in production
            spec["name"] += f"_threads{threads}"
            specs.append(spec)
            names.append(symbol(spec))
            header.append(
                f"extern void {names[-1]}(M2 *, M2 *, M1 *, M1 *, M1 *, M1 *);"
            )
        moe.append(f"  {{{threads}, {{{', '.join(names)}}}}},")
    counts = ", ".join(str(round(expert_counts[str(w)])) for w in MOE_WIDTHS)
    header += [
        "static const MoeCase moe_cases[] = {",
        *moe,
        "};",
        f"static const int routed_experts[] = {{{counts}}};",
    ]

    dense = []
    for label, (kind, k, ns, variants) in DENSE.items():
        if k_split_only and label not in ("out", "low_rank"):
            continue
        cols = [*ns, 0][:2]
        result = "DenseResult" if kind == "multi" else "M2"
        for threads in (6, 8) if ime_dense else variants:
            calls = []
            for width in DENSE_WIDTHS:
                spec = k3_w4.kernel_spec(
                    kind,
                    width,
                    k,
                    ns,
                    False,
                    threads if width > 1 or threads in variants else 8,
                    ime=ime_dense and width > 1,
                    few=width > 1,
                )
                if width == 1:
                    assert spec["name"] in production
                spec["name"] += f"_threads{threads}"
                specs.append(spec)
                header.append(
                    f"extern void {symbol(spec)}({result} *, M2 *, M1 *);"
                )
                calls.append(f"{{.{kind} = {symbol(spec)}}}")
            dense.append(
                f'  {{"{label}", {threads}, {k}, {{{cols[0]}, {cols[1]}}}, '
                f"{{{', '.join(calls)}}}}},"
            )
    header += ["static const DenseCase dense_cases[] = {", *dense, "};"]
    return specs, "\n".join(header) + "\n"


def build(out, overlap, ime_dense, k_split_only=False):
    out.mkdir(parents=True, exist_ok=True)
    specs, header = inputs(overlap, ime_dense, k_split_only)
    commands = subprocess.check_output(
        ["ninja", "-C", str(BUILD), "-t", "commands", "qwen4_moe_rax"],
        text=True,
    ).splitlines()
    pipeline_cmd = next(line for line in commands if "--compile-all" in line)
    attrs = next(
        arg.split("=", 1)[1]
        for arg in shlex.split(pipeline_cmd)
        if arg.startswith("--llc-attrs=")
    )
    runtime_cmd = next(line for line in commands if "BuddyThreadPool.c" in line)
    clang_and_target = shlex.split(runtime_cmd.split(" && ", 1)[1])[:4]
    assert clang_and_target[1].startswith("--target=riscv64")
    assert clang_and_target[2].startswith("--sysroot=")
    assert clang_and_target[3].startswith("--gcc-toolchain=")
    llvm_bin = str(REPO / "llvm/build/bin")
    buddy_opt = str(BUILD / "bin/buddy-opt")
    print(f"Kernels from {k3_w4.__file__}", flush=True)

    for part, pipeline in (("main", "kernels_a100"), ("ime", "kernels_ime")):
        mlir = out / f"{part}.mlir"
        mlir.write_text(k3_w4.gen_kernels(specs, part))
        compile_pipeline.run_pipeline(
            compile_pipeline.build_stages(
                pipeline, 8, attrs, "w4g32", arena=True
            ),
            str(mlir),
            str(out / f"{part}.o"),
            buddy_opt,
            llvm_bin,
        )
    (out / "kernels.h").write_text(header)
    sources = Path(__file__).resolve().parent
    pack = REPO / "spec-decoding/02-screening/bench"
    driver = out / "driver.o"
    common = [*clang_and_target, "-O2", "-march=rv64gcv_zfh_zvfh"]
    subprocess.run(
        [
            *common,
            "-fopenmp",
            "-c",
            "-I",
            str(out),
            "-I",
            str(pack),
            str(sources / "driver.c"),
            "-o",
            str(driver),
        ],
        check=True,
    )
    subprocess.run(
        [
            *common,
            "-fPIC",
            str(driver),
            str(out / "main.o"),
            str(out / "ime.o"),
            str(pack / "pack.c"),
            str(REPO / "runtime/threadpool/BuddyThreadPool.c"),
            str(REPO / "runtime/spacemit/BuddySpacemitTcm.c"),
            str(REPO / "runtime/arena/BuddyArena.c"),
            "-lpthread",
            "-lm",
            "-ldl",
            "-o",
            str(out / "k3-few-bench"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("overlap", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ime-dense", action="store_true")
    mode.add_argument("--k-split-only", action="store_true")
    args = parser.parse_args()
    build(
        args.out.resolve(),
        args.overlap.resolve(),
        args.ime_dense,
        args.k_split_only,
    )
