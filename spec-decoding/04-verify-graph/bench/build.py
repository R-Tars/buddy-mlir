"""Cross-compile the K3 verify benchmark with the production pipeline."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from buddy.compiler.graph.transform import k3_w4
from fingerprint import REPO, attention_spec

BUILD = REPO / "build-riscv/qwen4_moe-k3_w4g32"
sys.path.insert(0, str(REPO / "tools/buddy-codegen"))
import compile_pipeline  # noqa: E402


def kernels():
    specs = []
    declarations = ["/* Generated from the K3 kernel specifications. */"]

    def add(spec, *types):
        specs.append(spec)
        sym = "_mlir_ciface_" + spec["name"]
        args = ", ".join(f"{ty} *" for ty in types)
        declarations.append(f"extern void {sym}({args});")
        return sym

    state_args = ("M2", "M2", "M2", "M2", "M2", "M4", "M2", "M1")
    shape = (16, 32, 128, 128, 8)
    stock = [
        add(k3_w4.gdr_spec(m, *shape, 1e-6), "GdrResult", *state_args)
        for m in (1, 3)
    ]
    keep = [
        add(k3_w4.gdr_spec(m, *shape, 1e-6, keep_state=True), "M2", *state_args)
        for m in (2, 3, 4)
    ]
    commit = add(k3_w4.gdr_commit_spec(3, *shape), *("M2",) * 4, "M4", "M1")
    conv = []
    for d in (1, 3):
        config = (8192, 4, d, 3 * d, 8)
        one = add(
            k3_w4.conv_spec(1, *config), "GdrResult", "M2", "M4", "M2", "M1"
        )
        many = [
            add(
                k3_w4.conv_spec(m, *config, keep_state=True),
                "M2",
                "M2",
                "M4",
                "M2",
            )
            for m in (2, 3, 4)
        ]
        conv.append(f"  {{{d}, {one}, {{0, 0, {', '.join(many)}}}}},")
    attn = [
        add(
            attention_spec(m),
            "AttnResult",
            "M2",
            "M2",
            "M2",
            "M4",
            "M4",
            "M1",
            "M1",
        )
        for m in (1, 2, 3, 4)
    ]
    declarations += [
        f"static const GdrFn gdr_one = {stock[0]}, gdr_three = {stock[1]};",
        f"static const GdrKeepFn gdr_keep[] = {{0, 0, {', '.join(keep)}}};",
        f"#define gdr_commit {commit}",
        "static const ConvCase conv_cases[] = {",
        *conv,
        "};",
        f"static const AttnFn attn[] = {{0, {', '.join(attn)}}};",
    ]
    return specs, "\n".join(declarations) + "\n"


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    specs, header = kernels()
    commands = subprocess.check_output(
        ["ninja", "-C", str(BUILD), "-t", "commands", "qwen4_moe_rax"],
        text=True,
    ).splitlines()
    pipeline = next(line for line in commands if "--compile-all" in line)
    attrs = next(
        arg.split("=", 1)[1]
        for arg in shlex.split(pipeline)
        if arg.startswith("--llc-attrs=")
    )
    runtime = next(line for line in commands if "BuddyThreadPool.c" in line)
    clang = shlex.split(runtime.split(" && ", 1)[1])[:4]
    assert clang[1].startswith("--target=riscv64")
    assert clang[2].startswith("--sysroot=")
    assert clang[3].startswith("--gcc-toolchain=")
    print(f"Kernels from {k3_w4.__file__}", flush=True)
    mlir, obj = out / "main.mlir", out / "main.o"
    mlir.write_text(k3_w4.gen_kernels(specs))
    compile_pipeline.run_pipeline(
        compile_pipeline.build_stages(
            "kernels_a100", 8, attrs, "w4g32", arena=True
        ),
        str(mlir),
        str(obj),
        str(BUILD / "bin/buddy-opt"),
        str(REPO / "llvm/build/bin"),
    )
    (out / "kernels.h").write_text(header)
    driver = Path(__file__).with_name("driver.c")
    subprocess.run(
        [
            *clang,
            "-O2",
            "-march=rv64gcv_zfh_zvfh",
            "-fPIC",
            "-I",
            str(out),
            str(driver),
            str(obj),
            str(REPO / "runtime/threadpool/BuddyThreadPool.c"),
            str(REPO / "runtime/arena/BuddyArena.c"),
            "-lpthread",
            "-lm",
            "-ldl",
            "-o",
            str(out / "k3-verify-bench"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out.resolve())
