# REQUIRES: transformers-qwen4
# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s

"""Run the unmodified generation loop with and without toy Qwen4 drafts."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from test_qwen4_moe_verify import REPO, build_toy


def main():
    buddy_opt = Path(shutil.which(sys.argv[1])).resolve()
    build = buddy_opt.parent.parent
    omp_dir = Path(sys.argv[2]).resolve()
    source = Path(__file__).parent / "Inputs/qwen4-speculative.cpp"
    with TemporaryDirectory() as temp:
        output, _ = build_toy(Path(temp), buddy_opt, omp_dir)
        generated = output / "generated"
        binary = output / "qwen4_speculative"
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX", "c++")),
                "-std=c++17",
                "-O2",
                f"-I{generated}",
                f"-I{REPO / 'runtime/include'}",
                f"-I{build / 'runtime/include'}",
                f"-I{REPO / 'frontend/Interfaces'}",
                source,
                generated / "ModelSession.cpp",
                build / "lib/libbuddy_runtime_llm.a",
                "-ldl",
                "-o",
                binary,
            ],
            check=True,
        )
        subprocess.run(
            [
                binary,
                output / "model.so",
                output / "arg0-w4g32-f32.data",
                output / "arg0-w4g32-q4.data",
                output / "ngram-q8.data",
                output / "vocab.txt",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()

# CHECK: correct drafts identical (rounds={{[0-9]+}}, accepted={{[0-9]+}}, plain=0)
# CHECK-NEXT: partly wrong drafts identical
# CHECK-NEXT: wrong drafts identical (rounds=32, accepted=0, plain=32)
