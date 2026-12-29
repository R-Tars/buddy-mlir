"""Rebuild and hash the stock production and task 006 kernel modules."""

import re
import runpy
from hashlib import sha256
from pathlib import Path

from buddy.compiler.graph.transform import k3_w4

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "build-riscv/qwen4_moe-k3_w4g32/models/qwen4_moe"


def attention_spec(rows, ctx=2048, threads=8):
    return {
        "name": f"k3_attn_m{rows}_h16_kv2_d256_c{ctx}_s0p0625",
        "kind": "attn",
        "m": rows,
        "heads": 16,
        "kv_heads": 2,
        "dim": 256,
        "ctx": ctx,
        "scale": 0.0625,
        "threads": threads,
    }


def production_specs():
    threads, eps = 8, 1e-6
    for rows in (1, 512):
        yield k3_w4.gdr_spec(rows, 16, 32, 128, 128, threads, eps)
        for dilation in (1, 3):
            yield k3_w4.conv_spec(
                rows, 8192, 4, dilation, 3 * dilation, threads
            )
        yield attention_spec(rows)
        yield k3_w4.grms_spec(rows, 4, 2048, eps, threads)
        yield k3_w4.hcmix_spec(rows, 4, 2048, True, threads)
        if rows == 1:
            yield k3_w4.hcmix_spec(rows, 4, 2048, False, threads)
        yield k3_w4.hcpost_spec(rows, 4, 2048, threads)
        yield k3_w4.hcpg_spec(rows, 4, 2048, eps, threads)
        yield k3_w4.qknr_spec(rows, 16, 2, 256, 64, eps, threads)
        yield k3_w4.narrow_spec(rows, 2048, [32, 32], threads)


def fingerprint(spec, part):
    digest = sha256(k3_w4.gen_kernels([spec], part).encode()).hexdigest()
    print(f"{digest}  {spec['name']} {part}")


def main():
    mlir = (DATA / "k3_kernels-w4g32.mlir").read_text()
    kinds = "gdr|conv|attn|grms|hcmix|hcpost|hcpg|qknr|narrow"
    names = set(
        re.findall(rf"func\.func @(k3_(?:{kinds})_m(?:1|512)_\w+)", mlir)
    )
    specs = list(production_specs())
    assert {spec["name"] for spec in specs} == names
    for spec in sorted(specs, key=lambda spec: spec["name"]):
        fingerprint(spec, "main")
    previous = REPO / "spec-decoding/03-few-row-kernels/bench/fingerprint.py"
    for spec in runpy.run_path(str(previous))["baseline_specs"]():
        for part in ("main", "ime"):
            fingerprint(spec, part)


if __name__ == "__main__":
    main()
