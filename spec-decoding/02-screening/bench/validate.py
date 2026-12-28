"""Check pack bytes and emulate the production-shape W=2/3/4 MoE kernels."""

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from buddy.compiler.graph.transform import k3_w4

REPO = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
OVERLAP = Path(sys.argv[2]).resolve()
TEST = REPO / "tests/Python/test_k3_w4_moe_ime.py"
BUDDY_OPT = str(REPO / "build-riscv/qwen4_moe-k3_w4g32/bin/buddy-opt")
OMP_DIR = REPO / "llvm/build/runtimes/runtimes-bins/openmp/runtime/src"
HIDDEN, INTER, EXPERTS = 2048, 512, 256
RNG = np.random.default_rng(1901)
SCALE_BYTES = b"\x00\x1c"

native = OUT / "native-pack.so"
subprocess.run(
    [
        "cc",
        "-O2",
        "-fPIC",
        "-shared",
        str(Path(__file__).with_name("pack.c")),
        "-o",
        str(native),
    ],
    check=True,
)
lib = ctypes.CDLL(str(native))
for fn in (lib.pack_random_rvv, lib.pack_random_ime):
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
    fn.restype = None


def unpack(packed, rows, cols, ime):
    """Invert each packing independently and recover the chosen int4 values."""
    columns = 32 if ime else 128
    groups = rows // 32
    tile_count = cols // columns
    tiles = packed.reshape(tile_count, groups, 18 * columns).view(np.uint8)
    scales = tiles[..., 16 * columns :]
    expected = np.tile(np.frombuffer(SCALE_BYTES, dtype=np.uint8), columns)
    assert np.all(scales == expected)
    pairs = tiles[..., : 16 * columns]
    if ime:
        pairs = pairs.reshape(tile_count, groups, columns, 16).transpose(
            0, 1, 3, 2
        )
    else:
        pairs = pairs.reshape(tile_count, groups, 16, columns)
    low = ((pairs & 15).astype(np.int8) << 4) >> 4
    high = (pairs.view(np.int8) >> 4).astype(np.int8)
    if ime:
        q = np.concatenate((low, high), axis=2)
    else:
        q = np.stack((low, high), axis=3).reshape(
            tile_count, groups, 32, columns
        )
    return q.transpose(1, 2, 0, 3).reshape(rows, cols).astype(np.float32) / 256


def packed_ime_weights(gate_blob, down_blob):
    interleaved = unpack(gate_blob, HIDDEN, 2 * INTER, ime=True)
    blocks = interleaved.reshape(HIDDEN, INTER // 8, 2, 8)
    gate = blocks[:, :, 0, :].reshape(HIDDEN, INTER)
    up = blocks[:, :, 1, :].reshape(HIDDEN, INTER)
    down = unpack(down_blob, INTER, HIDDEN, ime=True)
    return np.ascontiguousarray(
        np.concatenate((gate, up), axis=1).T
    ), np.ascontiguousarray(down.T)


dense = np.empty(k3_w4.packed_bytes(HIDDEN, 8192 + 4096), dtype=np.int8)
lib.pack_random_rvv(dense.ctypes.data, HIDDEN, 8192 + 4096, 5741)
assert np.array_equal(
    dense,
    k3_w4.pack_q4(unpack(dense, HIDDEN, 8192 + 4096, ime=False)),
)
print("RVV packed bytes match pack_q4", flush=True)

gate = np.empty((EXPERTS + 1, HIDDEN * 2 * INTER * 9 // 16), dtype=np.int8)
down = np.empty((EXPERTS + 1, INTER * HIDDEN * 9 // 16), dtype=np.int8)
for expert in range(EXPERTS + 1):
    seed = (expert + 1) * 79
    lib.pack_random_ime(gate[expert].ctypes.data, HIDDEN, 2 * INTER, seed)
    lib.pack_random_ime(down[expert].ctypes.data, INTER, HIDDEN, seed + 1)
for expert in (0, 81, EXPERTS):
    gu, dn = packed_ime_weights(gate[expert], down[expert])
    expect_gu, expect_dn = k3_w4.pack_moe_ime(gu[None], dn[None])
    assert np.array_equal(gate[expert], expect_gu)
    assert np.array_equal(down[expert], expect_dn)
print("IME packed bytes match pack_moe_ime", flush=True)

os.environ["BUDDY_SRC_ROOT"] = str(REPO)
original_args = sys.argv
sys.argv = [str(TEST), BUDDY_OPT, str(OMP_DIR)]
namespace = {}
exec(
    compile(
        TEST.read_text().split("\nHID, INTER, EXPERTS, TOPK =")[0],
        str(TEST),
        "exec",
    ),
    namespace,
)
sys.argv = original_args
namespace["THREADS"] = 8
counts = json.loads(OVERLAP.read_text())["all"]
for width in (2, 3, 4):
    unique = round(counts[str(width)])
    idx = np.array(
        [
            [((row * 8 + k) % unique * 17) % EXPERTS for k in range(8)]
            for row in range(width)
        ]
    )
    assert np.unique(idx).size == unique
    x = RNG.uniform(-0.058, 0.058, size=(width, HIDDEN)).astype(np.float32)
    x[np.arange(width)[:, None], idx] = 1
    router = np.zeros((HIDDEN, EXPERTS), dtype=np.uint16)
    np.fill_diagonal(router, 0x3F80)
    shared_gate = (0.0001 * (np.arange(HIDDEN) % 19 - 9)).astype(np.float32)
    spec = k3_w4.moe_spec(
        width, HIDDEN, INTER, EXPERTS, 8, 8, shared=True, ime=True
    )
    spec = dict(spec, name=spec["name"] + "_rb", router_bf16=True)
    ee = namespace["jit"]([spec], emulate_ime=True)
    (got,) = namespace["call"](
        ee,
        spec["name"],
        1,
        [2],
        x,
        router.view(np.int8).reshape(-1),
        gate.reshape(-1),
        down.reshape(-1),
        shared_gate,
    )
    experts = np.unique(np.append(idx, EXPERTS))
    remapped = np.searchsorted(
        experts, np.column_stack((idx, np.full(width, EXPERTS)))
    )
    unpacked_gate, unpacked_down = zip(
        *(packed_ime_weights(gate[e], down[e]) for e in experts)
    )
    shared_p = 1 / (1 + np.exp(-(x.astype(np.float64) @ shared_gate)))
    weights = np.column_stack((np.full((width, 8), 1 / 8), shared_p))
    want = namespace["ref_moe"](
        x,
        remapped,
        weights,
        np.stack(unpacked_gate),
        np.stack(unpacked_down),
    )
    relative = np.max(np.abs(got - want)) / np.max(np.abs(want))
    print(
        f"MoE W={width}, expert union {unique}, relative max error {relative:.6g}",
        flush=True,
    )
    assert np.isfinite(relative) and relative < 1e-2
