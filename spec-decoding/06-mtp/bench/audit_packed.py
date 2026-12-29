"""Match representative checkpoint weights against bytes in the K3 build."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from buddy.compiler.graph.transform.k3_w4 import (
    bf16_bytes,
    pack_moe_ime,
    pack_q4,
)
from safetensors import safe_open
from targets_q4 import write_json


def packed_arguments(directory):
    forward = (directory / "forward_decode-w4g32.mlir").read_text()
    graph = (directory / "subgraph0_decode-w4g32.mlir").read_text()
    args = re.search(r"call @subgraph0_decode\(([^)]*)\)", forward)[1].split(
        ", "
    )
    casts = dict(re.findall(r"(%\w+) = memref.cast (%\w+)", forward))
    views = {
        view: (int(offset), int(size))
        for view, offset, size in re.findall(
            r"(%\w+) = memref.subview %arg1\[(\d+)\] \[(\d+)\]", forward
        )
    }
    offsets = {
        f"%arg{i}": views[casts[arg]]
        for i, arg in enumerate(args)
        if arg in casts and casts[arg] in views
    }
    experts = [
        [offsets[operand] for operand in call.split(", ")[1:4]]
        for call in re.findall(r"call @k3_moe_\w+\(([^)]*)\)", graph)
    ]
    head = re.search(
        r"call @k3_q4_plain_m1_k2048_n248320\([^,]+, (%arg\d+)\)", graph
    )
    return experts, offsets[head[1]]


def verify(args):
    weights = json.loads(
        (args.model / "model.safetensors.index.json").read_text()
    )["weight_map"]
    binfile = args.k3_artifacts / "arg0-w4g32-q4.data"
    experts, head = packed_arguments(args.k3_artifacts)
    checks = []

    def load(name, index=slice(None)):
        with safe_open(args.model / weights[name], framework="pt") as f:
            return f.get_slice(name)[index].float().numpy()

    def compare(binary, region, offset, expected, name):
        position, length = region
        if offset + expected.nbytes > length:
            raise ValueError(f"{name} extends beyond its weight buffer")
        binary.seek(position + offset)
        if binary.read(expected.nbytes) != expected.tobytes():
            raise ValueError(f"Packed bytes differ for {name}")
        checks.append({"weight": name, "matching_bytes": expected.nbytes})

    with binfile.open("rb") as binary:
        for layer in (0, len(experts) // 2, len(experts) - 1):
            prefix = f"model.language_model.layers.{layer}.mlp."
            router, gate_up, down = experts[layer]
            compare(
                binary,
                router,
                0,
                bf16_bytes(load(prefix + "gate.weight").T),
                f"layer {layer} bf16 router",
            )
            for i in (0, 255, 256):
                if i == 256:
                    gu = np.concatenate(
                        [
                            load(prefix + "shared_expert.gate_proj.weight"),
                            load(prefix + "shared_expert.up_proj.weight"),
                        ]
                    )
                    dn = load(prefix + "shared_expert.down_proj.weight")
                else:
                    gu = load(prefix + "experts.gate_up_proj", i)
                    dn = load(prefix + "experts.down_proj", i)
                gu_packed, dn_packed = pack_moe_ime(gu[None], dn[None])
                compare(
                    binary,
                    gate_up,
                    i * gu_packed.nbytes,
                    gu_packed,
                    f"layer {layer} expert {i} gate/up",
                )
                compare(
                    binary,
                    down,
                    i * dn_packed.nbytes,
                    dn_packed,
                    f"layer {layer} expert {i} down",
                )
        for start in (0, 248320 - 128):
            packed = pack_q4(
                load("lm_head.weight", slice(start, start + 128)).T
            )
            compare(
                binary,
                head,
                (start // 128) * packed.nbytes,
                packed,
                f"LM head rows {start} through {start + 127}",
            )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("k3_artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    checks = verify(args)
    write_json(args.output, checks)
    print(f"{len(checks)} K3 weight ranges match the checkpoint byte for byte")


if __name__ == "__main__":
    main()
