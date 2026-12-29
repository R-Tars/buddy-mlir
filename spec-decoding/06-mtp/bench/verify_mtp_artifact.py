"""Reopen the exported MTP parameters and compare drafts on a Task 015 sequence."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from buddy.compiler.graph.transform.k3_w4 import (
    NB,
    G,
    dequantize_q4,
    packed_bytes,
)
from buddy.compiler.graph.type import TensorDType
from mtp_session_reference import Checkpoint, Mtp
from q4_weights import replace_selected
from transformers import AutoConfig

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "tools/buddy-codegen")
)
from import_model import apply_mtp_w4, compile_qwen4_mtp  # noqa: E402
from qwen4_moe import Qwen4MtpStep, load_mtp  # noqa: E402


def sign_nibble(value):
    return ((value & 15).astype(np.int8) << 4) >> 4


def unpack_rvv(packed, k, n):
    tiles = packed.reshape(n // NB, k // G, 18 * NB).view(np.uint8)
    pairs = tiles[..., : 16 * NB].reshape(n // NB, k // G, 16, NB)
    q = np.stack((sign_nibble(pairs), sign_nibble(pairs >> 4)), axis=3)
    q = q.reshape(n // NB, k // G, G, NB).transpose(1, 2, 0, 3)
    scales = np.ascontiguousarray(tiles[..., 16 * NB :]).view("<f2")
    return dequantize_q4(
        q.reshape(k // G, G, n), scales.transpose(1, 0, 2).reshape(k // G, n)
    ).T.copy()


def unpack_moe_matrix(packed, k, n):
    # Invert _ime_step_tiles: each group has four 8-column blocks, then
    # their scales. Return the ordinary IME tiles before splitting nibbles.
    step = packed.reshape(n // 32, k // G, 4 * 144).view(np.uint8)
    pairs = step[..., : 4 * 128].reshape(n // 32, k // G, 4, 128)
    pairs = pairs.reshape(n // 32, k // G, 4, 8, 16).transpose(1, 4, 0, 2, 3)
    q = np.concatenate((sign_nibble(pairs), sign_nibble(pairs >> 4)), axis=1)
    scales = np.ascontiguousarray(step[..., 4 * 128 :]).view("<f2")
    return dequantize_q4(
        q.reshape(k // G, G, n), scales.transpose(1, 0, 2).reshape(k // G, n)
    )


def unpack_experts(gate_up, down, config):
    h, inter = config.hidden_size, config.moe_intermediate_size
    count = config.num_experts + 1
    gate = np.empty((count, 2 * inter, h), np.float32)
    output = np.empty((count, h, inter), np.float32)
    for j, (packed_gate, packed_down) in enumerate(
        zip(gate_up.reshape(count, -1), down.reshape(count, -1), strict=True)
    ):
        both = unpack_moe_matrix(packed_gate, h, 2 * inter).reshape(
            h, inter // 8, 2, 8
        )
        gate[j, :inter] = both[:, :, 0, :].reshape(h, inter).T
        gate[j, inter:] = both[:, :, 1, :].reshape(h, inter).T
        output[j] = unpack_moe_matrix(packed_down, inter, h).T
    return torch.from_numpy(gate), torch.from_numpy(output)


def read_export(model, artifact, config, text, abi):
    weights = load_mtp(model, text)
    graph = compile_qwen4_mtp(config, text, weights)
    apply_mtp_w4(graph, config, text.hidden_size)
    draft = graph["mtp_draft"]
    step = Qwen4MtpStep(weights, text, config["shape"]["max_token_len"])
    source = {
        f"mtp_param_{i}": name
        for i, (name, _) in enumerate(
            [*step.named_parameters(), *step.named_buffers()]
        )
    }
    offset = {"f32": 0, "q4": 0}
    files = {
        tag: np.memmap(
            artifact / info["file"],
            dtype="<f4" if tag == "f32" else np.int8,
            mode="r",
        )
        for tag, info in abi["weights"].items()
    }
    result = {}
    for parameter, value in zip(draft.params, draft._params_ref, strict=True):
        tag = (
            "q4"
            if parameter.tensor_meta["dtype"] == TensorDType.Int8
            else "f32"
        )
        end = offset[tag] + value.numel()
        packed = files[tag][offset[tag] : end]
        expected = value.float() if tag == "f32" else value
        if not np.array_equal(
            packed, expected.contiguous().numpy().reshape(-1)
        ):
            raise ValueError(
                f"exported {parameter.name} differs from the traced layout"
            )
        offset[tag] = end
        if parameter.name in source and tag == "q4":
            result[source[parameter.name].removeprefix("weights.")] = packed
        if parameter.name.endswith("_bf16"):
            result[
                source[parameter.name.removesuffix("_bf16")].removeprefix(
                    "weights."
                )
            ] = packed
    for tag in files:
        if offset[tag] != files[tag].size:
            raise ValueError(f"unexpected trailing bytes in MTP {tag}")
    return result


def unpack_weights(reference, exported, tc):
    gu = "layers.0.mlp.experts.gate_up_proj"
    dw = "layers.0.mlp.experts.down_proj"
    gate, down = unpack_experts(exported.pop(gu), exported.pop(dw), tc)
    reference.layer.mlp.experts.gate_up_proj.copy_(gate[:-1])
    reference.layer.mlp.experts.down_proj.copy_(down[:-1])
    shared = reference.layer.mlp.shared_expert
    shared.gate_proj.weight.copy_(gate[-1, : tc.moe_intermediate_size])
    shared.up_proj.weight.copy_(gate[-1, tc.moe_intermediate_size :])
    shared.down_proj.weight.copy_(down[-1])
    router = exported.pop("layers.0.mlp.gate.weight")
    bits = torch.from_numpy(router.copy().view("<i2"))
    router = bits.view(torch.bfloat16).reshape(tc.hidden_size, tc.num_experts)
    reference.layer.mlp.gate.weight.copy_(router.T)
    params = {
        **{
            f"layers.0.{name}": value
            for name, value in reference.layer.named_parameters()
        },
        **{
            f"hyper_connection_mixer.{name}": value
            for name, value in reference.mixer.named_parameters()
        },
        **{f"fc_{name}.weight": value for name, value in reference.fcs.items()},
    }
    for name, packed in exported.items():
        weight = params[name]
        n, k = weight.shape
        weight.copy_(torch.from_numpy(unpack_rvv(packed, k, n)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    config = json.loads((args.artifact / "generated/config.json").read_text())
    abi = json.loads((args.artifact / "qwen4_abi.json").read_text())["mtp"]
    text = AutoConfig.from_pretrained(
        args.model, local_files_only=True
    ).get_text_config()
    text._experts_implementation = "grouped_mm"
    exported = read_export(args.model, args.artifact, config, text, abi)
    checkpoint = Checkpoint(args.model)
    original = Mtp(text, checkpoint)
    packed = Mtp(text, checkpoint)
    prefix = config["mtp_vocab"]
    head = checkpoint("lm_head.weight")[:prefix].clone()
    embed = checkpoint("embed_tokens.weight")
    parameters = [
        *(
            (f"mtp.layers.0.{name}", value)
            for name, value in original.layer.named_parameters()
        ),
        *(
            (f"mtp.hyper_connection_mixer.{name}", value)
            for name, value in original.mixer.named_parameters()
        ),
        *(
            (f"mtp.fc_{name}.weight", value)
            for name, value in original.fcs.items()
        ),
        ("lm_head.weight", head),
    ]
    replace_selected(parameters, args.threads)
    unpack_weights(packed, exported, text)
    f32 = np.memmap(
        args.artifact / "arg0-w4g32-f32.data", dtype="<f4", mode="r"
    )
    e = abi["embedding_f32_offset"]
    embed_data = f32[e : e + embed.numel()].reshape(*embed.shape)
    if not np.array_equal(embed_data, embed.numpy()):
        raise ValueError("main embedding differs from the checkpoint")
    q4 = np.memmap(
        args.artifact / "arg0-w4g32-q4.data", dtype=np.int8, mode="r"
    )
    h = abi["lm_head_i8_offset"]
    packed_head = torch.from_numpy(
        unpack_rvv(
            q4[h : h + packed_bytes(text.hidden_size, prefix)],
            text.hidden_size,
            prefix,
        )
    )
    sample = torch.load(args.sequence, weights_only=True)
    ids = torch.tensor(sample["ids"])
    expected = original.drafts(ids, sample["streams"], embed, head, steps=2)
    actual = packed.drafts(ids, sample["streams"], embed, packed_head, steps=2)
    if not torch.equal(actual, expected):
        bad = (actual != expected).nonzero().tolist()
        raise ValueError(f"packed MTP drafts differ at {bad[:20]}")
    result = {
        "prompt": sample["id"],
        "positions": actual.shape[0],
        "drafts": actual.numel(),
        "matches": actual.numel(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"All {actual.numel()} drafts match from checkpoint and unpacked exported weights"
    )


if __name__ == "__main__":
    main()
