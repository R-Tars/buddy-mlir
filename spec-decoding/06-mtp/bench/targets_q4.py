"""Teacher-force the published K3 sequences through the original and int4 weights."""

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import torch
from q4_weights import replace_selected, storage
from transformers import Qwen4MoeForCausalLM


def write_json(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2) + "\n")
    pending.replace(path)


def audit(model, artifact):
    inventory = []
    linear = Counter()
    categories = Counter()
    for name, weight in model.named_parameters():
        kind = storage(name, weight)
        inventory.append(
            {"name": name, "shape": list(weight.shape), "k3": kind}
        )
        categories[kind] += 1
        if kind == "linear_int4":
            out, inner = weight.shape
            linear[inner, out] += 1
        if kind == "router_bf16" and weight.dtype != torch.bfloat16:
            raise ValueError(f"Expected bf16 checkpoint for router {name}")

    calls = {}
    for phase in ("prefill", "decode", "verify"):
        graph = (artifact / f"subgraph0_{phase}-w4g32.mlir").read_text()
        observed = Counter()
        for inner, columns in re.findall(
            r"call @k3_q4_(?:plain|multi)_m\d+_k(\d+)_n(\d+(?:_\d+)*)", graph
        ):
            observed.update((int(inner), int(n)) for n in columns.split("_"))
        if linear != observed:
            raise ValueError(
                f"{phase} int4 projections: missing {linear - observed}, "
                f"extra {observed - linear}"
            )
        moe = re.findall(
            r"call @k3_moe_m\d+_k(\d+)_i(\d+)_e(\d+)_t\d+_s_ime(?:_few)?_rb\b",
            graph,
        )
        c = model.config
        actual = [tuple(map(int, match)) for match in moe]
        expected = [
            (c.hidden_size, c.moe_intermediate_size, c.num_experts)
        ] * len(model.model.layers)
        if actual != expected:
            raise ValueError(f"{phase}: K3 MoE tensor shapes do not match")
        calls[phase] = {
            "linear_projections": sum(observed.values()),
            "moe_blocks": len(moe),
        }
    if (
        categories["expert_int4"] != len(model.model.layers) * 2
        or categories["shared_expert_int4"] != len(model.model.layers) * 3
    ):
        raise ValueError("Unexpected MoE parameter count")
    return {
        "tensor_counts": dict(categories),
        "k3_graphs": calls,
        "parameters": inventory,
    }


def cast_model_for_f32(model):
    # Keep the 41 GB n-gram table in its original format and widen only the
    # gathered rows. All other bf16 checkpoint values widen exactly.
    for module_name, module in model.named_modules():
        if module_name.endswith(".ple_embedding"):
            module.register_forward_hook(lambda _m, _a, result: result.float())
        if module_name.endswith(".ngram_embedding"):
            continue
        for parameter in module.parameters(recurse=False):
            parameter.data = parameter.data.float()
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.is_floating_point():
                setattr(module, name, buffer.float())


def save_prompt(model, row, streams, directory):
    started = time.monotonic()
    ids = torch.tensor([row["ids"]])
    first = row["prompt_len"]
    logits = model(
        input_ids=ids,
        use_cache=False,
        logits_to_keep=torch.arange(first - 1, ids.shape[1] - 1),
    ).logits[0]
    expected = ids[0, first:]
    best, predicted = logits.max(dim=-1)
    gaps = best - logits.gather(1, expected[:, None]).squeeze(1)
    mismatches = [
        {
            "output_index": i,
            "k3_id": expected[i].item(),
            "predicted_id": predicted[i].item(),
            "logit_gap": gaps[i].item(),
        }
        for i in (expected != predicted).nonzero().flatten().tolist()
    ]
    score = {
        "id": row["id"],
        "class": row["class"],
        "output_tokens": len(expected),
        "matches": len(expected) - len(mismatches),
        "mismatches": mismatches,
    }
    path = directory / f"{row['id']}.pt"
    torch.save({**row, "streams": streams.pop()}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    write_json(path.with_suffix(".json"), score)
    print(
        f"{directory.name} {row['id']}: {score['matches']}/{len(expected)} "
        f"({time.monotonic() - started:.1f} s)",
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sequences", type=Path)
    parser.add_argument("k3_artifacts", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--variant", choices=("original", "int4", "both"), default="both"
    )
    parser.add_argument("--threads", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    rows = list(map(json.loads, args.sequences.read_text().splitlines()))
    for row in rows:
        if not 1 <= row["prompt_len"] < len(row["ids"]):
            raise ValueError(f"Invalid prompt length for {row['id']}")
    model = Qwen4MoeForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
        experts_implementation="grouped_mm",
    ).eval()
    if max(len(row["ids"]) for row in rows) > model.config.indexer_budget:
        raise ValueError(
            "At least one sequence exceeds K3's unpruned attention range"
        )
    write_json(
        args.data / "weight-selection.json", audit(model, args.k3_artifacts)
    )
    print(
        "K3 kernel counts and tensor shapes verified. Widening decoder to f32.",
        flush=True,
    )
    cast_model_for_f32(model)
    streams = []
    model.model.hyper_connection_mixer.register_forward_pre_hook(
        lambda _m, inputs: streams.append(inputs[0][0].clone())
    )
    variants = (
        ("original", "int4") if args.variant == "both" else (args.variant,)
    )
    for variant in variants:
        directory = args.scratch / variant
        directory.mkdir(exist_ok=True)
        pending = [
            row
            for row in rows
            if not (directory / f"{row['id']}.json").is_file()
            or not (directory / f"{row['id']}.pt").is_file()
        ]
        if pending and variant == "int4":
            print("Applying exact f32 W4G32 dequantization.", flush=True)
            replace_selected(model.named_parameters(), args.threads)
        for row in pending:
            save_prompt(model, row, streams, directory)
        scores = [
            json.loads((directory / f"{row['id']}.json").read_text())
            for row in rows
        ]
        total = sum(score["output_tokens"] for score in scores)
        matches = sum(score["matches"] for score in scores)
        write_json(
            args.data / f"agreement-{variant}.json",
            {
                "output_tokens": total,
                "matches": matches,
                "agreement": matches / total,
                "prompts": scores,
            },
        )
        print(
            f"{variant} agreement: {matches}/{total} ({matches / total:.2%})",
            flush=True,
        )


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
