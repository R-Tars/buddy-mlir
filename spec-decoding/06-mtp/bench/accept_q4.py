"""Score MTP drafts on the fixed K3 sequences and estimate K3 speedup."""

import argparse
import json
import sys
from pathlib import Path

import torch
from q4_weights import replace_selected
from targets_q4 import write_json
from torch.nn.functional import pad
from transformers import AutoConfig

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "02-screening/scripts")
)
from accept import Checkpoint, Mtp, tokens_per_step  # noqa: E402

VOCAB = 248320
PREFIXES = (VOCAB, 131072, 98304, 65536)
DRAFTS = (1, 2, 3)


def score(mtp, embedding, head, sample):
    ids = torch.tensor(sample["ids"])
    first = sample["prompt_len"]
    # Raw MTP row i uses the stream of ids[i] and the token ids[i + 1].
    drafts = pad(
        mtp.drafts(ids, sample["streams"], embedding, head),
        (0, 0, 1, 0),
        value=-1,
    )
    hits = (drafts[first:-1, 0] == ids[first + 1 :]).sum().item()
    means = {}
    for k in DRAFTS:
        steps = tokens_per_step(drafts, ids, first, k)
        means[str(k)] = {"tokens": sum(steps), "rounds": len(steps)}
    return {
        "id": sample["id"],
        "class": sample["class"],
        "first_draft_hits": hits,
        "first_draft_trials": len(ids) - first - 1,
        "round_counts": means,
    }


def summarize(rows):
    hits = sum(row["first_draft_hits"] for row in rows)
    trials = sum(row["first_draft_trials"] for row in rows)
    result = {
        "first_draft_hits": hits,
        "first_draft_trials": trials,
        "first_draft_rate": hits / trials,
    }
    for k in map(str, DRAFTS):
        tokens = sum(row["round_counts"][k]["tokens"] for row in rows)
        rounds = sum(row["round_counts"][k]["rounds"] for row in rows)
        result[k] = {
            "tokens": tokens,
            "rounds": rounds,
            "tokens_per_round": tokens / rounds,
        }
    return result


def evaluate(mtp, embed, head, scratch, sequences, streams, weights, prefix):
    name = f"{streams}-{weights}-{prefix}"
    directory = scratch / "acceptance" / name
    directory.mkdir(exist_ok=True, parents=True)
    rows = []
    for entry in sequences:
        path = directory / f"{entry['id']}.json"
        if path.is_file():
            row = json.loads(path.read_text())
        else:
            sample = torch.load(
                scratch / streams / f"{entry['id']}.pt", weights_only=True
            )
            if any(
                sample[key] != entry[key]
                for key in ("ids", "prompt_len", "class", "id")
            ):
                raise ValueError(
                    f"{streams} streams do not match fixed sequence {entry['id']}"
                )
            row = score(mtp, embed, head[:prefix], sample)
            write_json(path, row)
        rows.append(row)
        print(
            f"{name} {entry['id']}: {row['first_draft_hits']}/{row['first_draft_trials']}",
            flush=True,
        )
    categories = sorted({row["class"] for row in rows})
    return {
        "streams": streams,
        "mtp_weights": weights,
        "head_weights": streams,
        "vocab_prefix": prefix,
        "overall": summarize(rows),
        "categories": {
            category: summarize(
                [row for row in rows if row["class"] == category]
            )
            for category in categories
        },
        "prompts": rows,
    }


def speedups(cases):
    estimates = []
    for case in cases:
        if case["streams"] != "int4" or case["mtp_weights"] != "int4":
            continue
        prefix = case["vocab_prefix"]
        for k in (1, 2):
            round_ms = 158.0 + k * (2.0 + 10.7 * prefix / VOCAB)
            tokens = case["overall"][str(k)]["tokens_per_round"]
            estimates.append(
                {
                    "drafts": k,
                    "vocab_prefix": prefix,
                    "round_ms": round_ms,
                    "tokens_per_round": tokens,
                    "speedup": tokens * 96.9 / round_ms,
                }
            )
    return {
        "cases": estimates,
        "best": max(estimates, key=lambda x: x["speedup"]),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sequences", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--threads", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    config = AutoConfig.from_pretrained(
        args.model, local_files_only=True
    ).get_text_config()
    config._experts_implementation = "grouped_mm"
    sequences = list(map(json.loads, args.sequences.read_text().splitlines()))
    load = Checkpoint(args.model)
    mtp = Mtp(config, load)
    embed, head = load("embed_tokens.weight"), load("lm_head.weight")
    if head.shape[0] != VOCAB:
        raise ValueError(f"Unexpected vocabulary size: {head.shape[0]}")
    cases = [
        evaluate(
            mtp,
            embed,
            head,
            args.scratch,
            sequences,
            "original",
            "original",
            VOCAB,
        )
    ]
    replace_selected([("lm_head.weight", head)], args.threads)
    cases.append(
        evaluate(
            mtp, embed, head, args.scratch, sequences, "int4", "original", VOCAB
        )
    )

    params = [
        *(
            (f"mtp.layers.0.{name}", weight)
            for name, weight in mtp.layer.named_parameters()
        ),
        *(
            (f"mtp.hyper_connection_mixer.{name}", weight)
            for name, weight in mtp.mixer.named_parameters()
        ),
        *(
            (f"mtp.fc_{name}.weight", weight)
            for name, weight in mtp.fcs.items()
        ),
    ]
    replace_selected(params, args.threads)
    int4 = [
        evaluate(
            mtp, embed, head, args.scratch, sequences, "int4", "int4", prefix
        )
        for prefix in PREFIXES
    ]
    cases.extend(int4)
    if int4[0]["overall"]["2"]["tokens_per_round"] < 2.2:
        for name in mtp.fcs:
            mtp.fcs[name] = load(f"mtp.fc_{name}.weight")
        cases.append(
            evaluate(
                mtp,
                embed,
                head,
                args.scratch,
                sequences,
                "int4",
                "int4-original-fc",
                VOCAB,
            )
        )
    write_json(args.data / "acceptance.json", cases)
    write_json(args.data / "speedups.json", speedups(cases))


if __name__ == "__main__":
    main()
