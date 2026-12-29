"""Recompute task 015 drafts and logit margins on the fixed K3 sequences."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

SPEC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SPEC / "06-mtp/bench"))
from mtp_session_reference import reference  # noqa: E402

PREFIX = 131072


def logits_top_two(hidden, head):
    indices, gaps = [], []
    for block in hidden.split(128):
        values, tokens = (block @ head.T).topk(2)
        indices.extend(tokens.tolist())
        gaps.extend((values[:, 0] - values[:, 1]).tolist())
    return indices, gaps


def compare(sample, mtp, embed, head, observed):
    ids = torch.tensor(sample["ids"])
    positions = torch.arange(len(ids) - 1)
    visible = torch.ones(
        (len(positions), len(positions)), dtype=torch.bool
    ).tril()
    streams, mixed, own = mtp.step(
        sample["streams"][: len(positions)].float(),
        embed[ids[1:]],
        positions,
        [],
        visible,
    )
    first, first_gap = logits_top_two(mixed, head)
    first_ids = torch.tensor([row[0] for row in first])
    _, mixed, _ = mtp.step(
        streams, embed[first_ids], positions + 1, [own], visible
    )
    second, second_gap = logits_top_two(mixed, head)
    record = {
        "prompt_tokens": sample["prompt_len"],
        "first": first,
        "first_gap": first_gap,
        "second": second,
        "second_gap": second_gap,
    }
    if observed:
        changed = [
            (pos - 1, token)
            for pos, token in sorted(observed.items())
            if first[pos - 1][0] != token
        ]
        if changed:
            rows, first_on_k3 = map(torch.tensor, zip(*changed, strict=True))
            _, mixed, _ = mtp.step(
                streams[rows],
                embed[first_on_k3],
                rows + 1,
                [own],
                visible[rows],
            )
            conditional, gaps = logits_top_two(mixed, head)
            record["conditional_second"] = {
                str(position + 1): {"top_two": top, "gap": gap}
                for (position, _), top, gap in zip(
                    changed, conditional, gaps, strict=True
                )
            }
    return record


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sequences", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--threads", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    mtp, embed, head = reference(args.model, args.threads)
    head = head[:PREFIX]
    state = (
        json.loads((args.snapshot / "queue-status.json").read_text())
        if args.snapshot
        else {"completed": []}
    )
    logs = {
        entry["row"]["prompt"]: args.snapshot
        / "runs"
        / entry["directory"]
        / "mtp-drafts.csv"
        for entry in state["completed"]
        if entry["row"]["group"] == "M0"
    }
    result = {}
    for key in range(12):
        sample = torch.load(args.sequences / f"{key}.pt", weights_only=True)
        reference_ids = (
            SPEC / "05-runtime/data/runs" / f"a-{key}/output.ids"
        ).read_text()
        if sample["id"] != key or sample["ids"][sample["prompt_len"] :] != [
            int(token) for token in reference_ids.split()
        ]:
            raise ValueError(f"task 015 hidden states differ from A/{key}")
        observed = {}
        if key in logs:
            with logs[key].open() as stream:
                for row in csv.DictReader(stream):
                    observed[int(row["position"])] = int(row["draft1"])
        result[key] = compare(sample, mtp, embed, head, observed)
        print(f"Prepared offline top-two logits for prompt {key}", flush=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
