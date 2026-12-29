"""Verify the K3 tokenizer and join the fixed prompt and output sequences."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

SPEC = Path(__file__).resolve().parents[2]
SCREENING = SPEC / "02-screening/data"
RUNTIME = SPEC / "05-runtime/data"


def read_ids(path):
    return list(map(int, path.read_text().split()))


def verify(tokenizer, vocab):
    prompts = {
        item["id"]: item
        for item in map(
            json.loads, (SCREENING / "prompts.jsonl").read_text().splitlines()
        )
    }
    baseline = {
        item["id"]: item
        for item in map(
            json.loads,
            (SCREENING / "tokens-off.jsonl").read_text().splitlines(),
        )
    }
    with (RUNTIME / "timings.csv").open(newline="") as stream:
        timing = {
            int(row["prompt"]): row
            for row in csv.DictReader(stream)
            if row["group"] == "A"
        }
    if (
        prompts.keys() != baseline.keys()
        or prompts.keys() != timing.keys()
        or len(prompts) != 12
    ):
        raise ValueError("Expected the same 12 prompt IDs in all three inputs")

    sequences = []
    checks = []
    for key, item in sorted(prompts.items()):
        ids = list(
            map(
                int,
                subprocess.check_output(
                    [tokenizer, vocab], input=item["prompt"], text=True
                ).split(),
            )
        )
        expected = baseline[key]["prompt_ids"]
        if ids != expected:
            raise ValueError(
                f"Prompt {key}: the merged tokenizer does not match prompt_ids"
            )
        output = read_ids(RUNTIME / "runs" / f"a-{key}" / "output.ids")
        row = timing[key]
        if len(ids) != int(row["prompt_tokens"]) or len(output) != int(
            row["output_tokens"]
        ):
            raise ValueError(
                f"Prompt {key}: token counts do not match timing data"
            )
        stop = output[-1] == 248046
        if stop != (key in {3, 10}) or (
            not stop and len(ids) + len(output) != 449
        ):
            raise ValueError(f"Prompt {key}: unexpected ordinary decoding stop")
        sequences.append(
            {
                "id": key,
                "class": item["class"],
                "prompt_len": len(ids),
                "ids": ids + output,
            }
        )
        checks.append(
            {
                "id": key,
                "prompt_tokens": len(ids),
                "output_tokens": len(output),
                "prompt_ids_match": True,
                "stop_token": output[-1] if stop else None,
            }
        )
    return sequences, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("vocab", type=Path)
    parser.add_argument("sequences", type=Path)
    parser.add_argument("verification", type=Path)
    args = parser.parse_args()
    sequences, checks = verify(args.tokenizer, args.vocab)
    args.sequences.write_text(
        "".join(json.dumps(row) + "\n" for row in sequences)
    )
    args.verification.write_text(json.dumps(checks, indent=2) + "\n")
    print(
        f"{len(checks)} prompt ID sequences match the merged C++ tokenizer and K3 counts"
    )


if __name__ == "__main__":
    main()
