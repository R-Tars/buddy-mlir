#!/usr/bin/env python3
"""Count the queue prompts and bundle the replay inputs on the build host."""

import argparse
import importlib
import json
from pathlib import Path

bench = importlib.import_module("benchmark-k3")


def previous_case(directory, label):
    raw = directory / label
    ids, stopped = bench.read_tokens(raw / "stdout.jsonl")
    published = bench.SPEC_ROOT / "05-runtime/data/runs" / label / "output.ids"
    if int((raw / "exit").read_text()) != 0 or ids != list(
        map(int, published.read_text().split())
    ):
        raise ValueError(
            f"{label}: raw reference differs from the published run"
        )
    return ids, stopped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--count", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    options = parser.parse_args()
    if options.work.exists():
        raise FileExistsError(options.work)
    options.local = True
    counter = bench.Benchmark(options)
    prompts = [
        {
            "id": row["id"],
            "text": row["prompt"],
            "tokens": counter.count(row["prompt"]),
        }
        for row in map(json.loads, bench.PROMPTS.read_text().splitlines())
    ]
    if [p["id"] for p in prompts] != list(range(12)):
        raise ValueError("expected all twelve screening prompts in order")
    long_prompts = []
    for key in (6, *[i for i in range(12) if i != 6]):
        prompt, count = counter.long_prompt(prompts[key]["text"])
        long_prompts.append({"id": key, "text": prompt, "tokens": count})

    a9, a9_stop = previous_case(options.previous, "a-9")
    e0, e0_stop = previous_case(options.previous, "e-plain-0")
    if (e0, e0_stop) != previous_case(options.previous, "e-draft-0"):
        raise ValueError("the published E/0 runs disagree")
    for name, ids in {
        "a-9.ids": a9,
        "d-9.ids": bench.change_ids(a9, 9, all_wrong=True),
        "e-0.ids": e0,
    }.items():
        (options.work / name).write_text(" ".join(map(str, ids)) + "\n")
    (options.work / "queue.json").write_text(
        json.dumps(
            {
                "prompts": prompts,
                "long_prompts": long_prompts,
                "a9_stopped": a9_stop,
                "e0_stopped": e0_stop,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print("Prompt lengths:", [(p["id"], p["tokens"]) for p in prompts])
    print(
        "Long prompt lengths:", [(p["id"], p["tokens"]) for p in long_prompts]
    )


if __name__ == "__main__":
    main()
