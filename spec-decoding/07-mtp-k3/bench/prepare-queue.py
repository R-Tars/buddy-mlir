#!/usr/bin/env python3
"""Prepare the 42-run MTP queue and estimate its duration from earlier runs."""

import argparse
import csv
import importlib
import json
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

SPEC_ROOT = Path(__file__).resolve().parents[2]
RUNTIME = SPEC_ROOT / "05-runtime"
sys.path.insert(0, str(RUNTIME / "bench"))
bench = importlib.import_module("benchmark-k3")

PHASE = re.compile(
    r"n-gram lookups ([\d.]+) ms \(prefill\) ([\d.]+) ms \(decode\); "
    r"calls ([\d.]+) ms \(prefill\) ([\d.]+) ms \(decode\)"
)


def previous_times(path):
    prefill_ngram, decode_ngram, prefill, decode = map(
        float, PHASE.search(path.read_text()).groups()
    )
    return (prefill_ngram + prefill) / 1000, (decode_ngram + decode) / 1000


def estimate(previous, counts):
    status = json.loads((previous / "queue-status.json").read_text())
    load_overhead = []
    other_wall = []
    for attempt in status["attempts"]:
        label = attempt["case"]
        if attempt["exit_code"] != 0:
            continue
        duration = (
            datetime.fromisoformat(attempt["ended_at"])
            - datetime.fromisoformat(attempt["started_at"])
        ).total_seconds()
        directory = previous / "runs" / attempt["directory"]
        prefill, decode = previous_times(directory / "stderr.txt")
        stderr = (directory / "stderr.txt").read_text()
        if stats := bench.STATS.search(stderr):
            ids, _ = bench.read_tokens(directory / "stdout.jsonl")
            decode = (len(ids) - 1) / float(stats[6])
        load_overhead.append(duration - prefill - decode)
        if label.startswith(("e-", "f-")):
            other_wall.append(duration)
    assert len(other_wall) == 6
    median_overhead = statistics.median(load_overhead)
    prefill = decode = 0
    for i in range(12):
        p, d = previous_times(RUNTIME / "data/runs" / f"a-{i}" / "stats.txt")
        prefill += p
        decode += d
    # Model the two MTP runs at the acceptance gate rather than assuming the
    # offline rate. Allow 20% extra in the estimate for logging and load drift.
    mtp_decode = sum(counts) / 2.2 * 0.1733
    seconds = (
        3 * prefill
        + decode
        + 2 * mtp_decode
        + 36 * median_overhead
        + sum(other_wall)
        + 41 * 10
    )
    return {
        "runs": 42,
        "baseline_prefill_seconds": round(prefill, 1),
        "baseline_decode_seconds": round(decode, 1),
        "estimated_mtp_decode_seconds_per_pass": round(mtp_decode, 1),
        "median_016_overhead_seconds": round(median_overhead, 1),
        "six_016_pair_runs_seconds": sum(other_wall),
        "queue_seconds": round(seconds),
        "first_fetch_minutes": 5 * math.ceil(seconds * 1.2 / 300),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--count", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir()
    args.local = True
    counter = bench.Benchmark(args)
    prompts = [
        {
            "id": row["id"],
            "text": row["prompt"],
            "tokens": counter.count(row["prompt"]),
        }
        for row in map(json.loads, bench.PROMPTS.read_text().splitlines())
    ]
    if [prompt["id"] for prompt in prompts] != list(range(12)):
        raise ValueError("expected all twelve previous prompts")
    with (RUNTIME / "data/timings.csv").open() as stream:
        baseline = {
            int(row["prompt"]): row
            for row in csv.DictReader(stream)
            if row["group"] == "A"
        }
    counts = []
    for p in prompts:
        key = p["id"]
        path = RUNTIME / "data/runs" / f"a-{key}" / "output.ids"
        ids = path.read_text()
        count = len(ids.split())
        if count != int(baseline[key]["output_tokens"]) or p["tokens"] != int(
            baseline[key]["prompt_tokens"]
        ):
            raise ValueError(f"prompt or output length differs from A/{key}")
        counts.append(count - 1)
        (args.work / f"a-{key}.ids").write_text(ids)

    prior = json.loads(
        (args.previous / "runs/f-plain-6/request.json").read_text()
    )
    long_prompt = prior["prompt"]
    size = counter.count(long_prompt)
    if size != 1950 or prior["max_tokens"] != 2048:
        raise ValueError(
            "the task 016 F/6 prompt no longer matches its recorded size"
        )
    queue = {
        "model_build": "mtp2",
        "prompts": prompts,
        "long_prompts": [{"id": 6, "text": long_prompt, "tokens": size}],
    }
    (args.work / "queue.json").write_text(
        json.dumps(queue, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(estimate(args.previous, counts), indent=2))


if __name__ == "__main__":
    main()
