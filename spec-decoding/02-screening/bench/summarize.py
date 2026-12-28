"""Validate K3 benchmark samples and write data/bench.json."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

WIDTHS = {
    "moe": (1, 2, 3, 4, 8),
    "gdr": (1, 2, 3, 4, 8),
    "dense_rvv": (1, 4, 8),
}


def load_medians(path, widths):
    samples = defaultdict(dict)
    with path.open() as file:
        for row in csv.DictReader(file):
            key = row["kernel"], int(row["width"])
            number, ms = int(row["sample"]), float(row["ms"])
            if number in samples[key] or not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"Invalid sample in {path.name}: {row}")
            samples[key][number] = ms
    expected = {(kind, w) for kind, sizes in widths.items() for w in sizes}
    expected.add(("copy_ms", 8))
    if set(samples) != expected or any(
        set(values) != set(range(1, 51)) for values in samples.values()
    ):
        raise ValueError(
            f"Expected 50 samples for every kernel and width in {path.name}"
        )
    return {
        key: statistics.median(values.values())
        for key, values in samples.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--keep-retest", action="store_true")
    args = parser.parse_args()
    medians = load_medians(args.data / "bench-w3.csv", WIDTHS)
    old_widths = {
        kind: tuple(w for w in sizes if w != 3)
        for kind, sizes in WIDTHS.items()
    }
    reference = load_medians(args.data / "bench-raw.csv", old_widths)
    for (kind, width), ms in sorted(medians.items()):
        print(f"{kind} W={width}: {ms:.6f} ms")

    valid = True
    for width in (1, 2, 4, 8):
        relative_delta = medians["moe", width] / reference["moe", width] - 1
        print(f"MoE W={width} change vs. bench-raw.csv: {relative_delta:+.2%}")
        valid &= abs(relative_delta) <= 0.10
    monotonic = medians["moe", 2] <= medians["moe", 3] <= medians["moe", 4]
    print(f"MoE W=3 between W=2 and W=4: {monotonic}")
    if not (valid and monotonic):
        print("MoE validation failed")
        if not args.keep_retest:
            raise SystemExit(1)

    result = {
        kind: {
            str(w): medians[kind, w] / medians[kind, 1]
            for w in WIDTHS[kind]
            if w != 1
        }
        for kind in ("moe", "dense_rvv")
    }
    result["copy_ms"] = medians["copy_ms", 8]
    result["gdr_ms"] = {str(w): medians["gdr", w] for w in WIDTHS["gdr"]}
    print(f"MoE W=3: {medians['moe', 3]:.6f} ms, {result['moe']['3']:.6f}x")
    (args.data / "bench.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
