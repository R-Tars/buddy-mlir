"""Validate two K3 benchmark rounds and generate gate.py input."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

WIDTHS = {
    "moe": (1, 2, 3, 4, 8),
    "qkvz": (1, 2, 3, 4),
    "out": (1, 2, 3, 4),
    "head": (1, 2, 3, 4),
    "low_rank": (1, 2, 3, 4),
}
THREADS = {
    "moe": (6, 8),
    "qkvz": (6, 8),
    "out": (8,),
    "head": (6, 8),
    "low_rank": (8,),
}


def load_samples(path, expected):
    samples = defaultdict(dict)
    bytes_read = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (row["kernel"], int(row["threads"]), int(row["width"]))
            i, ms = int(row["sample"]), float(row["ms"])
            nbytes = int(row["weight_bytes"])
            if (
                i in samples[key]
                or not math.isfinite(ms)
                or ms <= 0
                or nbytes <= 0
            ):
                raise ValueError(f"{path.name} invalid sample: {row}")
            if bytes_read.setdefault(key, nbytes) != nbytes:
                raise ValueError(
                    f"{path.name} inconsistent weight sizes: {key}"
                )
            samples[key][i] = ms
    if set(samples) != expected or any(
        set(group) != set(range(1, 51)) for group in samples.values()
    ):
        raise ValueError(f"{path.name} must have 50 samples for each case")
    return {
        key: median(group.values()) for key, group in samples.items()
    }, bytes_read


def check_board_log(path, expected, ime):
    text = path.read_text()
    verification = r"relative_error (\S+)" if ime else "identical"
    result = re.findall(
        rf"^(\w+) threads=(\d+) W=(\d+) {verification}$", text, re.M
    )
    seen = [(name, int(t), int(w)) for name, t, w, *_ in result]
    expected = {key for key in expected if key[2] > 1}
    if len(seen) != len(expected) or set(seen) != expected:
        raise ValueError(f"{path.name} does not have every output comparison")
    memory = re.findall(r"^peak_rss_kib=(\d+)$", text, re.M)
    if len(memory) != 1 or not 0 < int(memory[0]) <= 2 * 1024 * 1024:
        raise ValueError(f"{path.name} invalid peak RSS")
    if ime:
        errors = [float(error) for *_, error in result]
        if not all(0 <= error < 0.01 for error in errors):
            raise ValueError(f"{path.name} failed the error check")
        print(
            f"{path.name}: {len(seen)} comparisons, largest relative error "
            f"{max(errors):.6g}, RSS {memory[0]} KiB"
        )
    else:
        print(
            f"{path.name}: {len(seen)} identical comparisons, "
            f"RSS {memory[0]} KiB"
        )


def summarize(first_csv, second_csv, first_log, second_log, out, rvv_ratios):
    ime = rvv_ratios is not None
    widths_by_kind = {k: v for k, v in WIDTHS.items() if not ime or k != "moe"}
    threads_by_kind = {k: (6, 8) if ime else THREADS[k] for k in widths_by_kind}
    expected = {
        (kind, t, w)
        for kind, widths in widths_by_kind.items()
        for t in threads_by_kind[kind]
        for w in widths
    }
    check_board_log(first_log, expected, ime)
    check_board_log(second_log, expected, ime)
    first, first_bytes = load_samples(first_csv, expected)
    second, bytes_read = load_samples(second_csv, expected)
    if first_bytes != bytes_read:
        raise ValueError("Weight sizes differ between rounds")

    for name, reference in (
        (("qkvz", 0.54),) if ime else (("moe", 0.81), ("qkvz", 0.54))
    ):
        for source, timings in ((first_csv, first), (second_csv, second)):
            baseline = timings[name, 8, 1]
            if abs(baseline / reference - 1) > 0.05:
                raise ValueError(
                    f"{source.name}: {name} baseline {baseline:.6f} ms"
                )
    rows = (
        "| Kernel | W | Threads | First ms | Retest ms | Ratio | Read GB/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    )
    print("\n".join(rows))
    for key in sorted(expected):
        name, threads, width = key
        ms = second[key]
        ratio = ms / second[name, threads, 1]
        gbps = bytes_read[key] / (ms * 1e6)
        print(
            f"| {name} | {width} | {threads} | {first[key]:.6f} | "
            f"{ms:.6f} | {ratio:.4f} | {gbps:.2f} |"
        )

    print("\nRetest changes above 5%:")
    for key in sorted(expected):
        change = second[key] / first[key] - 1
        if abs(change) > 0.05:
            name, threads, w = key
            print(f"{name} W={w} threads={threads}: {change:+.2%}")

    ratios = {}
    if ime:
        ratios["moe"] = json.loads(rvv_ratios.read_text())["moe"]
    for kind, widths in widths_by_kind.items():
        ratios[kind] = {}
        for w in widths:
            if w == 1:
                continue
            t = min(threads_by_kind[kind], key=lambda t: second[kind, t, w])
            ratio = second[kind, t, w] / second[kind, t, 1]
            ratios[kind][str(w)] = ratio
            print(f"Selected {kind} W={w}: {t} threads, {ratio:.6f}x")
    dense = (
        20.7 * ratios["qkvz"]["3"]
        + 10.1 * ratios["out"]["3"]
        + 10.7 * ratios["head"]["3"]
    ) / 41.5
    print(f"MoE W=3: {ratios['moe']['3']:.6f}x")
    print(f"Dense W=3 weighted: {dense:.6f}x")
    out.write_text(json.dumps(ratios, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first_csv", "second_csv", "first_log", "second_log", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--rvv-ratios", type=Path)
    summarize(**vars(parser.parse_args()))
