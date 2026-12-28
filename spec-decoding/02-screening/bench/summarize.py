"""Validate raw benchmark samples and write the K3 screening input."""

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

data = Path(sys.argv[1])
discard_inconsistent = "--discard-inconsistent" in sys.argv[2:]
samples = defaultdict(dict)
with (data / "bench-raw.csv").open() as file:
    for row in csv.DictReader(file):
        key = row["kernel"], int(row["width"])
        number, ms = int(row["sample"]), float(row["ms"])
        if number in samples[key] or not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"Invalid sample: {row}")
        samples[key][number] = ms

widths = {"moe": (1, 2, 4, 8), "gdr": (1, 2, 4, 8), "dense_rvv": (1, 4, 8)}
required = {(kind, width) for kind, sizes in widths.items() for width in sizes}
required.add(("copy_ms", 8))
if set(samples) != required or any(
    set(row) != set(range(1, 51)) for row in samples.values()
):
    raise ValueError(
        "Expected 50 distinct samples for every required kernel and width"
    )

medians = {
    key: statistics.median(rows.values()) for key, rows in samples.items()
}
for (kind, width), value in sorted(medians.items()):
    print(f"{kind} W={width}: {value:.6f} ms")

result = {"copy_ms": medians["copy_ms", 8]}
bad_keys = []
for kind, sizes in widths.items():
    single = medians[kind, 1]
    if kind in ("moe", "gdr"):
        layers, reference = {"moe": (40, 33.0), "gdr": (30, 4.6)}[kind]
        difference = abs(single * layers / reference - 1)
        print(
            f"{kind}: W=1 x {layers} = {single * layers:.6f} ms ({difference:.2%} from reference)"
        )
        if difference > 0.30:
            bad_keys.append(kind)
            if discard_inconsistent:
                print(f"Excluded {kind} after retest")
                continue
    result[kind] = {str(w): medians[kind, w] / single for w in sizes if w != 1}

if bad_keys and not discard_inconsistent:
    raise SystemExit("Check measurement and retry: " + ", ".join(bad_keys))
(data / "bench.json").write_text(json.dumps(result, indent=2) + "\n")
