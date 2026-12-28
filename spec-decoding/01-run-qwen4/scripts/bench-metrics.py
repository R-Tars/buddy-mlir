import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

logs = Path(sys.argv[1])
exit_lines = (logs / "bench-exit.txt").read_text().splitlines()
assert exit_lines == [f"run {i} exit 0" for i in range(1, 6)], exit_lines
runs = []
for i in range(1, 6):
    out = (logs / f"bench-{i}.out").read_bytes()
    assert out, f"Empty run output: {i}"
    err = (logs / f"bench-{i}.err").read_text()
    err = re.sub(r"\x1b\[[0-9;]*m", "", err)
    prefill = re.findall(r"\[Prefill\]\s+([0-9.]+)s", err)
    decode = re.findall(r"\[Decode\]\s+([0-9.]+) tokens/s \(([0-9]+) tokens\)", err)
    assert len(prefill) == 1 and len(decode) == 1, f"Missing timing for run {i}"
    speed, tokens = decode[0]
    runs.append({
        "run": i,
        "prefill_seconds": float(prefill[0]),
        "decode_tokens_per_second": float(speed),
        "tokens": int(tokens),
        "output_sha256": hashlib.sha256(out).hexdigest(),
    })
result = {
    "runs": runs,
    "median_prefill_seconds": statistics.median(row["prefill_seconds"] for row in runs),
    "median_decode_tokens_per_second": statistics.median(row["decode_tokens_per_second"] for row in runs),
    "min_available_memory_mb": min(map(int, (logs / "mem.txt").read_text().split())),
    "outputs_match": len({row["output_sha256"] for row in runs}) == 1,
    "need_rerun": any(
        not 6.63 * 0.9 <= row["prefill_seconds"] <= 6.63 * 1.1
        or not 10.10 * 0.95 <= row["decode_tokens_per_second"] <= 10.10 * 1.05
        for row in runs
    ),
}
print(json.dumps(result, indent=2, ensure_ascii=False))
