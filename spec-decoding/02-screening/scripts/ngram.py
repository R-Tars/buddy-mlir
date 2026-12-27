"""Tokens per step of prompt-lookup (n-gram) drafts, simulated on greedy
outputs.

Usage: ngram.py tokens.jsonl OUT.json
"""

import json
import sys


def draft(hist, k):
    for n in (3, 2, 1):
        if len(hist) <= n:
            continue
        key = hist[-n:]
        for s in range(len(hist) - n - 1, -1, -1):
            if hist[s : s + n] == key:
                return hist[s + n : s + n + k]
    return []


def simulate(prompt, out, k):
    """The rows of every verification step: 1 where nothing matched."""
    pos, widths = 1, []  # the prefill gives the first token
    while pos < len(out):
        d = draft(prompt + out[:pos], k)
        hit = 0
        while (
            hit < len(d) and pos + hit < len(out) and d[hit] == out[pos + hit]
        ):
            hit += 1
        pos += hit + 1
        widths.append(next(w for w in (1, 2, 3, 4, 8) if w > len(d) or w == 8))
    return len(out) - 1, widths


tot = {}
with open(sys.argv[1], encoding="utf-8") as input_file:
    for line in input_file:
        r = json.loads(line)
        for k in (1, 3, 7):
            tokens, widths = simulate(r["prompt_ids"], r["output_ids"], k)
            for kind in (r["class"], "all"):
                acc = tot.setdefault(kind, {}).setdefault(str(k), [0, []])
                acc[0] += tokens
                acc[1] += widths

res = {}
for kind, v in tot.items():
    for k, (tokens, widths) in v.items():
        n = max(len(widths), 1)
        share = {
            str(w): round(widths.count(w) / n, 4) for w in sorted(set(widths))
        }
        res.setdefault(kind, {})[k] = {
            "tokens_per_step": round(tokens / n, 3),
            "rows": share,
        }
with open(sys.argv[2], "w", encoding="utf-8") as output_file:
    json.dump(res, output_file, indent=1)
print(json.dumps(res, indent=1))
