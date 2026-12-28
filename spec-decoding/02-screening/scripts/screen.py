"""Estimated decode speedup on the K3 of each speculative method.

Usage: screen.py DATA_DIR
Reads overlap.json, ngram.json, accept.json (accept.py) and bench.json there
(each may be missing: published or documented values are then used, and named).

Four cases:
  today   the kernels the repository has, as measured on the K3
  dense   new small-row matrix kernels for the dense layers, 1.25x one row
          (the estimate of spacemit-k3-rejected-ideas.md); the MoE of today
  likely  such kernels for the MoE too: 1.25x the time to read the weights
          of the experts in use
  best    both kernels limited by reading the weights only
"likely" and "best" are estimates: nobody has written these kernels.
The verdicts use them.
"""

import json
import os
import sys

data = sys.argv[1]
used = []


def load(name):
    path = os.path.join(data, name)
    if os.path.exists(path):
        used.append(name)
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


# ms of one decode step (docs/K3Qwen4MoE.md)
MOE = 32.7
DENSE = 16.7 + 10.7 + 10.1 + 4.0  # qkv / z, LM head, out / o, attention
LOWRANK = 8.0
GDR = 4.6
OTHER = 7.0
GAPS = 7.0
LM_HEAD = 10.7
T1 = MOE + DENSE + LOWRANK + GDR + OTHER + GAPS

overlap = load("overlap.json")
if overlap is None:
    # independent, uniform choices of 8 of 256: the most experts possible
    overlap = {
        "all": {str(w): 256 * (1 - (1 - 8 / 256) ** w) for w in (1, 2, 3, 4, 8)}
    }
bench = load("bench.json") or {}
CASES = ("today", "dense", "likely", "best")
DENSE_NOW = {2: 2.0, 3: 2.35, 4: 2.35, 8: 4.5}  # rejected-ideas.md


def measured(kind, w, one=1.0):
    """The measured value for w rows; between two measured widths, linear.
    None without measurements."""
    if not bench.get(kind):
        return None
    points = {1: one, **{int(k): float(v) for k, v in bench[kind].items()}}
    if w in points:
        return points[w]
    lo = max(k for k in points if k < w)
    hi = min(k for k in points if k > w)
    return points[lo] + (points[hi] - points[lo]) * (w - lo) / (hi - lo)


def verify_ms(w, cls, case):
    """One verification of w rows, with the copy of the recurrent state."""
    d = overlap.get(cls, overlap["all"])[str(w)]
    read = (d + 1) / 9  # weights to read against one row, shared expert too
    moe = {"best": read, "likely": 1.25 * read}.get(case)
    if moe is None:
        moe = measured("moe", w)  # with the experts of "all"
        if moe is None:
            moe = read
        else:
            moe *= (d + 1) / (overlap["all"][str(w)] + 1)
            moe = min(moe, w)  # or call the one-row kernel w times
    rows = {"best": 1 + 0.5 * (w - 1)}.get(case, w)
    gdr = measured("gdr_ms", w, None)  # ms of one of the 30 layers
    gdr = GDR * rows if gdr is None else 30 * gdr
    # the vector kernels take 1 row or a multiple of 4
    now = measured("dense_rvv", 4 * ((w + 3) // 4)) or DENSE_NOW[w]
    dense = {"best": 1.0, "today": now}.get(case, 1.25)
    copy = bench.get("copy_ms") or {"best": 3.0}.get(case, 5.0)
    low_rank = {"best": 1.0, "today": w}.get(case, 1 + 0.5 * (w - 1))
    return (
        MOE * moe
        + DENSE * dense
        + LOWRANK * low_rank
        + gdr
        + OTHER * rows
        + GAPS
        + copy
    )


def draft_ms(method, k, case):
    if method == "ngram":
        return 0.0
    if method == "mtp":  # one layer and the LM head per draft token
        return k * (LM_HEAD + {"best": 1.0, "today": 3.0}.get(case, 2.0))
    # DFlash2: 395M parameters (~220 MB in int4) and the LM head, once
    return {"best": 20.0, "today": 60.0}.get(case, 28.0)


def geometric(mean, k_from, k_to):
    """Tokens per step with k_to drafts from the mean with k_from, every
    draft accepted with the same probability."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        lo, hi = (
            (p, hi) if sum(p**i for i in range(k_from + 1)) < mean else (lo, p)
        )
    return sum(lo**i for i in range(k_to + 1))


# (method, drafts) -> {class: tokens per step}
tps = {}
ngram = load("ngram.json")
if ngram:
    for k in (1, 3, 7):
        tps["ngram", k] = {
            c: v[str(k)]["tokens_per_step"] for c, v in ngram.items()
        }
else:
    tps["ngram", 7] = {"all": 1.31}  # rejected-ideas.md, another model
accept = load("accept.json")
if accept:  # as K3 runs it: reasoning off
    for method, classes in accept["tokens_per_step"]["off"].items():
        for k in classes["all"]:
            tps[method, int(k)] = {c: v[k] for c, v in classes.items()}
else:
    for k in (1, 2, 3):  # llama.cpp, one repetitive JSON prompt
        tps["mtp", k] = {"all": geometric(2.76, 3, k)}
    # Published for RadixArk/Qwen4-35B-A3B-Dflash2, greedy, 7 drafts
    DFLASH = {"all": 4.664, "code": 4.88, "math": 5.59, "chat": 3.008}
    for k in (3, 7):
        tps["dflash2", k] = {c: geometric(v, 7, k) for c, v in DFLASH.items()}

print("data:", ", ".join(used) or "none")
print(f"plain decode step: {T1:.1f} ms")
print(
    "| method | drafts | prompts | tokens/step | step cost, likely | speedup today | dense | likely | best |"
)
print("|---|---|---|---|---|---|---|---|---|")
best = {}
out = []


def step_ms(method, k, cls, case):
    """One step: the drafts and their verification. An n-gram step without
    a match is a plain decode step."""
    if method == "ngram" and ngram:
        rows = ngram[cls][str(k)]["rows"]
        return sum(
            p * (T1 if w == "1" else verify_ms(int(w), cls, case))
            for w, p in rows.items()
        )
    return verify_ms(k + 1, cls, case) + draft_ms(method, k, case)


for (method, k), classes in tps.items():
    for cls, t in classes.items():
        s = {c: t * T1 / step_ms(method, k, cls, c) for c in CASES}
        tw = step_ms(method, k, cls, "likely") / T1
        print(
            f"| {method} | {k} | {cls} | {t:.2f} | {tw:.2f} | {s['today']:.2f} "
            f"| {s['dense']:.2f} | {s['likely']:.2f} | {s['best']:.2f} |"
        )
        out.append(
            {
                "method": method,
                "drafts": k,
                "class": cls,
                "tokens_per_step": t,
                "step_ratio": tw,
                **s,
            }
        )
        if cls == "all" and s["likely"] > best.get(method, (0,))[0]:
            best[method] = (s["likely"], s["best"], k, s["today"], s["dense"])
print()
for method, (likely, top, k, today, dense) in sorted(
    best.items(), key=lambda x: -x[1][0]
):
    verdict = (
        "shortlist" if likely >= 1.15 else "drop" if top < 1.10 else "undecided"
    )
    print(
        f"{method}: {verdict} (drafts {k}, today {today:.2f}, dense {dense:.2f}, likely {likely:.2f}, best {top:.2f})"
    )
with open(os.path.join(data, "screen.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
