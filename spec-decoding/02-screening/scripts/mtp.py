"""Tokens per step of the MTP drafts, from a vLLM server.

Usage: mtp.py URL MODEL_NAME prompts.jsonl OUT.json [MAX_TOKENS]
The server runs with 3 draft tokens and
--per-request-spec-decode-metrics detailed.
"""

import json
import sys
import urllib.request

url, model, prompts, out = sys.argv[1:5]
max_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 384


def post(prompt):
    text = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    body = {
        "model": model,
        "prompt": text,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=1800))


def find(obj, key):
    """The value of `key` anywhere in the response."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        obj = list(obj.values())
    if isinstance(obj, list):
        for v in obj:
            r = find(v, key)
            if r is not None:
                return r
    return None


acc = {}
raw = []
with open(prompts, encoding="utf-8") as input_file:
    for line in input_file:
        p = json.loads(line)
        m = find(post(p["prompt"]), "speculative_decoding")
        assert m and m.get("per_step_accepted"), f"no per-step metrics: {m}"
        raw.append({"id": p["id"], "class": p["class"], "metrics": m})
        for kind in (p["class"], "all"):
            acc.setdefault(kind, []).extend(m["per_step_accepted"])
        print(p["id"], p["class"], m.get("mean_acceptance_length"), flush=True)

# k drafts keep min(accepted, k) of them, plus the target's own token
res = {
    c: {
        str(k): round(1 + sum(min(a, k) for a in v) / len(v), 3)
        for k in (1, 2, 3)
    }
    for c, v in acc.items()
}
with open(out, "w", encoding="utf-8") as output_file:
    json.dump({"tokens_per_step": res, "raw": raw}, output_file, indent=1)
print(json.dumps(res, indent=1))
