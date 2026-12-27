"""Greedy generation with transformers, and the distinct experts of W
consecutive generated tokens.

Usage: overlap.py MODEL prompts.jsonl OUT_DIR [MAX_NEW]
Writes OUT_DIR/tokens.jsonl (token ids) and OUT_DIR/overlap.json.
"""

import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, prompts, out_dir = sys.argv[1:4]
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 384
WIDTHS = (1, 2, 3, 4, 8)
os.makedirs(out_dir, exist_ok=True)

tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir, dtype="auto", device_map="auto"
).eval()

picks = {}  # router -> chosen experts [tokens, top_k] of the last forward
routers = [
    (name, mod)
    for name, mod in model.named_modules()
    if type(mod).__name__.endswith("TopKRouter")
]
assert routers, "no MoE router found"
for name, mod in routers:
    mod.register_forward_hook(
        lambda _m, _i, out, name=name: picks.__setitem__(name, out[2].cpu())
    )


def encode(prompt):
    # The scaffold of buddy-cli (encodeQwen4, reasoning off)
    text = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    return tok(text, add_special_tokens=False)["input_ids"]


sums = {}  # (class, width) -> [sum of distinct experts, windows]
with (
    open(prompts, encoding="utf-8") as input_file,
    open(os.path.join(out_dir, "tokens.jsonl"), "w", encoding="utf-8") as f,
):
    for line in input_file:
        p = json.loads(line)
        ids = encode(p["prompt"])
        inp = torch.tensor([ids], device=model.device)
        with torch.no_grad():
            seq = model.generate(
                inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_new,
                do_sample=False,
            )
            picks.clear()
            model(
                input_ids=seq,
                attention_mask=torch.ones_like(seq),
                use_cache=False,
            )
        out = seq[0].tolist()[len(ids) :]
        f.write(
            json.dumps(
                {
                    "id": p["id"],
                    "class": p["class"],
                    "prompt_ids": ids,
                    "output_ids": out,
                }
            )
            + "\n"
        )
        f.flush()
        for name, _ in routers:
            sel = picks[name][len(ids) :]
            for w in WIDTHS:
                for s in range(0, len(sel) - w + 1):
                    d = sel[s : s + w].unique().numel()
                    for key in ((p["class"], w), ("all", w)):
                        acc = sums.setdefault(key, [0, 0])
                        acc[0] += d
                        acc[1] += 1
        print(p["id"], p["class"], len(ids), "+", len(out), flush=True)

res = {}
for (kind, w), (total, n) in sums.items():
    res.setdefault(kind, {})[str(w)] = round(total / n, 2)
with open(
    os.path.join(out_dir, "overlap.json"), "w", encoding="utf-8"
) as output_file:
    json.dump(res, output_file, indent=1)
print(json.dumps(res, indent=1))
