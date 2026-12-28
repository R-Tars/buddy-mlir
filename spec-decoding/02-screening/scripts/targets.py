"""Greedy outputs of the original weights, with the hidden states the MTP
layer and DFlash2 read. On the CPU; restarts where it stopped.

Usage: targets.py MODEL prompts.jsonl OUT_DIR MAX_NEW EFFORT...
Writes OUT_DIR/tokens-EFFORT.jsonl, OUT_DIR/riscv-k3.json and
OUT_DIR/hidden/EFFORT-ID.pt (not for the repository).
"""

import json
import os
import sys
import time

import torch
from k3_tokens import K3Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, prompts, out_dir, max_new, *efforts = sys.argv[1:]
max_new = int(max_new)
TAPS = (19, 23, 27, 31, 35)  # target_layer_ids of the DFlash2 draft
os.makedirs(os.path.join(out_dir, "hidden"), exist_ok=True)

tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir, dtype="auto", device_map="cpu"
).eval()
mixer = next(
    m for n, m in model.named_modules() if n.endswith("hyper_connection_mixer")
)
layers = next(
    m
    for n, m in model.named_modules()
    if n.endswith("layers") and hasattr(m[0], "attn_hyper_connection")
)
seen = {}
# What layer i + 1 reads after the mix of its streams: what SGLang captures
# for target_layer_ids i
for i in TAPS:
    layers[i + 1].attn_hyper_connection.register_forward_hook(
        lambda _m, _i, out, i=i: seen.__setitem__(i, out[0][0].clone())
    )
mixer.register_forward_pre_hook(
    lambda _m, args: seen.__setitem__("streams", args[0][0].clone())
)


def generate(ids, limit):
    inp = torch.tensor([ids])
    with torch.no_grad():
        seq = model.generate(
            inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=limit,
            do_sample=False,
        )
    return seq[0].tolist()[len(ids) :]


# The prompt K3 answered wrongly, split as buddy-cli splits it
path = os.path.join(out_dir, "riscv-k3.json")
if not os.path.exists(path):
    prompt = "用三句话介绍一下 RISC-V。"
    ids = K3Tokenizer(model_dir).prompt(prompt)
    answer = generate(ids, 128)
    res = {
        "prompt": prompt,
        "prompt_ids": ids,
        "text": tok.decode(answer, skip_special_tokens=True),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("K3 tokens ->", res["text"], flush=True)

for effort in efforts:
    with open(prompts, encoding="utf-8") as prompt_file:
        for line in prompt_file:
            p = json.loads(line)
            path = os.path.join(out_dir, "hidden", f"{effort}-{p['id']}.pt")
            if os.path.exists(path):
                continue
            start = time.time()
            text = (
                f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
                f"<|im_start|>user\n{p['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>"
                + ("</think>" if effort == "off" else "")
            )
            ids = tok(text, add_special_tokens=False)["input_ids"]
            out = generate(ids, max_new)
            seq = torch.tensor([ids + out])
            seen.clear()
            with torch.no_grad():
                logits = model(
                    input_ids=seq,
                    attention_mask=torch.ones_like(seq),
                    use_cache=False,
                ).logits[0]
            again = logits[len(ids) - 1 : -1].argmax(-1).tolist()
            same = sum(a == b for a, b in zip(again, out)) / len(out)
            torch.save(
                {
                    "id": p["id"],
                    "class": p["class"],
                    "prompt_len": len(ids),
                    "ids": ids + out,
                    "taps": torch.cat([seen[i] for i in TAPS], -1),
                    "streams": seen["streams"],
                    "same": same,
                },
                path + ".tmp",
            )
            os.replace(path + ".tmp", path)
            with open(
                os.path.join(out_dir, f"tokens-{effort}.jsonl"), "a"
            ) as f:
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
            print(
                effort,
                p["id"],
                p["class"],
                len(ids),
                "+",
                len(out),
                f"same {same:.3f} {time.time() - start:.0f}s",
                flush=True,
            )
