"""The tokens buddy-cli makes of a prompt, against those of the tokenizer.

buddy-cli (Text::encodeBpeDP in TextContainer.h) does not merge pairs as BPE
does: it takes the split whose tokens have the largest sum of squared
lengths.

Usage: k3_tokens.py MODEL prompts.jsonl OUT.json
"""

import json
import os
import sys

from transformers import AutoTokenizer


def byte_chars():
    keep = [
        b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174
    ]
    table = {b: chr(b) for b in keep}
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + len(table) - len(keep))
    return table


BYTE_CHARS = byte_chars()


class K3Tokenizer:
    def __init__(self, model_dir):
        # The file vocab.txt is made from (write_qwen4_vocab in import_model.py)
        names = ("tokenizer-compat/tokenizer.json", "tokenizer.json")
        paths = [os.path.join(model_dir, n) for n in names]
        with open(
            next(p for p in paths if os.path.isfile(p)), encoding="utf-8"
        ) as f:
            spec = json.load(f)
        vocab = dict(spec["model"]["vocab"])
        vocab.update(
            {t["content"]: t["id"] for t in spec.get("added_tokens", [])}
        )
        self.vocab = {t.encode(): i for t, i in vocab.items()}
        self.spec = spec

    def split(self, text):
        s = "".join(BYTE_CHARS[b] for b in text.encode()).encode()
        n = len(s)
        score, token, start = [None] * (n + 1), [0] * (n + 1), [0] * (n + 1)
        score[0] = 0
        for i in range(n):
            if score[i] is None:
                continue
            for size in range(1, min(64, n - i) + 1):
                t = self.vocab.get(s[i : i + size])
                if t is None:
                    continue
                new = score[i] + size * size
                if score[i + size] is None or new > score[i + size]:
                    score[i + size], token[i + size], start[i + size] = (
                        new,
                        t,
                        i,
                    )
        ids = []
        while n > 0:
            ids.append(token[n])
            n = start[n]
        return ids[::-1]

    def prompt(self, text, effort="off"):
        """Text::encodeQwen4"""
        ids = [
            248045,
            *self.split(f"system\nReasoning effort is set to {effort}."),
            248046,
            198,
        ]
        ids += [248045, *self.split("user\n" + text), 248046, 198]
        ids += [248045, *self.split("assistant\n"), 248068]
        return ids + [248069] if effort == "off" else ids


def main():
    model_dir, prompts, out = sys.argv[1:4]
    k3 = K3Tokenizer(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    texts = ["用三句话介绍一下 RISC-V。"]
    with open(prompts, encoding="utf-8") as f:
        texts.extend(json.loads(line)["prompt"] for line in f)
    res = {"prompts": []}
    for text in texts:
        want = tok(text, add_special_tokens=False)["input_ids"]
        got = k3.split(text)
        at = [i for i, (a, b) in enumerate(zip(want, got)) if a != b]
        res["prompts"].append(
            {
                "prompt": text[:60],
                "tokens": len(want),
                "tokens_k3": len(got),
                "same": want == got,
                "differ_at": at,
                "example": [
                    [tok.decode([x]) for x in ids[at[0] : at[0] + 3]]
                    for ids in (want, got)
                ]
                if at
                else None,
            }
        )
        print(res["prompts"][-1], flush=True)
    # Is a merge's rank the order of its token id? Then BPE needs no merge list.
    vocab = k3.spec["model"]["vocab"]
    merges = [
        m.split(" ") if isinstance(m, str) else m
        for m in k3.spec["model"]["merges"]
    ]
    ids = [vocab["".join(m)] for m in merges]
    res["merges"] = len(ids)
    res["merges_out_of_id_order"] = sum(a >= b for a, b in zip(ids, ids[1:]))
    res["pre_tokenizer"] = k3.spec.get("pre_tokenizer")
    res["normalizer"] = k3.spec.get("normalizer")
    print({k: v for k, v in res.items() if k.startswith("merges")})
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
