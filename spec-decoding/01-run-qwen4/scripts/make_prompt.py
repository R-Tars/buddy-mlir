"""Write a prompt of at most 511 tokens, the Qwen4 chat scaffold included."""
import sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
words = open(sys.argv[2], encoding="utf-8").read().split()
out = sys.argv[3]


def count(prompt):
    # The scaffold of encodeQwen4 (buddy/LLM/TextContainer.h): 9 special ids
    parts = (
        "system\nReasoning effort is set to off.",
        "user\n" + prompt,
        "assistant\n",
    )
    return 9 + sum(len(tok.encode(p, add_special_tokens=False)) for p in parts)


head = "Explain the following document in detail, in at least 400 words.\n\n"
n = 0
while n < len(words) and count(head + " ".join(words[: n + 1])) <= 511:
    n += 1
prompt = head + " ".join(words[:n])
open(out, "w", encoding="utf-8").write(prompt)
print(count(prompt))
