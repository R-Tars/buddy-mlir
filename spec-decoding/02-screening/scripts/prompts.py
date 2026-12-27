"""Write the 12 screening prompts to prompts.jsonl (4 classes, 3 each)."""

import json
import sys

CODE = """def load(path):
    rows = []
    for line in open(path):
        parts = line.strip().split(",")
        if len(parts) != 3:
            continue
        rows.append((parts[0], int(parts[1]), float(parts[2])))
    return rows

def total(rows):
    s = 0
    for name, count, price in rows:
        s += count * price
    return s
"""
TEXT = (
    "RISC-V is an open instruction set architecture developed at UC Berkeley "
    "starting in 2010. Unlike proprietary architectures, its specification is "
    "free to use, so companies and universities can design compatible chips "
    "without paying licence fees. The base integer instruction set is small, "
    "and optional extensions add multiplication, atomics, floating point and "
    "vectors. The vector extension does not fix the register width: the same "
    "binary runs on machines with 128-bit and 1024-bit registers. Chips now "
    "range from microcontrollers to application processors, and Linux "
    "distributions ship RISC-V builds. The main challenges are software "
    "maturity, fragmentation between vendor extensions, and performance "
    "compared with established designs."
)
PROMPTS = [
    (
        "code",
        "Write a Python class for an LRU cache with get, put and a size limit, then unit tests for it.",
    ),
    (
        "code",
        "用 C++ 写一个线程安全的有界队列，支持阻塞的 push 和 pop，并给出一个使用示例。",
    ),
    (
        "code",
        "Rewrite this code with type hints, docstrings and error handling. Output the full code.\n\n"
        + CODE,
    ),
    (
        "math",
        "A tank is filled by pipe A in 6 hours and by pipe B in 4 hours, and drained by pipe C in 12 hours. All three are open. How long until it is full? Show every step.",
    ),
    (
        "math",
        "求函数 f(x) = x^3 - 6x^2 + 9x + 2 在区间 [0, 5] 上的最大值和最小值，写出完整步骤。",
    ),
    (
        "math",
        "Prove by induction that the sum of the first n odd numbers is n squared, then check it for n = 1 to 8.",
    ),
    (
        "summary",
        "Summarize the text below in about 200 words, then list its key points.\n\n"
        + TEXT,
    ),
    ("summary", "把下面的英文翻译成中文，再列出五个要点。\n\n" + TEXT),
    (
        "summary",
        "Turn the text below into a FAQ with six questions and answers.\n\n"
        + TEXT,
    ),
    ("chat", "我想在三个月内学会游泳，请给我一个每周的训练计划和注意事项。"),
    (
        "chat",
        "What are the trade-offs between living in a big city and in a small town? Give a balanced answer.",
    ),
    ("chat", "给一个刚入职的程序员写一封信，谈谈如何和同事沟通、如何成长。"),
]
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for i, (kind, prompt) in enumerate(PROMPTS):
        f.write(
            json.dumps(
                {"id": i, "class": kind, "prompt": prompt}, ensure_ascii=False
            )
            + "\n"
        )
print(len(PROMPTS), "prompts")
