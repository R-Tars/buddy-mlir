"""Write the task 021 prompts and their measured Qwen4 token counts."""

import argparse
import json
import subprocess
from pathlib import Path


def prepare(previous, count):
    old = {item["id"]: item for item in previous["prompts"]}
    old_instruction, body = old[6]["text"].split("\n\n", 1)
    long_body = previous["long_prompts"][0]["text"].replace(
        old_instruction + "\n\n", ""
    )
    rows = [
        (
            100,
            "code",
            "用 Python 写一个命令行工具，统计一个目录下各种后缀文件的数量和总大小，按大小排序输出。",
        ),
        (
            101,
            "code",
            "Write a Rust function that parses a simple INI file into nested maps, with error handling and three tests.",
        ),
        (
            102,
            "code",
            "写一条 SQL，找出每个部门工资最高的三个人，再解释每一部分的作用。",
        ),
        (
            103,
            "math",
            "一个袋子里有 5 个红球和 7 个蓝球，不放回地取 3 个，求至少取到 2 个红球的概率，写出完整步骤。",
        ),
        (
            104,
            "math",
            "Solve the system 2x + 3y - z = 5, x - y + 2z = 3, 3x + y + z = 10 step by step and check the answer.",
        ),
        (
            105,
            "math",
            "证明根号 2 是无理数，再用同样的方法说明根号 3 也是无理数。",
        ),
        (
            106,
            "summary",
            "Summarize the text below in five sentences for a high school student.\n\n"
            + long_body,
        ),
        (
            107,
            "summary",
            "把下面的英文改写成一段适合公众号的中文介绍，不超过 300 字。\n\n"
            + body,
        ),
        (
            108,
            "summary",
            "Extract every date, name and number from the text below into a table.\n\n"
            + body,
        ),
        (
            109,
            "chat",
            "我和室友因为打扫卫生的事情闹得不愉快，应该怎么和对方谈？",
        ),
        (
            110,
            "chat",
            "Plan a relaxed four-day trip to Kyoto in autumn for two people who like food and gardens.",
        ),
        (111, "chat", "以“雨夜的末班车”为题写一个短篇故事的开头。"),
    ]
    prompts = [
        {
            "id": key,
            "type": category,
            "text": text,
            "tokens": count(text, "off"),
        }
        for key, category, text in rows
    ]
    for prompt in prompts:
        if prompt["id"] in (100, 103, 107, 109):
            prompt["low_tokens"] = count(prompt["text"], "low")
    if 2048 - prompts[6]["tokens"] < 100:
        raise ValueError("prompt 106 leaves fewer than 100 tokens in context")
    return prompts, {
        "task": "021",
        "model_build": "mtp2",
        "prompts": [*prompts, old[9], old[11]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("counter", type=Path)
    parser.add_argument("vocab", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("queue", type=Path)
    args = parser.parse_args()

    def count(prompt, reasoning):
        return int(
            subprocess.check_output(
                [args.counter, args.vocab, reasoning], input=prompt, text=True
            )
        )

    prompts, queue = prepare(json.loads(args.previous.read_text()), count)
    with args.prompts.open("w") as stream:
        for prompt in prompts:
            print(json.dumps(prompt, ensure_ascii=False), file=stream)
    args.queue.write_text(
        json.dumps(queue, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
