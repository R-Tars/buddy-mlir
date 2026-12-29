#!/usr/bin/env python3
"""Summarize the real-model verification timings recorded on K3."""

import csv
from pathlib import Path
from statistics import median, quantiles
from typing import NamedTuple

DATA = Path(__file__).resolve().parents[1] / "data"
TARGET_MS = 187.0
WARMUP_ROUNDS = 3
CASES = (
    ("code", "代码", 47, 2.72),
    ("math", "数学", 70, 2.79),
    ("summary", "摘要", 180, 2.35),
    ("chat", "聊天", 37, 2.06),
)


class Timings(NamedTuple):
    decode: float
    verify: float
    verify_p90: float
    commit: tuple[float, float, float]
    verify_commit_three: float
    three_samples: int


def read_case(name):
    path = DATA / f"k3-verify-{name}.csv"
    with path.open(newline="") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if int(row["round"]) >= WARMUP_ROUNDS
        ]


def measure(rows):
    decode = [
        float(row["decode_ms"]) for row in rows if row["phase"] == "decode"
    ]
    pairs = [
        (int(row["accepted"]), float(row["verify_ms"]), float(row["commit_ms"]))
        for row in rows
        if row["phase"] in ("verify", "mixed") and row["verify_ms"]
    ]
    verify = [v for _, v, _ in pairs]
    commit_one, commit_two, commit_three = (
        median(c for accepted, _, c in pairs if accepted == count)
        for count in (1, 2, 3)
    )
    three = [v + c for accepted, v, c in pairs if accepted == 3]
    return Timings(
        median(decode),
        median(verify),
        quantiles(verify, n=10, method="inclusive")[8],
        (commit_one, commit_two, commit_three),
        median(three),
        len(three),
    )


def print_row(label, length, result):
    verdict = "达标" if result.verify_commit_three <= TARGET_MS else "未达标"
    one, two, three = result.commit
    print(
        f"| {label} | {length} | {result.decode:.3f} | {result.verify:.3f} | "
        f"{result.verify_p90:.3f} | {one:.3f} | {two:.3f} | {three:.3f} | "
        f"{result.verify_commit_three:.3f} | {result.three_samples} | "
        f"{verdict} | {result.verify_commit_three / result.decode:.3f}× |"
    )


def main():
    regular = [
        (label, length, read_case(name)) for name, label, length, _ in CASES
    ]
    combined = measure([row for _, _, rows in regular for row in rows])
    long_context = measure(read_case("long"))
    print("# K3 真实模型验证与提交")
    print()
    print("耗时单位为 ms。每个用例、每个阶段剔除前 3 轮。")
    print(
        "验证统计合并 `verify` 和 `mixed` 两阶段的验证调用，P90 使用线性插值。"
    )
    print(
        "3 行总耗时先逐轮相加再取中位数。倍数为该中位数除以普通解码单步中位数。"
    )
    print()
    print(
        "| 提示词 | Token 数 | 普通解码中位数 | 验证中位数 | 验证 P90 | "
        "提交 1 行 | 提交 2 行 | 提交 3 行 | 验证加提交 3 行 | 3 行样本数 | "
        "187 ms 门槛 | 倍数 |"
    )
    print(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"
    )
    for label, length, rows in regular:
        print_row(label, length, measure(rows))
    print_row("四条正式用例合并", "47、70、180、37", combined)
    print_row("长上下文（摘要）", 1800, long_context)

    print()
    print("## 平均提速估算")
    print()
    print("草稿耗时是推算，每个草稿按 12.7 ms。分母按任务公式加 26.4 ms。")
    print(
        "各行沿用四条正式用例合并的普通解码、验证和提交 2 行中位数，仅替换接受行数。"
    )
    print()
    for label, accepted in [("平均", 2.44)] + [
        (label, avg) for _, label, _, avg in CASES
    ]:
        speedup = (
            accepted
            * combined.decode
            / (combined.verify + combined.commit[1] + 26.4)
        )
        print(f"- {label}（{accepted:.2f} 行）{speedup:.3f}×")


if __name__ == "__main__":
    main()
