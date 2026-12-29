"""Verify K3 task 021 results and prepare sanitized measurement records."""

import argparse
import csv
import importlib
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SPEC / "05-runtime/bench"), str(SPEC / "07-mtp-k3/bench")]
bench = importlib.import_module("benchmark-k3")
queue_check = importlib.import_module("verify-k3-queue")
previous = importlib.import_module("analyze-queue")
runner = importlib.import_module("run-on-k3")


def planned_cases(config):
    if config["task"] != "021" or config["model_build"] != "mtp2":
        raise ValueError("expected a task 021 MTP queue")
    cases = {}
    for group, prompt, steps in bench.mtp_021_cases(config):
        cases[f"{group.lower()}-{prompt['id']}"] = (
            group,
            prompt,
            {
                "task": "021",
                "prompt": prompt["text"],
                "model_build": "mtp2",
                "max_tokens": steps,
                "draft_ids": None,
                "sampling": [],
                "mtp": group in {"D", "DT", "chat-mtp"},
                "log_drafts": False,
                "reasoning": "low" if group in {"PT", "DT"} else "off",
                "smoke_chat": group.startswith("chat-"),
            },
        )
    if len(cases) != 38:
        raise ValueError("expected 36 measurements and two smoke runs")
    return cases


def memory_summary(source, prefill_ms):
    memory = source / "memory.tsv"
    if not memory.is_file():
        return None
    with memory.open() as stream:
        samples = list(csv.DictReader(stream, delimiter="\t"))
    if not samples:
        return None
    lowest = min(samples, key=lambda record: int(record["available_kib"]))
    return {
        "phase": bench.memory_phase(samples, lowest, prefill_ms),
        **{
            key: int(value) if value else None
            for key, value in lowest.items()
            if key.endswith("_kib")
        },
    }


def verify_chat_output(source, row):
    with (source / "stdout.jsonl").open() as stream:
        tokens = (json.loads(line) for line in stream)
        answer = "".join(
            token["text"]
            for token in tokens
            if token["event"] == "token" and not token["stopped"]
        )
    per_round = row["tokens_per_round"] if row["rounds"] else "n/a"
    summary = (
        f"[Qwen4] output_tokens={row['output_tokens']} "
        f"decode_tok_s={row['decode_tok_s']} tokens_per_round={per_round}"
    )
    captured = (source / "supervisor.log").read_bytes().decode()
    if not answer.strip() or captured != f"{answer}\n{summary}\n":
        raise ValueError(
            f"{source.name} chat output differs from its token stream"
        )


def verify(config, snapshot):
    status = json.loads((snapshot / "queue-status.json").read_text())
    cases = planned_cases(config)
    if status["state"] not in {"running", "done", "failed", "gave-up"}:
        raise ValueError("unexpected queue state")
    completed = {entry["label"]: entry for entry in status["completed"]}
    skipped = {entry["label"]: entry for entry in status["skipped"]}
    if len(completed) != len(status["completed"]) or len(skipped) != len(
        status["skipped"]
    ):
        raise ValueError("duplicate case in queue status")
    finished = completed.keys() | skipped.keys()
    if (
        completed.keys() & skipped.keys()
        or finished != set(list(cases)[: len(finished)])
        or status["state"] == "done"
        and finished != cases.keys()
    ):
        raise ValueError("queue results do not match the planned prefix")

    attempts = []
    results = {}
    histories = defaultdict(list)
    directories = set()
    for entry in status["attempts"]:
        label, name = entry["case"], entry["directory"]
        history = histories[label]
        expected_name = f"{label}-retry-{len(history)}" if history else label
        if name != expected_name or name in directories or label not in cases:
            raise ValueError(f"unexpected attempt {name}")
        directories.add(name)
        group, prompt, request = cases[label]
        source = snapshot / "runs" / name
        if json.loads((source / "request.json").read_text()) != request:
            raise ValueError(f"{name} used different generation settings")
        queue_check.read_load(source / "load-before.txt")
        queue_check.read_load(source / "load-after.txt")
        exit_code = int((source / "exit").read_text())
        if (
            entry["exit_code"] != exit_code
            or (source / "mtp-drafts.csv").exists()
        ):
            raise ValueError(f"{name} has inconsistent exit or draft logging")
        if history and (
            history[-1] not in {runner.MEMORY_STOP, runner.PREFLIGHT_DEFERRED}
            or history.count(runner.MEMORY_STOP) >= 2
        ):
            raise ValueError(f"{name} retries a terminal attempt")
        history.append(exit_code)
        timing = None
        if exit_code == 0:
            ids, stopped, row = bench.case_result(
                source, None, mtp=request["mtp"], mtp_build=True, task_021=True
            )
            timing = row["prefill_ms"]
            if request["smoke_chat"]:
                verify_chat_output(source, row)
            if label in completed:
                checked = completed[label]
                expected_row = {
                    "group": group,
                    "prompt": prompt["id"],
                    "prompt_tokens": prompt["tokens"],
                    **row,
                }
                if checked["directory"] != name or any(
                    value != checked["row"][key]
                    for key, value in expected_row.items()
                ):
                    raise ValueError(f"{name} has inconsistent statistics")
            results[label] = {
                "ids": ids,
                "stopped": stopped,
                "row": row,
                "name": name,
            }

        memory = memory_summary(source, timing)
        if exit_code == runner.MEMORY_STOP and (
            memory is None or memory["available_kib"] >= runner.MTP_LOW
        ):
            raise ValueError(f"{name} stopped without a low-memory sample")
        attempts.append(
            {**entry, "group": group, "prompt": prompt["id"], "memory": memory}
        )

    if (
        list(histories) != list(cases)[: len(histories)]
        or not finished <= histories.keys()
    ):
        raise ValueError("attempt order differs from the queue plan")
    for label, entry in skipped.items():
        if (
            histories[label].count(runner.MEMORY_STOP) != 2
            or entry["reason"] != "memory"
        ):
            raise ValueError(f"{label} was skipped without two memory stops")
    if not completed.keys() <= results.keys():
        raise ValueError("missing successful run in queue snapshot")
    return status, results, attempts


def summarize(pairs):
    pairs = [pair for pair in pairs if pair["identical"]]

    def speed(row, with_prefill):
        plain = row["plain"]
        mtp = row["mtp"]
        return (
            plain["decode_ms"] + (plain["prefill_ms"] if with_prefill else 0)
        ), (mtp["decode_ms"] + (mtp["prefill_ms"] if with_prefill else 0))

    def ratios(with_prefill):
        timings = [speed(pair, with_prefill) for pair in pairs]
        if not timings or not all(a > 0 and b > 0 for a, b in timings):
            return None, None
        return statistics.mean(a / b for a, b in timings), sum(
            a for a, _ in timings
        ) / sum(b for _, b in timings)

    decode_mean, decode_ratio = ratios(False)
    answer_mean, answer_ratio = ratios(True)
    rounds = sum(pair["mtp"]["rounds"] for pair in pairs)
    return {
        "pairs": len(pairs),
        "decode_mean": decode_mean,
        "decode_ratio": decode_ratio,
        "answer_mean": answer_mean,
        "answer_ratio": answer_ratio,
        "tokens_per_round": (
            sum(
                pair["mtp"]["rounds"] + pair["mtp"]["accepted_drafts"]
                for pair in pairs
            )
            / rounds
            if rounds
            else None
        ),
    }


def find_shutdowns(results):
    shutdowns = []
    plain_groups = {"d": "p", "dt": "pt", "chat-mtp": "chat-plain"}
    for label, result in results.items():
        mtp = result["row"]
        if mtp["disable_round"] is None:
            continue
        group, key = label.rsplit("-", 1)
        ordinary = results.get(f"{plain_groups[group]}-{key}")
        plain = ordinary["row"] if ordinary else None
        plain_ms = round_ms = None
        if plain and plain["output_tokens"] > 1 and plain["decode_ms"] > 0:
            plain_ms = plain["decode_ms"] / (plain["output_tokens"] - 1)
            round_ms = (mtp["decode_ms"] - mtp["plain_steps"] * plain_ms) / mtp[
                "rounds"
            ]
        measured_pair = round_ms is not None and round_ms > 0
        shutdowns.append(
            {
                "case": label,
                "round": mtp["disable_round"],
                "window": 64,
                "window_tokens": mtp["disable_window_tokens"],
                "plain_ms": plain_ms if measured_pair else 97.6,
                "estimated_round_ms": round_ms if measured_pair else 176.1,
                "estimated_break_even": round_ms / plain_ms
                if measured_pair
                else 176.1 / 97.6,
                "basis": "021" if measured_pair else "020",
                "plain_steps": mtp["plain_steps"],
            }
        )
    return shutdowns


def analyze(config, status, results, attempts, baseline):
    by_prompt = {prompt["id"]: prompt for prompt in config["prompts"]}
    baselines = {row["prompt"]: row for row in baseline["speeds"]}
    comparisons = {"new": [], "low": [], "old": []}
    mismatches = []
    for plain_group, mtp_group in (("p", "d"), ("pt", "dt")):
        for key, prompt in by_prompt.items():
            p, d = (
                results.get(f"{group}-{key}")
                for group in (plain_group, mtp_group)
            )
            if p is None or d is None:
                continue
            family = (
                "old" if key < 100 else "low" if plain_group == "pt" else "new"
            )
            plain, mtp = p["row"], d["row"]
            equality = (p["ids"], p["stopped"]) == (d["ids"], d["stopped"])
            if not equality:
                difference = next(
                    (
                        {
                            "index": index,
                            "plain_token": plain_id,
                            "mtp_token": mtp_id,
                        }
                        for index, (plain_id, mtp_id) in enumerate(
                            itertools.zip_longest(p["ids"], d["ids"])
                        )
                        if plain_id != mtp_id
                    ),
                    {
                        "plain_stopped": p["stopped"],
                        "mtp_stopped": d["stopped"],
                    },
                )
                mismatches.append(
                    {"prompt": key, "suite": family, **difference}
                )
            pairs = comparisons[family]
            pairs.append(
                {
                    "prompt": key,
                    "class": prompt["type"] if key >= 100 else "chat",
                    "identical": equality,
                    "plain": plain,
                    "mtp": mtp,
                    **(
                        {"baseline_020": baselines[key]}
                        if family == "old"
                        else {}
                    ),
                }
            )

    new = comparisons["new"]
    summaries = {
        "new": summarize(new),
        "low": summarize(comparisons["low"]),
        **{
            key: summarize([pair for pair in new if pair["class"] == key])
            for key in ("chat", "code", "math", "summary")
        },
    }
    memory = [
        row["memory"]["available_kib"] for row in attempts if row["memory"]
    ]
    minimum = min(memory, default=None)
    speed = summaries["new"]["decode_mean"]
    smoke = {
        label: results[label]["row"]
        for label in ("chat-plain-109", "chat-mtp-109")
        if label in results
    }
    return {
        "state": status["state"],
        "started_at": status["started_at"],
        "ended_at": status["ended_at"],
        "completed": len(status["completed"]),
        "skipped": status["skipped"],
        "minimum_kib": minimum,
        "gates": {
            "token_ids": sum(map(len, comparisons.values())) == 18
            and all(
                pair["identical"]
                for pairs in comparisons.values()
                for pair in pairs
            ),
            "decode_speed": summaries["new"]["pairs"] == 12
            and speed is not None
            and speed >= 1.15,
            "memory": minimum is not None and minimum >= runner.MTP_LOW,
        },
        "comparisons": comparisons,
        "mismatches": mismatches,
        "summary": summaries,
        "shutdowns": find_shutdowns(results),
        "attempts": attempts,
        "smoke": smoke,
    }


def number(value):
    return (
        f"{value:.3f}" if value is not None and math.isfinite(value) else "缺"
    )


def render(data):
    gates = {
        key: "通过" if value else "未达到"
        for key, value in data["gates"].items()
    }
    summary = data["summary"]
    new = summary["new"]
    speed = (
        f"新提示平均解码提速 {number(new['decode_mean'])}×（{new['pairs']}/12 对）。"
        if new["decode_mean"] is not None
        else "新提示平均解码提速缺少有效计时。"
    )
    lines = [
        f"{speed}输出一致性{gates['token_ids']}，提速{gates['decode_speed']}，"
        f"内存{gates['memory']}。",
        "",
        f"K3 队列状态 `{data['state']}`，完成 {data['completed']}/38 项，"
        f"因内存跳过 {len(data['skipped'])} 项。"
        f"观测最低可用内存 {data['minimum_kib']} KiB。",
        "",
        "## 解码和含 prefill 的整次回答",
        "",
        "| 范围 | 对数 | 解码算术平均 | 解码总时间比 | 含 prefill 算术平均 | 含 prefill 总时间比 | 词元/轮 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if data["mismatches"]:
        difference_lines = ["## 输出差异", ""]
        for case in data["mismatches"]:
            prefix = f"- 提示 {case['prompt']}（{case['suite']}）"
            if "index" in case:
                difference_lines.append(
                    f"{prefix}在索引 {case['index']} 的词元不同。"
                    f"普通为 `{case['plain_token']}`，MTP 为 `{case['mtp_token']}`。"
                )
            else:
                difference_lines.append(
                    f"{prefix}的停止标记不同。普通为 `{case['plain_stopped']}`，"
                    f"MTP 为 `{case['mtp_stopped']}`。"
                )
        lines[4:4] = difference_lines + [""]
    for key, values in summary.items():
        cells = [
            number(values[field])
            for field in (
                "decode_mean",
                "decode_ratio",
                "answer_mean",
                "answer_ratio",
                "tokens_per_round",
            )
        ]
        label = {"new": "新提示总体", "low": "推理 low"}.get(key, key)
        lines.append(
            f"| {label} | {values['pairs']} | " + " | ".join(cells) + " |"
        )
    for family, title in (
        ("new", "新提示逐项"),
        ("low", "推理 low 逐项"),
        ("old", "旧提示与 020 对照"),
    ):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| 提示 | 类别 | 普通 decode ms | MTP decode ms | MTP 解码 token/s | 解码提速 | 含 prefill | 词元/轮 | P/D 输出 | 020 M 解码提速 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for pair in data["comparisons"][family]:
            plain, mtp = pair["plain"], pair["mtp"]
            speed = (
                plain["decode_ms"] / mtp["decode_ms"]
                if mtp["decode_ms"] > 0
                else None
            )
            answer = (plain["decode_ms"] + plain["prefill_ms"]) / (
                mtp["decode_ms"] + mtp["prefill_ms"]
            )
            exact = "一致" if pair["identical"] else "不同"
            old = number(pair.get("baseline_020", {}).get("measured"))
            lines.append(
                f"| {pair['prompt']} | {pair['class']} | {plain['decode_ms']:.3f} | "
                f"{mtp['decode_ms']:.3f} | {mtp['decode_tok_s']} | {number(speed)} | "
                f"{number(answer)} | {mtp['tokens_per_round']} | {exact} | {old} |"
            )
        if family == "old":
            lines.extend(
                [
                    "",
                    "| 提示 | 021 MTP ms | 020 M ms | 021 词元/轮 | 020 全程 MTP | 021 回退步数 | 自动关闭轮 |",
                    "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
                ]
            )
            for pair in data["comparisons"]["old"]:
                mtp, old = pair["mtp"], pair["baseline_020"]
                lines.append(
                    f"| {pair['prompt']} | {mtp['decode_ms']:.3f} | {old['m_decode_ms']:.3f} | "
                    f"{mtp['tokens_per_round']} | 是 | {mtp['plain_steps']} | "
                    f"{mtp['disable_round'] or '—'} |"
                )
    lines.extend(["", "## 自动关闭", ""])
    if data["shutdowns"]:
        lines.extend(
            [
                "盈亏线按本项估计的投机每轮耗时除以对照的普通单步耗时计算。"
                "投机每轮耗时由整段 MTP 解码扣除普通步数的估算耗时后求得。"
                "缺少可用配对计时时采用 020 的 176.1 ms/轮与 97.6 ms/步。",
                "",
                "| 运行 | 计时依据 | 关闭轮 | 64 轮提交词元 | 窗口词元/轮 | 普通 ms/步 | 估计投机 ms/轮 | 估计盈亏线 | 判断 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for row in data["shutdowns"]:
            average = row["window_tokens"] / row["window"]
            verdict = (
                "低于盈亏线，回退合理"
                if average < row["estimated_break_even"]
                else "达到盈亏线，回退可能过早"
            )
            lines.append(
                f"| {row['case']} | {row['basis']} | {row['round']} | {row['window_tokens']} | "
                f"{average:.3f} | {row['plain_ms']:.3f} | {row['estimated_round_ms']:.3f} | "
                f"{row['estimated_break_even']:.3f} | {verdict} |"
            )
    else:
        lines.append("已完成的测量中没有触发自动关闭。")
    lines.extend(
        [
            "",
            "## 内存和冒烟测试",
            "",
            "| 尝试 | 退出码 | 最低可用 KiB | 阶段 | VmRSS KiB | MemFree KiB | Cached KiB | AnonPages KiB |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for attempt in data["attempts"]:
        sample = attempt["memory"] or {}
        fields = (
            "available_kib",
            "phase",
            "vmrss_kib",
            "free_kib",
            "cached_kib",
            "anon_pages_kib",
        )
        cells = " | ".join(str(sample.get(key, "—")) for key in fields)
        lines.append(
            f"| {attempt['directory']} | {attempt['exit_code']} | {cells} |"
        )
    lines.extend(
        [
            "",
            "| chat.sh 模式 | 输出词元 | 解码 token/s | 词元/轮 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for label, stats in data["smoke"].items():
        per_round = stats["tokens_per_round"] if stats["rounds"] else "—"
        lines.append(
            f"| {label} | {stats['output_tokens']} | {stats['decode_tok_s']} | {per_round} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("publication", type=Path)
    args = parser.parse_args()
    config = json.loads(args.queue.read_text())
    baseline = json.loads((SPEC / "07-mtp-k3/020/analysis.json").read_text())
    queue_check.unpack(args.archive, args.snapshot)
    status, results, attempts = verify(config, args.snapshot)
    data = analyze(config, status, results, attempts, baseline)
    args.publication.mkdir()
    (args.publication / "report.md").write_text(render(data))
    (args.publication / "analysis.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    ids_by_name = {row["name"]: row["ids"] for row in results.values()}
    for attempt in attempts:
        name = attempt["directory"]
        previous.save_run(
            args.publication / "runs" / name,
            args.snapshot / "runs" / name,
            ids_by_name.get(name),
        )
    print(
        f"Verified {data['completed']} complete cases across {len(attempts)} attempts"
    )


if __name__ == "__main__":
    main()
