"""Verify a K3 MTP queue snapshot and prepare the measurements for publication."""

import argparse
import csv
import importlib
import itertools
import json
import re
import shutil
import statistics
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

SPEC = Path(__file__).resolve().parents[2]
RUNTIME = SPEC / "05-runtime"
sys.path.insert(0, str(RUNTIME / "bench"))
bench = importlib.import_module("benchmark-k3")
queue_check = importlib.import_module("verify-k3-queue")


def cases(config):
    prompts = {p["id"]: p for p in config["prompts"]}
    for key in (9, *[i for i in range(12) if i != 9]):
        for group in ("P", "M0", "M1"):
            yield group, prompts[key], 448
    for key in (0, 9):
        for group in ("E-plain", "E-mtp"):
            yield group, prompts[key], 448
    for group in ("F-plain", "F-mtp"):
        yield group, config["long_prompts"][0], bench.MAX_CONTEXT


def verify(inputs, snapshot):
    config = json.loads((inputs / "queue.json").read_text())
    state = json.loads((snapshot / "queue-status.json").read_text())
    plan = list(cases(config))
    completed = state["completed"]
    if not (
        state["state"] in {"running", "done", "failed", "gave-up"}
        and len(completed) <= len(plan)
        and (state["state"] != "done" or len(completed) == len(plan))
    ):
        raise ValueError("the status and completed MTP runs disagree")
    attempts = {attempt["directory"]: attempt for attempt in state["attempts"]}
    results, references = [], {}
    last_end = None
    for entry, (group, prompt, steps) in zip(
        completed, plan[: len(completed)], strict=True
    ):
        key = prompt["id"]
        label = f"{group.lower()}-{key}"
        directory = snapshot / "runs" / entry["directory"]
        attempt = attempts[directory.name]
        started = datetime.fromisoformat(attempt["started_at"])
        ended = datetime.fromisoformat(attempt["ended_at"])
        if (
            entry["label"] != label
            or entry["source"] != "new"
            or attempt["case"] != label
            or not re.fullmatch(rf"{label}(?:-retry-\d+)?", directory.name)
            or attempt["exit_code"] != 0
            or int((directory / "exit").read_text()) != 0
            or ended < started
            or (last_end and (started - last_end).total_seconds() < 10)
        ):
            raise ValueError(f"{label}: invalid attempt, exit or run spacing")
        last_end = ended
        mtp = group in {"M0", "M1", "E-mtp", "F-mtp"}
        log = group == "M0"
        request = {
            "prompt": prompt["text"],
            "max_tokens": steps,
            "draft_ids": None,
            "sampling": bench.SAMPLING if group.startswith("E-") else [],
            "model_build": "mtp2",
            "mtp": mtp,
            "log_drafts": log,
        }
        if request != json.loads((directory / "request.json").read_text()):
            raise ValueError(f"{label}: executed request differs from the plan")
        ids, stopped, stats = bench.case_result(
            directory, None, mtp=mtp, mtp_build=True
        )
        observed = (ids, stopped)
        if group == "P":
            expected = list(
                map(int, (inputs / f"a-{key}.ids").read_text().split())
            )
            expected = expected, expected[-1] in (248044, 248046)
        elif group.endswith("-plain"):
            expected = observed
        else:
            reference_group = (
                "P" if group in {"M0", "M1"} else group[:1] + "-plain"
            )
            expected = references[reference_group, key]
        bench.require_match(
            label,
            observed,
            expected,
            None,
            prompt["tokens"],
            mtp=mtp,
            draft_log=directory / "mtp-drafts.csv",
        )
        references[group, key] = observed
        if group.startswith("F-") and (
            stopped or len(ids) - 1 + prompt["tokens"] != steps
        ):
            raise ValueError(f"{label}: long context did not fill")
        row = {
            "group": group,
            "prompt": key,
            "prompt_tokens": prompt["tokens"],
            "identical": "reference" if group.endswith("-plain") else "yes",
            **stats,
        }
        if row != entry["row"]:
            raise ValueError(
                f"{label}: K3 metrics differ from the rechecked data"
            )
        draft_log = directory / "mtp-drafts.csv"
        if log != draft_log.is_file():
            raise ValueError(f"{label}: unexpected draft log state")
        drafts = (
            bench.check_mtp_log(directory, ids, stats, prompt["tokens"])
            if log
            else []
        )
        loads = {
            phase: queue_check.read_load(directory / f"load-{phase}.txt")
            for phase in ("before", "after")
        }
        results.append(
            {
                "label": label,
                "directory": directory,
                "ids": ids,
                "stopped": stopped,
                "drafts": drafts,
                "row": row,
                "loads": loads,
            }
        )
    return state, results


def terminal_attempt(inputs, snapshot, state, results):
    """Keep evidence from a terminal run outside the verified measurements."""
    if state["state"] not in {"failed", "gave-up"} or not state["attempts"]:
        return None
    attempt = state["attempts"][-1]
    if any(row["directory"].name == attempt["directory"] for row in results):
        return None
    source = snapshot / "runs" / attempt["directory"]
    label = attempt["case"]
    if not re.fullmatch(r"(?:p|m0|m1|e-plain|e-mtp|f-plain|f-mtp)-\d+", label):
        raise ValueError("unexpected failed run label")
    if not re.fullmatch(rf"{label}(?:-retry-\d+)?", source.name):
        raise ValueError(f"{label}: failed run path does not match its label")
    if int((source / "exit").read_text()) != attempt["exit_code"]:
        raise ValueError(
            f"{label}: failed run exit record differs from the queue"
        )
    details = {"label": label, "exit_code": attempt["exit_code"]}
    memory = source / "memory.tsv"
    if memory.is_file():
        with memory.open() as stream:
            details["minimum_kib"] = min(
                (
                    int(row["available_kib"])
                    for row in csv.DictReader(stream, delimiter="\t")
                ),
                default=None,
            )
    try:
        ids, stopped = bench.read_tokens(source / "stdout.jsonl")
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError):
        return details, source, None

    details["stopped"] = stopped
    details["output_tokens"] = len(ids)
    group, key = label.rsplit("-", 1)
    expected_ids = None
    if group == "p":
        expected_ids = list(
            map(int, (inputs / f"a-{key}.ids").read_text().split())
        )
        expected_stop = expected_ids[-1] in (248044, 248046)
    elif group in {"m0", "m1", "e-mtp", "f-mtp"}:
        reference = (
            f"{group[0]}-plain-{key}" if group[0] in "ef" else f"p-{key}"
        )
        for row in results:
            if row["label"] == reference:
                expected_ids, expected_stop = row["ids"], row["stopped"]
                break
    if expected_ids is not None:
        mismatch = next(
            (
                {"index": i, "expected_id": expected, "observed_id": actual}
                for i, (expected, actual) in enumerate(
                    itertools.zip_longest(expected_ids, ids)
                )
                if expected != actual
            ),
            None,
        )
        if mismatch:
            details["first_difference"] = mismatch
        elif expected_stop != stopped:
            details["first_difference"] = {
                "expected_stop": expected_stop,
                "observed_stop": stopped,
            }
        else:
            details["matches_reference"] = True
    return details, source, ids


def mean(values):
    return statistics.mean(values) if values else None


def tokenize_rounds(rows):
    total = sum(row["rounds"] for row in rows)
    return (
        sum(row["rounds"] + row["accepted_drafts"] for row in rows) / total
        if total
        else None
    )


def timing_cost(row):
    rounds = row["rounds"]
    return (
        row["verify_ms"] + row["commit_ms"] + row["repair_ms"]
    ) / rounds + 2 * (row["layer_ms_per_draft"] + row["head_ms_per_draft"])


def cutoff_rows(bundle, threshold, window):
    recent = deque(maxlen=window)
    for i, record in enumerate(bundle["drafts"], 1):
        recent.append(int(record["rows"]))
        if len(recent) == window and sum(recent) < threshold * window:
            return i
    return len(bundle["drafts"])


def compare_drafts(results, offline):
    first = second = conditional = total = 0
    runner_up = recovered = 0
    counts = []
    different = []
    for bundle in results:
        if not bundle["drafts"]:
            continue
        key = bundle["row"]["prompt"]
        data = offline[str(key)]
        if data["prompt_tokens"] != bundle["row"]["prompt_tokens"]:
            raise ValueError(
                f"offline reference prompt length differs for {key}"
            )
        f = s = c = 0
        for record in bundle["drafts"]:
            position = int(record["position"])
            i = position - 1
            for which, label in enumerate(("first", "second"), 1):
                actual = int(record[f"draft{which}"])
                top = data[label][i]
                same = actual == top[0]
                if which == 1:
                    f += same
                    runner_up += actual == top[1]
                else:
                    s += same
                    forced = data.get("conditional_second", {}).get(
                        str(position)
                    )
                    conditional_match = actual == (
                        forced["top_two"][0] if forced else top[0]
                    )
                    c += conditional_match
                    recovered += conditional_match and not same
                if not same and len(different) < 20:
                    different.append(
                        {
                            "prompt": key,
                            "position": position,
                            "draft": which,
                            "K3": actual,
                            "reference": top[0],
                            "reference_second": top[1],
                            "gap": data[f"{label}_gap"][i],
                            "K3_confidence": float(
                                record[f"confidence{which}"]
                            ),
                        }
                    )
        rounds = len(bundle["drafts"])
        counts.append(
            {
                "prompt": key,
                "rounds": rounds,
                "first": f,
                "second": s,
                "conditional_second": c
                if "conditional_second" in data
                else None,
            }
        )
        total += rounds
        first += f
        second += s
        conditional += c
    return {
        "rounds": total,
        "first": first,
        "first_runner_up": runner_up,
        "second": second,
        "conditional_second_recovered": recovered,
        "conditional_second": conditional
        if any("conditional_second" in row for row in offline.values())
        else None,
        "per_prompt": counts,
        "first_disagreements": different,
    }


def scoped_speed(prompt_rows, classes, value):
    return {
        group: mean(
            [
                rate
                for key, row in prompt_rows.items()
                if group in ("overall", classes[key])
                and (rate := value(row)) is not None
            ]
        )
        for group in ["overall", *sorted(set(classes.values()))]
    }


def analyze(results, offline):
    prompts = list(map(json.loads, bench.PROMPTS.read_text().splitlines()))
    classes = {p["id"]: p["class"] for p in prompts}
    data = next(
        row
        for row in json.loads(
            (SPEC / "06-mtp/data/acceptance.json").read_text()
        )
        if row["streams"] == row["mtp_weights"] == "int4"
        and row["vocab_prefix"] == 131072
    )
    baseline = {row["id"]: row["round_counts"]["2"] for row in data["prompts"]}
    with (RUNTIME / "data/timings.csv").open() as stream:
        original = list(csv.DictReader(stream))[:28]
    a = {int(row["prompt"]): row for row in original if row["group"] == "A"}
    p = {}
    for bundle in results:
        row = bundle["row"]
        group, key = row["group"], row["prompt"]
        if group in {"P", "M0", "M1"}:
            p.setdefault(key, {})[group] = bundle
    table, grouped = {}, {}
    for key, runs in p.items():
        plain = runs["P"]["row"]
        m0 = runs.get("M0", {}).get("row")
        m1 = runs.get("M1", {}).get("row")
        table[key] = {
            "category": classes[key],
            "offline_tokens_per_round": baseline[key]["tokens"]
            / baseline[key]["rounds"],
            "tokens_per_round": tokenize_rounds([m0]) if m0 else None,
            "P_ms": plain["decode_ms"],
            "P_step_ms_vs_A_pct": 100
            * (
                float(a[key]["decode_tok_s"]) / float(plain["decode_tok_s"]) - 1
            ),
            "M0_ms": m0["decode_ms"] if m0 else None,
            "M1_ms": m1["decode_ms"] if m1 else None,
            "M0_speedup": plain["decode_ms"] / m0["decode_ms"] if m0 else None,
            "M1_speedup": plain["decode_ms"] / m1["decode_ms"] if m1 else None,
            "M0_prefill_delta_ms": m0["prefill_ms"] - plain["prefill_ms"]
            if m0
            else None,
            "M1_prefill_delta_ms": m1["prefill_ms"] - plain["prefill_ms"]
            if m1
            else None,
            "M1_plain_steps": m1["plain_steps"] if m1 else None,
        }
    for group in ["overall", *sorted(set(classes.values()))]:
        keys = [
            key
            for key in p
            if group in ("overall", classes[key]) and "M0" in p[key]
        ]
        grouped[group] = {
            "sample_count": len(keys),
            "M0_tokens_per_round": tokenize_rounds(
                [p[key]["M0"]["row"] for key in keys]
            ),
            "offline_tokens_per_round": (
                sum(baseline[key]["tokens"] for key in keys)
                / sum(baseline[key]["rounds"] for key in keys)
                if keys
                else None
            ),
            **{
                field: mean(
                    [
                        row[field]
                        for key, row in table.items()
                        if group in ("overall", classes[key])
                        and row[field] is not None
                    ]
                )
                for field in (
                    "M0_speedup",
                    "M1_speedup",
                    "M0_prefill_delta_ms",
                    "M1_prefill_delta_ms",
                )
            },
        }
    costs = {}
    for group in ("M0", "M1"):
        used = [run[group]["row"] for run in p.values() if group in run]
        count = sum(row["rounds"] for row in used)
        if count:
            costs[group] = {
                "rounds": count,
                "verify_ms": sum(row["verify_ms"] for row in used) / count,
                "commit_ms": sum(row["commit_ms"] for row in used) / count,
                "layer_ms_per_draft": sum(
                    row["layer_ms_per_draft"] * row["rounds"] for row in used
                )
                / count,
                "head_ms_per_draft": sum(
                    row["head_ms_per_draft"] * row["rounds"] for row in used
                )
                / count,
                "repair_ms": sum(row["repair_ms"] for row in used) / count,
            }

    complete = {key: runs for key, runs in p.items() if "M0" in runs}

    def decode_cost(runs):
        plain, mtp = runs["P"]["row"], runs["M0"]["row"]
        plain_cost = plain["decode_ms"] / (plain["output_tokens"] - 1)
        return plain["decode_ms"], plain_cost, timing_cost(mtp)

    def switch_rate(runs, threshold, window):
        seconds, plain_ms, round_ms = decode_cost(runs)
        rounds = cutoff_rows(runs["M0"], threshold, window)
        consumed = sum(
            int(row["rows"]) for row in runs["M0"]["drafts"][:rounds]
        )
        steps = runs["P"]["row"]["output_tokens"] - 1
        return seconds / (rounds * round_ms + (steps - consumed) * plain_ms)

    def confidence_rate(runs, threshold):
        elapsed, plain_ms, round_ms = decode_cost(runs)
        mtp = runs["M0"]
        draft_ms = (
            mtp["row"]["layer_ms_per_draft"] + mtp["row"]["head_ms_per_draft"]
        )
        cost = mtp["row"]["plain_steps"] * plain_ms
        for record in mtp["drafts"]:
            if float(record["confidence1"]) < threshold:
                # The log has no draft for positions inside a declined round.
                # Replay those intervening tokens as ordinary decode.
                cost += draft_ms + int(record["rows"]) * plain_ms
            else:
                cost += round_ms
        return elapsed / cost

    switching = [
        {
            "threshold": threshold,
            "window": window,
            "mean_speedup": mean(
                [
                    switch_rate(runs, threshold, window)
                    for runs in complete.values()
                ]
            ),
        }
        for threshold in (1.6, 1.7, 1.8, 1.9)
        for window in (16, 32, 64)
    ]
    confidence = [
        {
            "threshold": threshold,
            **scoped_speed(
                complete,
                classes,
                lambda row, limit=threshold: confidence_rate(row, limit),
            ),
        }
        for threshold in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    ]
    return {
        "prompts": table,
        "groups": grouped,
        "offline_comparison": compare_drafts(results, offline),
        "round_timing": costs,
        "switching": switching,
        "confidence": confidence,
        "minimum_kib": min(
            (row["row"]["min_available_kib"] for row in results), default=None
        ),
        "013_minimum_kib": min(
            int(row["min_available_kib"]) for row in original
        ),
    }


def number(value, places=3):
    return f"{value:.{places}f}" if value is not None else "缺"


def table(headings, rows):
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [headings, ["---"] * len(headings), *rows]
    )


def render(state, results, data):
    compare = data["offline_comparison"]
    overall = data["groups"]["overall"]
    full = len(results) == 42 and state["state"] == "done"
    hits_ok = (
        overall["sample_count"] == 12 and overall["M0_tokens_per_round"] >= 2.2
    )
    first = (
        "# K3 MTP 投机解码：过线"
        if full and hits_ok
        else "# K3 MTP 投机解码：未过线"
        if full
        else "# K3 MTP 投机解码：测量未完整"
    )
    lines = [
        first,
        "",
        f"队列状态 `{state['state']}`，已独立复核 {len(results)}/42 项完整运行。",
        f"十二条 P/M0/M1 及采样、长上下文对照{'逐词相同' if full else '尚无完整结果'}。"
        f"已测 M0 {overall['sample_count']}/12 条，平均每轮 "
        f"{number(overall['M0_tokens_per_round'])} 词元（过线要求 2.2）。"
        f"已测 M1 平均提速 {number(overall['M1_speedup'])}×（目标 1.15×）。",
        "",
        "## 接受率、预填充与实际解码",
        "",
        table(
            [
                "提示",
                "类别",
                "015 词/轮",
                "M0 词/轮",
                "P ms",
                "M0 ms",
                "M1 ms",
                "M0 提速",
                "M1 提速",
                "M1 额外预填充 ms",
                "M1 普通步",
                "P 单步对 A 变化 %",
            ],
            [
                [
                    str(key),
                    row["category"],
                    number(row["offline_tokens_per_round"]),
                    number(row["tokens_per_round"]),
                    number(row["P_ms"], 1),
                    number(row["M0_ms"], 1),
                    number(row["M1_ms"], 1),
                    number(row["M0_speedup"]),
                    number(row["M1_speedup"]),
                    number(row["M1_prefill_delta_ms"], 1),
                    number(row["M1_plain_steps"], 0),
                    number(row["P_step_ms_vs_A_pct"], 2),
                ]
                for key, row in sorted(data["prompts"].items())
            ],
        ),
        "",
        table(
            [
                "类别",
                "M0 提示数",
                "015 词/轮",
                "M0 词/轮",
                "M0 平均提速",
                "M1 平均提速",
                "M0 额外预填充 ms",
                "M1 额外预填充 ms",
            ],
            [
                [
                    key,
                    str(row["sample_count"]),
                    number(row["offline_tokens_per_round"]),
                    number(row["M0_tokens_per_round"]),
                    number(row["M0_speedup"]),
                    number(row["M1_speedup"]),
                    number(row["M0_prefill_delta_ms"], 1),
                    number(row["M1_prefill_delta_ms"], 1),
                ]
                for key, row in data["groups"].items()
            ],
        ),
        "",
        "词元/轮按轮数加权。提速先逐条取解码用时之比，再对提示词取算术平均。预填充耗时为会话的实测墙钟时间。",
        "",
        "## 采样和长上下文",
        "",
        table(
            ["用例", "输出词元", "解码 ms", "轮数", "普通步", "最低可用 KiB"],
            [
                [
                    bundle["label"],
                    str(row["output_tokens"]),
                    number(row["decode_ms"], 1),
                    str(row["rounds"]),
                    str(row["plain_steps"]),
                    str(row["min_available_kib"]),
                ]
                for bundle in results
                if (row := bundle["row"])["group"].startswith(("E-", "F-"))
            ],
        ),
        "",
        "## 离线草稿对照",
        "",
    ]
    if failed := data.get("terminal_attempt"):
        status_line = f"最后一次未通过的运行是 `{failed['label']}`，进程退出码为 {failed['exit_code']}。"
        if failed.get("minimum_kib") is not None:
            status_line += (
                f"该次运行的最低可用内存为 {failed['minimum_kib']:,} KiB。"
            )
        if difference := failed.get("first_difference"):
            if "index" in difference:
                status_line += (
                    f"首个不同的输出位置为 {difference['index']}，"
                    f"参照 ID 为 {difference['expected_id']}，实测为 {difference['observed_id']}。"
                )
            else:
                status_line += "输出 ID 相同，停止标志不同。"
        lines[4:4] = ["", status_line]
    rounds = compare["rounds"]
    if rounds:
        score = (compare["first"] + compare["second"]) / (2 * rounds)
        lines.append(
            f"首草稿 {compare['first']}/{rounds}，次草稿 {compare['second']}/{rounds}，合计 {score:.2%}。"
        )
        if rounds != compare["first"]:
            lines.append(
                f"首草稿 {rounds - compare['first']} 处不同，其中 "
                f"{compare['first_runner_up']} 处采用了离线第二名。"
            )
        if compare["conditional_second"] is not None:
            lines.append(
                f"强制次草稿沿用 K3 的首草稿时，次草稿一致 "
                f"{compare['conditional_second']}/{rounds}，"
                f"解释了 {compare['conditional_second_recovered']} 处次草稿差异。"
            )
        if score < 0.95:
            lines.extend(
                [
                    "",
                    table(
                        [
                            "提示",
                            "序列位置",
                            "草稿",
                            "K3 ID",
                            "离线 ID",
                            "离线第二 ID",
                            "前两名 logit 差",
                            "K3 置信度",
                        ],
                        [
                            [
                                str(row[field])
                                for field in (
                                    "prompt",
                                    "position",
                                    "draft",
                                    "K3",
                                    "reference",
                                    "reference_second",
                                )
                            ]
                            + [
                                number(row["gap"], 6),
                                number(row["K3_confidence"], 6),
                            ]
                            for row in compare["first_disagreements"]
                        ],
                    ),
                    "",
                    "离线参考采用 015 的反量化权重和主模型隐藏状态。K3 使用运行时激活量化。"
                    "条件次草稿对照用于区分首草稿分歧传播和次草稿本身的差异。",
                ]
            )
    else:
        lines.append("尚无完成的 M0 草稿日志。")
    lines.extend(
        [
            "",
            "## 每轮耗时",
            "",
            table(
                [
                    "组",
                    "轮数",
                    "验证 ms",
                    "提交 ms",
                    "验证加提交 ms",
                    "MTP 每草稿 ms",
                    "LM head 每草稿 ms",
                    "补算 ms",
                ],
                [
                    [
                        group,
                        str(row["rounds"]),
                        number(row["verify_ms"]),
                        number(row["commit_ms"]),
                        number(row["verify_ms"] + row["commit_ms"]),
                        number(row["layer_ms_per_draft"]),
                        number(row["head_ms_per_draft"]),
                        number(row["repair_ms"]),
                    ]
                    for group, row in data["round_timing"].items()
                ],
            ),
            "",
            "015 估计每轮验证加提交 158.0 ms，每草稿 MTP 层 2.0 ms、LM head 5.6 ms。",
            "",
            "## 自动关闭和置信度回放",
            "",
            table(
                ["门槛", "窗口", "平均估算提速"],
                [
                    [
                        number(row["threshold"], 1),
                        str(row["window"]),
                        number(row["mean_speedup"]),
                    ]
                    for row in data["switching"]
                ],
            ),
        ]
    )
    ranked = [
        row for row in data["switching"] if row["mean_speedup"] is not None
    ]
    if ranked:
        best = max(
            ranked,
            key=lambda row: (
                row["mean_speedup"],
                -abs(row["threshold"] - 1.8),
                -abs(row["window"] - 32),
            ),
        )
        scope = "离线推荐" if full else "在已测提示中，离线回放的最高组合是"
        lines.extend(
            [
                "",
                f"{scope}门槛 {best['threshold']}、窗口 {best['window']}，"
                f"估算平均提速 {best['mean_speedup']:.3f}×。",
            ]
        )
    categories = [key for key in data["groups"] if key != "overall"]
    lines.extend(
        [
            "",
            table(
                ["首草稿置信度门槛", "总体估算提速", *categories],
                [
                    [number(row["threshold"], 1), number(row["overall"])]
                    + [number(row[key]) for key in categories]
                    for row in data["confidence"]
                ],
            ),
            "",
            "自动关闭回放用 M0 实际提交行数和分项时延，在窗口触发后以 P 的每步耗时计剩余词元。"
            "置信度回放对低置信度首词计一次草稿和一步普通解码。"
            "被跳过验证轮的内部位置缺少草稿日志，继续以普通解码计入这些位置。",
            "",
            "## 可用内存",
            "",
            f"已完成运行最低 {number(data['minimum_kib'], 0)} KiB，"
            f"013 最低 {data['013_minimum_kib']} KiB。任务的测量目标为 500 MB，"
            "队列在可用内存低于 1 GiB 时终止当前运行。",
            "",
        ]
    )
    return "\n".join(lines)


def save_run(target, source, ids):
    target.mkdir(parents=True)
    if ids is not None:
        (target / "output.ids").write_text(" ".join(map(str, ids)) + "\n")
    stderr = source / "stderr.txt"
    if stderr.is_file():
        patterns = (
            bench.STATS,
            bench.TIMING,
            bench.GENERATION,
            bench.MTP_TIMING,
            bench.MTP_DISABLED,
            bench.VERIFY_TIMING,
            re.compile(r"^MemAvailable below 1 GiB: \d+ KiB$"),
            re.compile(
                r"^MemAvailable stop: \d+ KiB \(previous: (?:\d+|None) KiB\)$"
            ),
        )
        stats = [
            ("[Qwen4] " if line.startswith("[Qwen4] ") else "") + match.group(0)
            for line in stderr.read_text().splitlines()
            for pattern in patterns
            if (match := pattern.search(line))
        ]
        (target / "stats.txt").write_text("\n".join(stats) + "\n")
    for name in ("memory.tsv", "mtp-drafts.csv"):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)


def publish(destination, state, results, data, failed):
    destination.mkdir()
    (destination / "analysis.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
    (destination / "README.md").write_text(render(state, results, data))
    measurements = []
    for bundle in results:
        label = bundle["label"]
        source = bundle["directory"]
        target = destination / "runs" / label
        save_run(target, source, bundle["ids"])
        measurements.append(
            {
                "label": label,
                "stopped": bundle["stopped"],
                "loads": bundle["loads"],
                **bundle["row"],
            }
        )
    (destination / "measurements.json").write_text(
        json.dumps(measurements, indent=2) + "\n"
    )
    if failed:
        details, source, ids = failed
        save_run(destination / "failed-attempt" / details["label"], source, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    queue_check.unpack(args.archive, args.snapshot)
    state, results = verify(args.inputs, args.snapshot)
    data = analyze(results, json.loads(args.offline.read_text()))
    failed = terminal_attempt(args.inputs, args.snapshot, state, results)
    if failed:
        data["terminal_attempt"] = failed[0]
    publish(args.destination, state, results, data, failed)
    print(f"{state['state']}: verified {len(results)} MTP queue runs")


if __name__ == "__main__":
    main()
