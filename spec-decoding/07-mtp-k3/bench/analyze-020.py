"""Verify and summarize the full K3 MTP measurement queue."""

import argparse
import csv
import importlib
import itertools
import json
import re
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

SPEC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SPEC / "05-runtime/bench"))
bench = importlib.import_module("benchmark-k3")
queue_check = importlib.import_module("verify-k3-queue")
runner = importlib.import_module("run-on-k3")
base = importlib.import_module("analyze-queue")


def verify(inputs, snapshot):
    config = json.loads((inputs / "queue.json").read_text())
    state = json.loads((snapshot / "queue-status.json").read_text())
    if config.get("task") != "020" or state["state"] not in {
        "running",
        "done",
        "failed",
        "gave-up",
    }:
        raise ValueError("unexpected queue configuration or state")
    plan = {}
    for group, prompt, steps in bench.mtp_020_cases(config):
        plan[f"{group.lower()}-{prompt['id']}"] = group, prompt, steps

    completed = {item["label"]: item for item in state["completed"]}
    skipped = {item["label"]: item for item in state["skipped"]}
    finished = set(completed) | set(skipped)
    order = list(dict.fromkeys(item["case"] for item in state["attempts"]))
    if (
        len(completed) != len(state["completed"])
        or len(skipped) != len(state["skipped"])
        or set(completed) & set(skipped)
        or finished != set(list(plan)[: len(finished)])
        or order != list(plan)[: len(order)]
        or state["state"] == "done"
        and finished != set(plan)
    ):
        raise ValueError("finished cases do not match the planned queue prefix")

    results, attempts, memory_stops, references = {}, [], {}, {}
    previous = None
    finished_attempts = {
        item["directory"] for item in state["completed"] + state["skipped"]
    }
    for attempt in state["attempts"]:
        label, name = attempt["case"], attempt["directory"]
        if label not in plan or not re.fullmatch(
            rf"{label}(?:-retry-\d+)?", name
        ):
            raise ValueError(f"unexpected attempt in snapshot: {name}")
        source = snapshot / "runs" / name
        group, prompt, steps = plan[label]
        mtp = group in {"M", "L", "E-mtp", "F-mtp"}
        request = {
            "prompt": prompt["text"],
            "max_tokens": steps,
            "draft_ids": None,
            "sampling": bench.SAMPLING if group.startswith("E-") else [],
            "model_build": "mtp2",
            "mtp": mtp,
            "log_drafts": group == "L",
            "task": "020",
        }
        if request != json.loads((source / "request.json").read_text()):
            raise ValueError(f"{name}: request differs from queue inputs")
        code = attempt["exit_code"]
        if code != int((source / "exit").read_text()):
            raise ValueError(f"{name}: exit status differs from queue")
        if previous:
            delay = (
                datetime.fromisoformat(attempt["started_at"])
                - datetime.fromisoformat(previous["ended_at"])
            ).total_seconds()
            same = label == previous["case"]
            minimum = (
                60
                if same and previous["exit_code"] == runner.MEMORY_STOP
                else (
                    300
                    if same
                    and previous["exit_code"] == runner.PREFLIGHT_DEFERRED
                    else 10
                )
            )
            if delay < minimum:
                raise ValueError(
                    f"{name}: attempt interval {delay}s below {minimum}s"
                )
        previous = attempt
        if code == runner.MEMORY_STOP:
            memory_stops.setdefault(label, []).append(name)
        stderr_path = source / "stderr.txt"
        generation = (
            bench.GENERATION.search(stderr_path.read_text())
            if stderr_path.is_file()
            else None
        )
        attempt = dict(
            attempt,
            loads={
                phase: queue_check.read_load(source / f"load-{phase}.txt")
                for phase in ("before", "after")
            },
        )
        memory_path = source / "memory.tsv"
        if memory_path.is_file():
            with memory_path.open() as stream:
                samples = list(csv.DictReader(stream, delimiter="\t"))
            if samples:
                lowest = min(samples, key=lambda row: int(row["available_kib"]))
                attempt.update(
                    minimum_kib=int(lowest["available_kib"]),
                    min_memory_phase=bench.memory_phase(
                        samples,
                        lowest,
                        float(generation[1]) if generation else None,
                    ),
                    vmrss_kib=int(lowest["vmrss_kib"])
                    if lowest["vmrss_kib"]
                    else None,
                    free_kib=int(lowest["free_kib"]),
                    cached_kib=int(lowest["cached_kib"]),
                    anon_pages_kib=int(lowest["anon_pages_kib"]),
                )
                if code == runner.MEMORY_STOP:
                    last = int(samples[-1]["available_kib"])
                    prior = (
                        int(samples[-2]["available_kib"])
                        if len(samples) > 1
                        else None
                    )
                    if not runner.memory_stop(last, prior, True):
                        raise ValueError(
                            f"{name}: exit 70 lacks memory guard evidence"
                        )
        if code == runner.MEMORY_STOP and "minimum_kib" not in attempt:
            raise ValueError(f"{name}: exit 70 lacks memory samples")
        attempts.append(attempt)
        if name not in finished_attempts or label not in completed:
            continue
        entry = completed[label]
        if entry["directory"] != name or code:
            raise ValueError(f"{name}: completed case lacks a valid run")
        ids, stopped, measured = bench.case_result(
            source, None, mtp=mtp, mtp_build=True, task_020=True
        )
        key = prompt["id"]
        if group in {"P", "M", "L"}:
            baseline = references.get(("P", key))
            if not baseline:
                reference_ids = queue_check.load_ids(inputs / f"a-{key}.ids")
                baseline = reference_ids, reference_ids[-1] in (248044, 248046)
            identical = "yes"
        else:
            prefix = group.split("-", 1)[0]
            baseline = references.get((prefix, key))
            identical = (
                ("yes" if baseline else "unpaired") if mtp else "reference"
            )
        if baseline:
            bench.require_match(
                label,
                (ids, stopped),
                baseline,
                None,
                prompt["tokens"],
                mtp=mtp,
                draft_log=source / "mtp-drafts.csv",
            )
        if group.startswith("F-") and (
            stopped or len(ids) - 1 != steps - prompt["tokens"]
        ):
            raise ValueError(f"{name}: decode did not fill the context")
        if group in {"M", "L"} and measured["plain_steps"]:
            raise ValueError(f"{name}: unexpected switch to plain decode")
        if not mtp:
            references[(group.split("-", 1)[0], key)] = ids, stopped
        row = dict(
            group=group,
            prompt=key,
            prompt_tokens=prompt["tokens"],
            identical=identical,
            **measured,
        )
        if row != entry["row"]:
            raise ValueError(
                f"{name}: retrieved result disagrees with queue summary"
            )
        if (source / "mtp-drafts.csv").is_file() != (group == "L"):
            raise ValueError(f"{name}: unexpected draft log configuration")
        draft_log = (
            bench.check_mtp_log(source, ids, measured, prompt["tokens"])
            if group == "L"
            else []
        )
        results[label] = {
            "label": label,
            "directory": source,
            "ids": ids,
            "stopped": stopped,
            "drafts": draft_log,
            "row": row,
            "loads": attempt["loads"],
        }

    if set(results) != set(completed) or any(
        len(memory_stops.get(label, [])) != 2
        or item["reason"] != "memory"
        or memory_stops[label][-1] != item["directory"]
        for label, item in skipped.items()
    ):
        raise ValueError(
            "completed or twice-stopped cases lack verified attempts"
        )
    if (
        state["state"] == "failed"
        and attempts
        and attempts[-1]["exit_code"] == 0
        and attempts[-1]["case"] not in completed
    ):
        label, name = attempts[-1]["case"], attempts[-1]["directory"]
        group, prompt, _ = plan[label]
        key = prompt["id"]
        if group in {"P", "M", "L"}:
            reference_ids = queue_check.load_ids(inputs / f"a-{key}.ids")
            expected = reference_ids, reference_ids[-1] in (248044, 248046)
        else:
            expected = references.get((group.split("-", 1)[0], key))
        try:
            actual = bench.read_tokens(
                snapshot / "runs" / name / "stdout.jsonl"
            )
        except (RuntimeError, json.JSONDecodeError, FileNotFoundError):
            actual = None
        if expected is not None and actual is not None and actual != expected:
            mismatch = next(
                (
                    {"position": i, "expected": a, "actual": b}
                    for i, (a, b) in enumerate(
                        itertools.zip_longest(expected[0], actual[0])
                    )
                    if a != b
                ),
                {"expected_stop": expected[1], "actual_stop": actual[1]},
            )
            state["checked_output_difference"] = {"label": label, **mismatch}
    return state, list(results.values()), attempts


def per_round(row):
    rounds = row["rounds"]
    parts = {
        "verify_ms": row["verify_ms"] / rounds,
        "commit_ms": row["commit_ms"] / rounds,
        "layer_ms": 2 * row["layer_ms_per_draft"],
        "head_ms": 2 * row["head_ms_per_draft"],
        "repair_ms": row["repair_ms"] / rounds,
    }
    total = row["decode_ms"] / rounds
    return {**parts, "other_ms": total - sum(parts.values()), "total_ms": total}


def replay(
    rows,
    steps,
    plain_ms,
    round_ms,
    draft_ms,
    repair_ms,
    *,
    threshold=None,
    window=None,
    confidence=None,
):
    spent = consumed = pending_repairs = 0
    recent = deque(maxlen=window)
    for log in rows:
        if pending_repairs:
            spent += ((pending_repairs + 1) // 2) * repair_ms
            pending_repairs = 0
        count = int(log["rows"])
        consumed += count
        if confidence is not None and float(log["confidence1"]) < confidence:
            spent += draft_ms + count * plain_ms
            pending_repairs = count
            continue
        spent += round_ms
        if window is not None:
            recent.append(count)
            if len(recent) == window and sum(recent) < threshold * window:
                break
    return spent + (steps - consumed) * plain_ms


def policies(by_prompt, classes):
    series = []
    for key, trio in by_prompt.items():
        if not {"P", "M", "L"} <= trio.keys():
            continue
        p, m, log = (trio[k] for k in ("P", "M", "L"))
        ordinary, measured, logged = p["row"], m["row"], log["drafts"]
        steps = ordinary["output_tokens"] - 1
        if steps <= 0:
            continue
        repairs = sum(int(item["rows"]) > 1 for item in logged[:-1])
        timing = per_round(measured)
        series.append(
            {
                "key": key,
                "drafts": logged,
                "steps": steps,
                "ordinary_ms": ordinary["decode_ms"],
                "plain_ms": ordinary["decode_ms"] / steps,
                "round_ms": timing["total_ms"],
                "draft_ms": (timing["layer_ms"] + timing["head_ms"]) / 2,
                "repair_total": measured["repair_ms"],
                "repairs": repairs,
            }
        )
    if not series:
        return [], None
    total_repairs = sum(case["repairs"] for case in series)
    fallback = (
        sum(case["repair_total"] for case in series) / total_repairs
        if total_repairs
        else None
    )
    for case in series:
        case["repair_ms"] = (
            case["repair_total"] / case["repairs"]
            if case["repairs"]
            else fallback
        )

    def evaluate(threshold=None, window=None, confidence=None):
        grouped = {key: [] for key in ("总体", *sorted(set(classes.values())))}
        for case in series:
            repair = case["repair_ms"]
            if confidence is not None and repair is None:
                continue
            elapsed = replay(
                case["drafts"],
                case["steps"],
                case["plain_ms"],
                case["round_ms"],
                case["draft_ms"],
                repair or 0.0,
                threshold=threshold,
                window=window,
                confidence=confidence,
            )
            speedup = case["ordinary_ms"] / elapsed
            grouped["总体"].append(speedup)
            grouped[classes[case["key"]]].append(speedup)
        return {
            "threshold": threshold,
            "window": window,
            "confidence": confidence,
            "samples": len(grouped["总体"]),
            "speedups": {key: base.mean(rows) for key, rows in grouped.items()},
        }

    average = list(itertools.product((1.4, 1.5, 1.6, 1.7, 1.8), (32, 64, 128)))
    confidences = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    rows = [
        evaluate(),
        *(evaluate(t, w) for t, w in average),
        *(evaluate(confidence=c) for c in confidences),
    ]
    hybrid = max(
        (
            evaluate(t, w, c)
            for (t, w), c in itertools.product(average, confidences)
        ),
        key=lambda row: row["speedups"]["总体"] or 0,
    )
    return rows, hybrid if hybrid["samples"] else None


def analyze(state, results, attempts, offline):
    classes = {
        row["id"]: row["class"]
        for row in map(json.loads, bench.PROMPTS.read_text().splitlines())
    }
    offline_rate = next(
        group
        for group in json.loads(
            (SPEC / "06-mtp/data/acceptance.json").read_text()
        )
        if group["streams"] == "int4"
        and group["mtp_weights"] == "int4"
        and group["vocab_prefix"] == 131072
    )
    reference = {
        row["id"]: row["round_counts"]["2"] for row in offline_rate["prompts"]
    }
    by_prompt = {}
    for bundle in results:
        group, key = bundle["row"]["group"], bundle["row"]["prompt"]
        if group in {"P", "M", "L"}:
            by_prompt.setdefault(key, {})[group] = bundle

    speeds, hits, timing = [], [], []
    for key, trio in sorted(by_prompt.items()):
        if "L" in trio:
            logged = trio["L"]["row"]
            hits.append(
                {
                    "prompt": key,
                    "class": classes[key],
                    "steps": logged["rounds"] + logged["accepted_drafts"],
                    "rounds": logged["rounds"],
                    "reference": reference[key],
                }
            )
        if "M" not in trio:
            continue
        measured = trio["M"]["row"]
        times = per_round(measured)
        timing.append({"prompt": key, "rounds": measured["rounds"], **times})
        if "P" not in trio:
            continue
        p = trio["P"]["row"]
        committed = measured["rounds"] + measured["accepted_drafts"]
        per_round_tokens = committed / measured["rounds"]
        per_step = p["decode_ms"] / (p["output_tokens"] - 1)
        actual = p["decode_ms"] / measured["decode_ms"]
        formula = per_round_tokens * per_step / times["total_ms"]
        component_ms = times["total_ms"] - times["other_ms"]
        speeds.append(
            {
                "prompt": key,
                "class": classes[key],
                "p_decode_ms": p["decode_ms"],
                "m_decode_ms": measured["decode_ms"],
                "p_total_ms": p["decode_ms"] + p["prefill_ms"],
                "m_total_ms": measured["decode_ms"] + measured["prefill_ms"],
                "measured": actual,
                "with_prefill": (p["decode_ms"] + p["prefill_ms"])
                / (measured["decode_ms"] + measured["prefill_ms"]),
                "formula": formula,
                "formula_error": abs(formula - actual),
                "component_formula": per_round_tokens * per_step / component_ms,
            }
        )

    groups = []
    for group in ("总体", *sorted(set(classes.values()))):
        rates = [row for row in speeds if group in ("总体", row["class"])]
        hit_rows = [row for row in hits if group in ("总体", row["class"])]
        rounds = sum(row["rounds"] for row in hit_rows)
        ref_rounds = sum(row["reference"]["rounds"] for row in hit_rows)
        groups.append(
            {
                "class": group,
                "speed_samples": len(rates),
                "hit_samples": len(hit_rows),
                "mean_speed": base.mean([row["measured"] for row in rates]),
                "sum_speed": sum(r["p_decode_ms"] for r in rates)
                / sum(r["m_decode_ms"] for r in rates)
                if rates
                else None,
                "mean_with_prefill": base.mean(
                    [row["with_prefill"] for row in rates]
                ),
                "sum_with_prefill": sum(r["p_total_ms"] for r in rates)
                / sum(r["m_total_ms"] for r in rates)
                if rates
                else None,
                "words_per_round": sum(row["steps"] for row in hit_rows)
                / rounds
                if rounds
                else None,
                "offline_per_round": sum(
                    row["reference"]["tokens"] for row in hit_rows
                )
                / ref_rounds
                if ref_rounds
                else None,
            }
        )
    formulas = [row["formula_error"] for row in speeds]
    component_errors = [
        abs(row["component_formula"] - row["measured"]) for row in speeds
    ]
    comparison = base.compare_drafts(results, offline)
    replay_rows, hybrid = policies(by_prompt, classes)
    return {
        "state": state["state"],
        "completed": len(results),
        "skipped": state["skipped"],
        "gate_output": len(results) == 42 and state["state"] == "done",
        "output_difference": state.get("checked_output_difference"),
        "gate_hits": len(hits) == 12 and groups[0]["words_per_round"] >= 2.2,
        "speeds": speeds,
        "groups": groups,
        "hits": hits,
        "timing": timing,
        "max_formula_error": max(formulas, default=None),
        "max_component_error": max(component_errors, default=None),
        "draft_agreement": {
            key: comparison[key]
            for key in ("rounds", "first", "second", "per_prompt")
        },
        "policies": replay_rows,
        "best_combined": hybrid,
        "minimum_kib": min(
            (a["minimum_kib"] for a in attempts if "minimum_kib" in a),
            default=None,
        ),
        "attempts": attempts,
    }


def render(data):
    n, table = base.number, base.table
    overall = data["groups"][0]
    speed_n, hit_n = overall["speed_samples"], overall["hit_samples"]
    summary = (
        f"12 条提示的平均解码提速为 {n(overall['mean_speed'])}×"
        if speed_n == 12
        else f"已完成的 {speed_n}/12 组对照平均解码提速为 {n(overall['mean_speed'])}×"
        if speed_n
        else "尚无可计算的 P/M 提速对照"
    )
    yield_text = (
        f"{hit_n}/12 条 L 组每轮提交 {n(overall['words_per_round'])} 个词元"
        if hit_n
        else "尚无可计算的 L 组每轮词元数"
    )
    output_gate = (
        "过线"
        if data["gate_output"]
        else "未过线"
        if data["output_difference"]
        else "未完成全量验证"
    )
    lines = [
        f"{summary}，{yield_text}。",
        "",
        f"复核了 {data['completed']}/42 项完整运行，"
        f"{len(data['skipped'])} 项因两次内存停止而跳过。"
        f"输出一致性{output_gate}，"
        f"每轮 2.2 词元{'过线' if data['gate_hits'] else '未过线' if hit_n == 12 else '未完成全量验证'}。",
        "",
        "## 解码和整次回答提速",
        "",
        table(
            [
                "提示",
                "类别",
                "P decode ms",
                "M decode ms",
                "解码提速",
                "含 prefill",
                "公式估算",
                "公式误差",
                "仅分项估算",
            ],
            [
                [
                    str(r["prompt"]),
                    r["class"],
                    n(r["p_decode_ms"], 1),
                    n(r["m_decode_ms"], 1),
                    n(r["measured"]),
                    n(r["with_prefill"]),
                    n(r["formula"]),
                    n(r["formula_error"], 6),
                    n(r["component_formula"]),
                ]
                for r in data["speeds"]
            ],
        ),
        "",
        table(
            [
                "类别",
                "提示数",
                "解码算术平均",
                "解码总时间比",
                "含 prefill 平均",
                "含 prefill 总时间比",
            ],
            [
                [
                    r["class"],
                    str(r["speed_samples"]),
                    n(r["mean_speed"]),
                    n(r["sum_speed"]),
                    n(r["mean_with_prefill"]),
                    n(r["sum_with_prefill"]),
                ]
                for r in data["groups"]
            ],
        ),
        "",
        f"平均解码提速目标为 1.15×。实测词元数乘 P 单步再除以实测每轮耗时，最大误差 "
        f"{n(data['max_formula_error'], 6)}×。两组输出等长且 M 全部用投机轮，公式与直接时间比等价。"
        f"只加可归因分项时，最大误差 {n(data['max_component_error'], 6)}×。",
        "",
        "## 每轮词元和耗时",
        "",
        table(
            [
                "提示",
                "类别",
                "L 轮数",
                "L 提交词元数",
                "L 每轮词元",
                "015 每轮词元",
            ],
            [
                [
                    str(r["prompt"]),
                    r["class"],
                    str(r["rounds"]),
                    str(r["steps"]),
                    n(r["steps"] / r["rounds"]),
                    n(r["reference"]["tokens"] / r["reference"]["rounds"]),
                ]
                for r in data["hits"]
            ],
        ),
        "",
        table(
            ["类别", "L 样本", "L 每轮词元", "015 每轮词元"],
            [
                [
                    r["class"],
                    str(r["hit_samples"]),
                    n(r["words_per_round"]),
                    n(r["offline_per_round"]),
                ]
                for r in data["groups"]
            ],
        ),
        "",
        table(
            [
                "提示",
                "轮数",
                "验证 ms",
                "提交 ms",
                "MTP 层 ms",
                "LM head ms",
                "补算 ms",
                "其余 ms",
                "合计 ms",
            ],
            [
                [str(r["prompt"]), str(r["rounds"])]
                + [
                    n(r[key])
                    for key in (
                        "verify_ms",
                        "commit_ms",
                        "layer_ms",
                        "head_ms",
                        "repair_ms",
                        "other_ms",
                        "total_ms",
                    )
                ]
                for r in data["timing"]
            ],
        ),
        "",
        "每轮耗时取不写日志的 M 组。MTP 层和 LM head 均含两次起草。其余为解码总时长扣除列出的各分项。",
        "",
        "## 策略回放",
        "",
    ]
    if difference := data["output_difference"]:
        label = difference["label"]
        if "position" in difference:
            message = (
                f"{label} 的首个不同词元在位置 {difference['position']}，"
                f"预期为 {difference['expected']}，实测为 {difference['actual']}。"
            )
        else:
            message = f"{label} 的词元相同，停止标记不同。"
        lines[4:4] = ["", message]
    classes = [r["class"] for r in data["groups"]]
    policies = list(data["policies"])
    if data["best_combined"]:
        policies.append(data["best_combined"])
    lines.extend(
        [
            table(
                ["策略", "平均门槛", "窗口", "置信度门槛", "提示数", *classes],
                [
                    [
                        "两者一起"
                        if r["threshold"] and r["confidence"]
                        else "只看平均"
                        if r["threshold"]
                        else "只看置信度"
                        if r["confidence"]
                        else "从不关闭",
                        n(r["threshold"], 1),
                        n(r["window"], 0),
                        n(r["confidence"], 1),
                        str(r["samples"]),
                        *[n(r["speedups"][category]) for category in classes],
                    ]
                    for r in policies
                ],
            ),
            "",
            "回放采用 L 的轮边界、提交行数和首草稿置信度，全部计时来自 M 或 P。"
            "当首草稿置信度过低，计一次起草费用后走普通解码。原日志只有已验证轮的起点，"
            "跳过时轮内其他位置也计普通解码，回到下一条日志前每两行计一次补算。"
            "补算一次的代价用 M 的补算总时长除以 L 中除最后一轮外需要补算的轮数估计，"
            "本条缺少补算样本时用合并均值。关闭后剩余词元按 P 的单步代价计。",
            "",
            "## 草稿一致率",
            "",
        ]
    )
    draft = data["draft_agreement"]
    lines.extend(
        [
            table(
                ["提示", "轮数", "首草稿一致", "次草稿一致", "总体一致率"],
                [
                    [
                        str(r["prompt"]),
                        str(r["rounds"]),
                        str(r["first"]),
                        str(r["second"]),
                        n(
                            100
                            * (r["first"] + r["second"])
                            / (2 * r["rounds"]),
                            2,
                        )
                        + "%",
                    ]
                    for r in [{"prompt": "总体", **draft}, *draft["per_prompt"]]
                    if r["rounds"]
                ],
            ),
            "",
            "## 内存",
            "",
            f"观测最低可用内存为 {n(data['minimum_kib'], 0)} KiB。",
            "",
            table(
                [
                    "尝试",
                    "退出码",
                    "最低可用 KiB",
                    "阶段",
                    "当时自身 RSS KiB",
                    "MemFree KiB",
                    "Cached KiB",
                    "AnonPages KiB",
                    "低于 500 MiB",
                ],
                [
                    [
                        r["directory"],
                        str(r["exit_code"]),
                        n(r.get("minimum_kib"), 0),
                        r.get("min_memory_phase", "缺"),
                        n(r.get("vmrss_kib"), 0),
                        n(r.get("free_kib"), 0),
                        n(r.get("cached_kib"), 0),
                        n(r.get("anon_pages_kib"), 0),
                        "是"
                        if r.get("minimum_kib", 512000) < 512000
                        else "否"
                        if "minimum_kib" in r
                        else "缺",
                    ]
                    for r in data["attempts"]
                ],
            ),
            "",
            "首个 stdout JSONL 标记为 prefill 完成。加载与 prefill 的分界通过首输出所在采样区间"
            "减去实测 prefill 时长估计。无法区分边界时标为 load/prefill。"
            "程序和权重沿用 018 的已部署版本。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("publication", type=Path)
    args = parser.parse_args()
    queue_check.unpack(args.archive, args.snapshot)
    state, results, attempts = verify(args.inputs, args.snapshot)
    data = analyze(
        state, results, attempts, json.loads(args.offline.read_text())
    )
    args.publication.mkdir()
    (args.publication / "report.md").write_text(render(data))
    (args.publication / "analysis.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    done = {item["directory"].name: item for item in results}
    for attempt in attempts:
        name = attempt["directory"]
        source = args.snapshot / "runs" / name
        ids = done[name]["ids"] if name in done else None
        if (
            ids is None
            and attempt["exit_code"] == 0
            and attempt["case"]
            == (state.get("checked_output_difference") or {}).get("label")
        ):
            ids, _ = bench.read_tokens(source / "stdout.jsonl")
        base.save_run(
            args.publication / "runs" / name,
            source,
            ids,
        )
    print(
        f"Verified {len(results)} complete cases and {len(attempts)} attempts"
    )


if __name__ == "__main__":
    main()
