#!/usr/bin/env python3
"""Exercise the whole queue with an offline runner, without contacting K3."""

import argparse
import csv
import importlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path


def fake_runner():
    label = sys.argv[1]
    directory = Path(sys.argv[3]) / label
    root = directory.parent.parent
    scenario = (root / "scenario.txt").read_text()
    request = json.loads((directory / "request.json").read_text())
    config = json.loads((root / "queue.json").read_text())
    mtp_build = request.get("model_build") == "mtp2"
    task_020 = request.get("task") == "020"
    case = label.split("-retry-", 1)[0]
    if (
        label == "d-9"
        and scenario == "retry"
        or label.startswith("d-9")
        and scenario == "timeout"
        or label == "p-9"
        and scenario == "mtp-retry"
    ):
        (directory / "deferred.txt").write_text("injected preflight refusal\n")
        (directory / "exit").write_text("75\n")
        return 75

    if (
        scenario == "mtp-020-recover"
        and label == "m-9"
        or scenario == "mtp-020-skip"
        and case == "m-9"
        or scenario == "mtp-020-stop"
        and case in {"p-9", "m-9", "l-9"}
    ):
        (directory / "memory.tsv").write_text(
            "time_s\tavailable_kib\tfree_kib\tcached_kib\tanon_pages_kib\tvmrss_kib\toutput_bytes\n"
            "0\t300000\t100000\t200000\t31000000\t30000000\t0\n"
        )
        (directory / "stderr.txt").write_text("MemAvailable stop: 300000 KiB\n")
        (directory / "exit").write_text("70\n")
        return 70

    stopped = False
    if mtp_build and label.startswith(("p-", "m0-", "m1-", "m-", "l-")):
        key = label.split("-")[1]
        ids = list(map(int, (root / f"a-{key}.ids").read_text().split()))
        stopped = ids[-1] in (248044, 248046)
    elif label.startswith(("c-9", "d-9")):
        ids = list(map(int, (root / "a-9.ids").read_text().split()))
        stopped = config["a9_stopped"]
    elif not mtp_build and label.startswith("e-") and label.endswith("-0"):
        ids = list(map(int, (root / "e-0.ids").read_text().split()))
        stopped = config["e0_stopped"]
    elif label.startswith("f-"):
        prompt = next(
            p for p in config["long_prompts"] if p["text"] == request["prompt"]
        )
        ids = list(range(220, 221 + 2048 - prompt["tokens"]))
    else:
        ids = list(range(220, 301))
    if scenario == "mismatch" and label == "d-9":
        ids[5] += 1
    if scenario == "mtp-mismatch" and label == "m0-9":
        ids[5] += 1
    if scenario == "mtp-020-mismatch" and label == "m-9":
        ids[5] += 1
    with (directory / "stdout.jsonl").open("w") as stream:
        for i, token in enumerate(ids):
            stream.write(
                json.dumps(
                    {
                        "event": "token",
                        "token_id": token,
                        "phase": "prefill" if i == 0 else "decode",
                        "stopped": stopped and i == len(ids) - 1,
                    }
                )
                + "\n"
            )
        stream.write('{"event":"done"}\n')
    if task_020:
        (directory / "memory.tsv").write_text(
            "time_s\tavailable_kib\tfree_kib\tcached_kib\tanon_pages_kib\tvmrss_kib\toutput_bytes\n"
            "0\t2000000\t1000000\t1000000\t30000000\t28000000\t0\n"
            "1\t500000\t200000\t300000\t31500000\t29000000\t100\n"
        )
    else:
        (directory / "memory.tsv").write_text(
            "time_s\tavailable_kib\n0\t2000000\n"
        )
    n = len(ids) - 1
    if mtp_build:
        offset = 0
        records = []
        if request["mtp"]:
            prompt = next(
                p
                for p in config["prompts"] + config["long_prompts"]
                if p["text"] == request["prompt"]
            )
            while offset < n and prompt["tokens"] + offset + 3 <= 2048:
                guesses = [
                    ids[i] if i < len(ids) and ids[i] < 131072 else 0
                    for i in (offset + 1, offset + 2)
                ]
                rows = 1
                while (
                    rows < 3
                    and offset + rows < n
                    and guesses[rows - 1] == ids[offset + rows]
                ):
                    rows += 1
                records.append(
                    (
                        prompt["tokens"] + offset,
                        ids[offset],
                        *guesses,
                        rows,
                        0.8,
                        0.7,
                    )
                )
                offset += rows
        rounds = len(records)
        stats = (
            "generation prefill_ms=7.1 decode_ms=20.0\n"
            "verify 10.0 ms; commit 0.3 ms\n"
            "n-gram lookups 1 ms (prefill) 10 ms (decode); calls 2 ms (prefill) 20 ms (decode)\n"
        )
        if request["mtp"]:
            stats += (
                f"speculation rounds={rounds} drafts={2 * rounds} accepted={offset - rounds} "
                f"tokens_per_round={offset / rounds:.3f} plain={n - offset} decode_tok_s=16\n"
            )
            if scenario != "mtp-no-weights":
                stats += f"MTP {2 * rounds} drafts; layer 2.000 ms/draft; head 5.600 ms/draft; repair 1.0 ms; prefill 4.2 ms\n"
        if request["log_drafts"]:
            with (directory / "mtp-drafts.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "position",
                        "confirmed",
                        "draft1",
                        "draft2",
                        "rows",
                        "confidence1",
                        "confidence2",
                    ]
                )
                writer.writerows(records)
    elif request["draft_ids"] is None:
        stats = "n-gram lookups 1 ms (prefill) 10 ms (decode); calls 2 ms (prefill) 20 ms (decode)\n"
    else:
        rounds, accepted, plain = (
            (32, 0, n - 32)
            if label.startswith("d-")
            else (n // 3, 2 * (n // 3), n % 3)
        )
        stats = (
            f"speculation rounds={rounds} drafts={2 * rounds} accepted={accepted} "
            f"tokens_per_round=2 plain={plain} decode_tok_s=16\n"
        )
        (directory / "draft.ids").write_text(
            " ".join(map(str, request["draft_ids"])) + "\n"
        )
    (directory / "stderr.txt").write_text(stats)
    (directory / "exit").write_text("0\n")
    return 0


def run_fake(queue, inputs, workspace, scenario, old=None):
    mtp = scenario.startswith("mtp-")
    bin_name = "bin-018" if mtp else "bin-013"
    root = workspace / scenario / "qwen4" / bin_name / "queue"
    root.mkdir(parents=True)
    input_files = (
        ("queue.json", *(f"a-{i}.ids" for i in range(12)))
        if mtp
        else ("queue.json", "a-9.ids", "d-9.ids", "e-0.ids")
    )
    for name in input_files:
        shutil.copyfile(inputs / name, root / name)
    shutil.copyfile(__file__, root / "run-on-k3.py")
    (root / "scenario.txt").write_text(scenario)
    if old is not None:
        shutil.copytree(old, root.parent / "runs/c-9")
    waits = []
    test = queue.Queue(root, sleep=waits.append, clock=lambda: sum(waits))
    code = test.run()
    state = json.loads((root / "queue-status.json").read_text())
    return root, code, state, waits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--mtp-020", action="store_true")
    args = parser.parse_args()
    queue = importlib.import_module("queue-k3")
    bench = importlib.import_module("benchmark-k3")
    if args.mtp_020:
        config = json.loads((args.inputs / "queue.json").read_text())
        expected = [
            f"{group.lower()}-{prompt['id']}"
            for group, prompt, _ in bench.mtp_020_cases(config)
        ]
        assert len(expected) == 42 and expected[:6] == [
            "p-9",
            "m-9",
            "l-9",
            "p-0",
            "m-0",
            "l-0",
        ]
        for scenario, skipped, retries in (
            ("mtp-020-recover", [], 1),
            ("mtp-020-skip", ["m-9"], 1),
        ):
            root, code, state, waits = run_fake(
                queue, args.inputs, args.workspace, scenario
            )
            assert code == 0 and state["state"] == "done"
            assert [row["label"] for row in state["completed"]] == [
                label for label in expected if label not in skipped
            ]
            assert [row["label"] for row in state["skipped"]] == skipped
            assert waits.count(60) == retries and waits.count(10) == 41
            for row in state["completed"]:
                directory = root / "runs" / row["directory"]
                request = json.loads((directory / "request.json").read_text())
                assert request["task"] == "020" and request["draft_ids"] is None
                assert request["log_drafts"] == (row["row"]["group"] == "L")
                assert row["row"]["below_memory_target"]
                assert row["row"]["min_memory_phase"] == "decode"

        _, code, state, waits = run_fake(
            queue, args.inputs, args.workspace, "mtp-020-stop"
        )
        assert code == 1 and "three consecutive" in state["error"]
        assert [row["label"] for row in state["skipped"]] == expected[:3]
        assert not state["completed"] and len(state["attempts"]) == 6
        assert waits.count(60) == 3 and waits.count(10) == 2

        _, code, state, _ = run_fake(
            queue, args.inputs, args.workspace, "mtp-020-mismatch"
        )
        assert code == 1 and "output index 5" in state["error"]
        assert [row["label"] for row in state["completed"]] == ["p-9"]

        stop = importlib.import_module("run-on-k3").memory_stop
        assert stop(307199, None, True)
        assert not stop(307200, None, True)
        assert not stop(511999, 512000, True)
        assert stop(511999, 511999, True)
        assert not stop(512000, 511999, True)
        assert stop(1048575, None, False)
        print(
            "020 fake queues passed: retry success, repeat stop and continue, three stops, mismatch, memory thresholds."
        )
        return 0
    if args.mtp:
        root, code, state, waits = run_fake(
            queue, args.inputs, args.workspace, "mtp-retry"
        )
        assert code == 0 and state["state"] == "done"
        expected = [
            f"{group}-{key}"
            for key in (9, *[i for i in range(12) if i != 9])
            for group in ("p", "m0", "m1")
        ] + [
            "e-plain-0",
            "e-mtp-0",
            "e-plain-9",
            "e-mtp-9",
            "f-plain-6",
            "f-mtp-6",
        ]
        assert [row["label"] for row in state["completed"]] == expected
        assert waits.count(300) == 1 and waits.count(10) == 41
        for row in state["completed"]:
            directory = root / "runs" / row["directory"]
            request = json.loads((directory / "request.json").read_text())
            assert request["draft_ids"] is None
            assert request["log_drafts"] == (row["row"]["group"] == "M0")
            assert (directory / "mtp-drafts.csv").is_file() == request[
                "log_drafts"
            ]
        for scenario, error in (
            ("mtp-mismatch", "output index 5"),
            ("mtp-no-weights", "missing or inconsistent MTP draft timing"),
        ):
            _, code, state, _ = run_fake(
                queue, args.inputs, args.workspace, scenario
            )
            assert (
                code == 1
                and state["state"] == "failed"
                and error in state["error"]
            )
            assert [row["label"] for row in state["completed"]] == ["p-9"]
        print(
            "Verified all 42 MTP queue cases, retry, mismatch stop and missing-MTP stop."
        )
        return 0
    root, code, state, waits = run_fake(
        queue, args.inputs, args.workspace, "retry"
    )
    assert code == 0 and state["state"] == "done" and state["current"] is None
    labels = [item["label"] for item in state["completed"]]
    assert labels == [
        "c-9",
        "d-9",
        "e-plain-9",
        "e-draft-9",
        "f-plain-6",
        "f-draft-6",
        "e-plain-0",
        "e-draft-0",
    ]
    assert [entry["exit_code"] for entry in state["attempts"]] == [0, 75] + [
        0
    ] * 7
    assert waits.count(300) == 1 and waits.count(10) == 7
    assert state["retry_wait_seconds"] == 300 and len(state["attempts"]) == 9
    for attempt in state["attempts"]:
        directory = root / "runs" / attempt["directory"]
        assert (directory / "load-before.txt").stat().st_size > 0
        assert (directory / "load-after.txt").stat().st_size > 0
    for label, prompt in (("e", 9), ("e", 0), ("f", 6)):
        plain = bench.read_tokens(
            root / "runs" / f"{label}-plain-{prompt}" / "stdout.jsonl"
        )[0]
        record = json.loads(
            (
                root / "runs" / f"{label}-draft-{prompt}" / "request.json"
            ).read_text()
        )
        assert record["draft_ids"] == (
            bench.change_ids(plain, prompt) if label == "e" else plain
        )
    archive = io.BytesIO()
    queue.export_results(root, archive)
    with tarfile.open(fileobj=io.BytesIO(archive.getvalue())) as contents:
        assert json.load(contents.extractfile("queue-status.json")) == state
        assert "runs/d-9-retry-1/load-after.txt" in contents.getnames()

    _, code, state, waits = run_fake(
        queue, args.inputs, args.workspace, "mismatch"
    )
    assert code == 1 and state["state"] == "failed"
    assert (
        "output index 5" in state["error"]
        and "verification round" in state["error"]
    )
    assert [row["label"] for row in state["completed"]] == ["c-9"]
    assert len(state["attempts"]) == 2 and waits == [10]

    _, code, state, waits = run_fake(
        queue, args.inputs, args.workspace, "timeout"
    )
    assert code == 1 and state["state"] == "gave-up"
    assert waits == [10] + [300] * 36 and state["retry_wait_seconds"] == 10800
    assert [row["label"] for row in state["completed"]] == ["c-9"]

    _, code, state, _ = run_fake(
        queue, args.inputs, args.workspace, "reuse", old=root / "runs/c-9"
    )
    assert code == 0 and state["state"] == "done"
    assert state["completed"][0]["source"] == "reused"
    assert all(entry["case"] != "c-9" for entry in state["attempts"])
    print(
        "Verified eight-case queue, exact replay IDs, preflight retry, mismatch stop, three-hour wait budget, C/9 reuse, and tar snapshot."
    )
    return 0


if __name__ == "__main__":
    sys.exit(fake_runner() if Path(__file__).name == "run-on-k3.py" else main())
