#!/usr/bin/env python3
"""Exercise the whole queue with an offline runner, without contacting K3."""

import argparse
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
    if (
        label == "d-9"
        and scenario == "retry"
        or label.startswith("d-9")
        and scenario == "timeout"
    ):
        (directory / "deferred.txt").write_text("injected preflight refusal\n")
        (directory / "exit").write_text("75\n")
        return 75

    stopped = False
    if label.startswith(("c-9", "d-9")):
        ids = list(map(int, (root / "a-9.ids").read_text().split()))
        stopped = config["a9_stopped"]
    elif label.startswith("e-") and label.endswith("-0"):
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
    (directory / "memory.tsv").write_text("time_s\tavailable_kib\n0\t2000000\n")
    n = len(ids) - 1
    if request["draft_ids"] is None:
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
    root = workspace / scenario / "qwen4/bin-013/queue"
    root.mkdir(parents=True)
    for name in ("queue.json", "a-9.ids", "d-9.ids", "e-0.ids"):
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
    args = parser.parse_args()
    queue = importlib.import_module("queue-k3")
    bench = importlib.import_module("benchmark-k3")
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
