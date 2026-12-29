#!/usr/bin/env python3
"""Recheck a retrieved K3 queue snapshot against its original inputs."""

import argparse
import importlib
import json
import math
import re
import tarfile
from pathlib import Path, PurePosixPath

bench = importlib.import_module("benchmark-k3")

RUN_FILES = {
    "request.json",
    "exit",
    "stdout.jsonl",
    "stderr.txt",
    "memory.tsv",
    "draft.ids",
    "mtp-drafts.csv",
    "health.txt",
    "supervisor.log",
    "deferred.txt",
    "load-before.txt",
    "load-after.txt",
}


def unpack(archive_path, destination):
    destination.mkdir()
    with tarfile.open(archive_path, "r:") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            parts = path.parts
            run = (
                len(parts) >= 2
                and parts[0] == "runs"
                and re.fullmatch(r"[a-z][a-z0-9-]*", parts[1])
            )
            if len(parts) == 2 and run and member.isdir():
                continue
            allowed = parts == ("queue-status.json",) or (
                len(parts) == 3 and run and parts[2] in RUN_FILES
            )
            if not allowed or not member.isfile() or member.size > 5_000_000:
                raise ValueError(f"unexpected tar member: {member.name}")
            target = destination.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with (
                archive.extractfile(member) as source,
                target.open("xb") as output,
            ):
                output.write(source.read())
    status = json.loads((destination / "queue-status.json").read_text())
    listed = {entry["directory"] for entry in status["attempts"]}
    listed.update(entry["directory"] for entry in status["completed"])
    runs = destination / "runs"
    found = {item.name for item in runs.iterdir()} if runs.is_dir() else set()
    if found != listed:
        raise ValueError("archive attempts do not match the status snapshot")


def load_ids(path):
    return [int(token) for token in path.read_text().split()]


def expected_cases(inputs):
    config = json.loads((inputs / "queue.json").read_text())
    prompts = {prompt["id"]: prompt for prompt in config["prompts"]}
    a9 = load_ids(inputs / "a-9.ids"), config["a9_stopped"]
    e0 = load_ids(inputs / "e-0.ids"), config["e0_stopped"]
    d9 = bench.change_ids(a9[0], 9, all_wrong=True)
    if d9 != load_ids(inputs / "d-9.ids"):
        raise ValueError(
            "D/9 replay does not match the original corruption rule"
        )

    def case(
        label,
        group,
        prompt,
        *,
        drafts=None,
        expected=None,
        full=False,
        sampled=False,
    ):
        request = {
            "prompt": prompt["text"],
            "max_tokens": bench.MAX_CONTEXT if full else 448,
            "draft_ids": drafts,
            "sampling": bench.SAMPLING if sampled else [],
        }
        return label, group, prompt, request, expected

    yield case("c-9", "C", prompts[9], drafts=a9[0], expected=a9)
    yield case("d-9", "D", prompts[9], drafts=d9, expected=a9)
    e9 = yield case("e-plain-9", "E-plain", prompts[9], sampled=True)
    yield case(
        "e-draft-9",
        "E-draft",
        prompts[9],
        drafts=bench.change_ids(e9[0], 9),
        expected=e9,
        sampled=True,
    )
    for prompt in config["long_prompts"]:
        key = prompt["id"]
        ordinary = yield case(f"f-plain-{key}", "F-plain", prompt, full=True)
        if ordinary[1]:
            continue
        yield case(
            f"f-draft-{key}",
            "F-draft",
            prompt,
            drafts=ordinary[0],
            expected=ordinary,
            full=True,
        )
        break
    else:
        return
    new_e0 = yield case(
        "e-plain-0", "E-plain", prompts[0], expected=e0, sampled=True
    )
    yield case(
        "e-draft-0",
        "E-draft",
        prompts[0],
        drafts=bench.change_ids(new_e0[0], 0),
        expected=e0,
        sampled=True,
    )


def read_load(path):
    text = path.read_text().strip()
    fields = text.split()
    if len(fields) != 5 or any(not math.isfinite(float(x)) for x in fields[:3]):
        raise ValueError(f"invalid /proc/loadavg sample: {path.name}")
    if not re.fullmatch(r"\d+/\d+", fields[3]) or not fields[4].isdigit():
        raise ValueError(f"invalid /proc/loadavg counters: {path.name}")
    return text


def verify(inputs, snapshot):
    status = json.loads((snapshot / "queue-status.json").read_text())
    if status["state"] not in {"running", "done", "failed", "gave-up"}:
        raise ValueError("unexpected queue state")
    plan = expected_cases(inputs)
    expected = next(plan)
    records = []
    for entry in status["completed"]:
        if expected is None:
            raise ValueError("unexpected extra completed case")
        label, group, prompt, request, baseline = expected
        directory = snapshot / "runs" / entry["directory"]
        if label != entry["label"] or not re.fullmatch(
            rf"{label}(?:-retry-\d+)?", directory.name
        ):
            raise ValueError(f"expected case {label}, got {entry['label']}")
        if int((directory / "exit").read_text()) != 0:
            raise ValueError(
                f"{label}: nonzero runner exit in a completed case"
            )
        if json.loads((directory / "request.json").read_text()) != request:
            raise ValueError(
                f"{label}: executed request differs from the planned input"
            )
        drafts = request["draft_ids"]
        if drafts is not None and load_ids(directory / "draft.ids") != drafts:
            raise ValueError(f"{label}: replay file differs from the request")
        ids, stopped, stats = bench.case_result(directory, drafts)
        if baseline is not None:
            bench.require_match(
                label, (ids, stopped), baseline, drafts, prompt["tokens"]
            )
        if group == "D" and (
            stats["rounds"] != 32
            or stats["accepted_drafts"]
            or not stats["plain_steps"]
        ):
            raise ValueError("D/9 did not disable speculation after 32 rounds")
        if group.startswith("F-"):
            tail = bench.MAX_CONTEXT - prompt["tokens"]
            if group == "F-plain" and stopped:
                group = "F-early-stop"
            elif (
                stopped
                or len(ids) - 1 != tail
                or (group == "F-draft" and stats["plain_steps"] != tail % 3)
            ):
                raise ValueError(
                    f"{label}: invalid full-context generation or tail"
                )
        row = {
            "group": group,
            "prompt": prompt["id"],
            "prompt_tokens": prompt["tokens"],
            "identical": "reference" if baseline is None else "yes",
            **stats,
        }
        if row != entry["row"]:
            raise ValueError(
                f"{label}: rechecked timing row differs from the K3 timing row"
            )
        if entry["source"] == "new":
            loads = {
                phase: read_load(directory / f"load-{phase}.txt")
                for phase in ("before", "after")
            }
        elif entry["source"] == "reused" and label == "c-9":
            loads = None
        else:
            raise ValueError(f"{label}: invalid run source")
        records.append(
            {
                "label": label,
                "source": entry["source"],
                "directory": directory.name,
                "loads": loads,
                "row": row,
            }
        )
        try:
            expected = plan.send((ids, stopped))
        except StopIteration:
            expected = None
    if status["state"] == "done" and (
        expected is not None
        or not records
        or records[-1]["label"] != "e-draft-0"
    ):
        raise ValueError("a done queue is missing one or more cases")
    return records, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        unpack(args.archive, args.snapshot)
    records, status = verify(args.inputs, args.snapshot)
    path = args.snapshot / "verified.json"
    path.write_text(json.dumps(records, indent=2) + "\n")
    print(f"{status['state']}: rechecked {len(records)} completed cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
