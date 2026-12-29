#!/usr/bin/env python3
"""Compare plain and replay-drafted Qwen4 generation on a prepared K3."""

import argparse
import csv
import importlib
import io
import itertools
import json
import random
import re
import subprocess
import tarfile
import time
from collections import deque
from pathlib import Path

SPEC_ROOT = Path(__file__).resolve().parents[2]
PROMPTS = SPEC_ROOT / "02-screening/data/prompts.jsonl"
MAX_CONTEXT = 2048
VOCAB = 248320
REPLAY_SEED = 1307
SAMPLING = [
    "--temperature",
    "0.8",
    "--top-p",
    "0.95",
    "--repeat-penalty",
    "1.1",
    "--seed",
    "7",
]
STATS = re.compile(
    r"speculation rounds=(\d+) drafts=(\d+) accepted=(\d+) "
    r"tokens_per_round=(\S+) plain=(\d+) decode_tok_s=(\S+)"
)
TIMING = re.compile(
    r"n-gram lookups [\d.]+ ms \(prefill\) ([\d.]+) ms \(decode\); "
    r"calls [\d.]+ ms \(prefill\) ([\d.]+) ms \(decode\)"
)
GENERATION = re.compile(r"generation prefill_ms=([\d.]+) decode_ms=([\d.]+)")
MTP_TIMING = re.compile(
    r"MTP (\d+) drafts; layer ([\d.]+) ms/draft; head ([\d.]+) ms/draft; "
    r"repair ([\d.]+) ms; prefill ([\d.]+) ms"
)
VERIFY_TIMING = re.compile(r"verify ([\d.]+) ms; commit ([\d.]+) ms")
MTP_DISABLED = re.compile(
    r"MTP disabled round=(\d+) window=(\d+) window_tokens=(\d+)"
)
FIELDS = [
    "group",
    "prompt",
    "prompt_tokens",
    "output_tokens",
    "identical",
    "rounds",
    "accepted_drafts",
    "tokens_per_round",
    "plain_steps",
    "decode_tok_s",
    "min_available_kib",
]


def read_tokens(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if not events or events[-1]["event"] != "done":
        raise RuntimeError(f"incomplete JSON Lines stream: {path.name}")
    selected = [
        event
        for event in events
        if event["event"] == "token" and event["token_id"] >= 0
    ]
    if not selected or selected[0]["phase"] != "prefill":
        raise RuntimeError(f"missing prefill token: {path.name}")
    ids = [event["token_id"] for event in selected]
    if any(not 0 <= token < VOCAB for token in ids):
        raise RuntimeError(f"out-of-range output token: {path.name}")
    return ids, selected[-1]["stopped"]


def change_ids(ids, prompt_id, all_wrong=False):
    rng = random.Random(REPLAY_SEED + prompt_id)
    return ids[:1] + [
        (token + 1) % VOCAB if all_wrong or rng.random() < 0.15 else token
        for token in ids[1:]
    ]


def locate_output(index, output, drafts, prompt_tokens):
    """Recompute the active verify row from the consumed output IDs."""
    if index == 0:
        return "prefill"
    guesses = None
    accepted = rounds = 0
    recent = deque(maxlen=32)
    active = True
    location = "after the last emitted token"
    for position, token in enumerate(output[:index]):
        if (
            guesses is not None
            and accepted < len(guesses)
            and token == guesses[accepted]
        ):
            accepted += 1
            location = f"verification round {rounds}, row {accepted}"
            continue
        if guesses is not None:
            recent.append(accepted + 1)
            if len(recent) == 32 and sum(recent) < 1.9 * 32:
                active = False
            guesses = None
        if active and prompt_tokens + position + 3 <= MAX_CONTEXT:
            guesses = drafts[position + 1 : position + 3]
            rounds += 1
            accepted = 0
            location = f"verification round {rounds}, row 0"
        else:
            active = False
            location = f"ordinary decode after {rounds} verification rounds"
    return location


def memory_phase(samples, lowest, prefill_ms=None):
    if int(lowest["output_bytes"]):
        return "decode"
    first = next(
        (i for i, sample in enumerate(samples) if int(sample["output_bytes"])),
        None,
    )
    if not first or prefill_ms is None:
        return "load/prefill"
    before = float(samples[first - 1]["time_s"]) - prefill_ms / 1000
    after = float(samples[first]["time_s"]) - prefill_ms / 1000
    when = float(lowest["time_s"])
    if when < before:
        return "load"
    if when >= after:
        return "prefill"
    return "load/prefill"


def case_result(
    directory,
    drafts,
    *,
    mtp=False,
    mtp_build=False,
    task_020=False,
    task_021=False,
):
    label = directory.name
    ids, stopped = read_tokens(directory / "stdout.jsonl")
    stderr = (directory / "stderr.txt").read_text()
    with (directory / "memory.tsv").open() as stream:
        samples = list(csv.DictReader(stream, delimiter="\t"))
    lowest = min(samples, key=lambda row: int(row["available_kib"]))
    memory = int(lowest["available_kib"])
    if not (task_020 or task_021) and memory < 1024 * 1024:
        raise RuntimeError(f"{label} fell below 1 GiB of available memory")
    if drafts is None and not mtp:
        timing = TIMING.search(stderr)
        if not timing:
            raise RuntimeError(f"missing ordinary decode timing for {label}")
        elapsed = sum(map(float, timing.groups()))
        rounds, accepted, tokens_per_round, plain = (
            0,
            0,
            "0.000",
            len(ids) - 1,
        )
        rate = f"{plain * 1000 / elapsed if elapsed else 0:.3f}"
    else:
        timing = STATS.search(stderr)
        if not timing:
            raise RuntimeError(f"missing speculative timing for {label}")
        rounds, accepted, tokens_per_round, plain, rate = (
            int(timing[1]),
            int(timing[3]),
            timing[4],
            int(timing[5]),
            timing[6],
        )
        if rounds + accepted + plain != len(ids) - 1:
            raise RuntimeError(
                f"decode counts disagree with the stream for {label}"
            )
    row = {
        "output_tokens": len(ids),
        "rounds": rounds,
        "accepted_drafts": accepted,
        "tokens_per_round": tokens_per_round,
        "plain_steps": plain,
        "decode_tok_s": rate,
        "min_available_kib": memory,
    }
    if mtp_build:
        generation = GENERATION.search(stderr)
        verify = VERIFY_TIMING.search(stderr)
        if not generation or not verify:
            raise RuntimeError(
                f"missing generation or verification timing for {label}"
            )
        row["prefill_ms"], row["decode_ms"] = map(float, generation.groups())
        row["verify_ms"], row["commit_ms"] = map(float, verify.groups())
        if row["decode_ms"] <= 0 and len(ids) > 1:
            raise RuntimeError(f"{label}: nonpositive decode time")
        if row["decode_ms"] > 0:
            row["decode_tok_s"] = (
                f"{(len(ids) - 1) * 1000 / row['decode_ms']:.3f}"
            )
        if mtp:
            timings = MTP_TIMING.search(stderr)
            if (
                not timings
                or (not rounds and not task_021)
                or int(timings[1]) != 2 * rounds
            ):
                raise RuntimeError(
                    f"{label}: missing or inconsistent MTP draft timing"
                )
            (
                row["layer_ms_per_draft"],
                row["head_ms_per_draft"],
                row["repair_ms"],
                row["mtp_prefill_ms"],
            ) = map(float, timings.groups()[1:])
    if task_021:
        disabled = MTP_DISABLED.search(stderr)
        row["disable_round"] = None
        row["disable_window_tokens"] = None
        if disabled:
            round_number, window, tokens = map(int, disabled.groups())
            if (
                not mtp
                or window != 64
                or not window <= round_number == rounds
                or not window <= tokens < 1.6 * window
                or not plain
            ):
                raise RuntimeError(f"{label}: invalid MTP disable statistics")
            row["disable_round"] = round_number
            row["disable_window_tokens"] = tokens
    if task_020 or task_021:
        row["below_memory_target"] = memory < 512000
        row["min_memory_phase"] = memory_phase(
            samples, lowest, row.get("prefill_ms")
        )
    return ids, stopped, row


def mtp_020_cases(config):
    prompts = {p["id"]: p for p in config["prompts"]}
    for key in (9, 0, *range(1, 9), 10, 11):
        for group in ("P", "M", "L"):
            yield group, prompts[key], 448
    for group in ("F-plain", "F-mtp"):
        yield group, config["long_prompts"][0], MAX_CONTEXT
    for key in (0, 9):
        for group in ("E-plain", "E-mtp"):
            yield group, prompts[key], 448


def mtp_021_cases(config):
    prompts = {p["id"]: p for p in config["prompts"]}
    for key in (109, *range(100, 109), 110, 111, 9, 11):
        for group in ("P", "D"):
            yield group, prompts[key], MAX_CONTEXT if key == 106 else 448
        if key in (100, 103, 107, 109):
            prompt = dict(prompts[key], tokens=prompts[key]["low_tokens"])
            for group in ("PT", "DT"):
                yield group, prompt, 448
    for group in ("chat-plain", "chat-mtp"):
        yield group, prompts[109], 448


def check_mtp_log(directory, ids, row, prompt_tokens):
    with (directory / "mtp-drafts.csv").open() as stream:
        records = list(csv.DictReader(stream))
    if len(records) != row["rounds"]:
        raise RuntimeError(f"{directory.name}: MTP log round count differs")
    offset = 0
    for record in records:
        position = int(record["position"])
        confirmed = int(record["confirmed"])
        rows = int(record["rows"])
        drafts = [int(record[f"draft{i}"]) for i in (1, 2)]
        confidence = [float(record[f"confidence{i}"]) for i in (1, 2)]
        if (
            position != prompt_tokens + offset
            or not 1 <= rows <= 3
            or ids[offset : offset + rows] != [confirmed, *drafts][:rows]
            or not all(0 <= token < 131072 for token in drafts)
            or not all(0 < probability <= 1 for probability in confidence)
        ):
            raise RuntimeError(
                f"{directory.name}: invalid MTP log at position {position}"
            )
        offset += rows
    if offset != row["rounds"] + row["accepted_drafts"]:
        raise RuntimeError(f"{directory.name}: MTP log accepted count differs")
    return records


def require_match(
    label, actual, expected, drafts, prompt_tokens, *, mtp=False, draft_log=None
):
    ids, stopped = actual
    if (ids, stopped) != expected:
        different = (
            next(
                (i, plain, speculative)
                for i, (plain, speculative) in enumerate(
                    itertools.zip_longest(expected[0], ids)
                )
                if plain != speculative
            )
            if ids != expected[0]
            else (len(ids) - 1, expected[1], stopped)
        )
        index, plain, speculative = different
        location = "prefill" if index == 0 else "ordinary decode"
        if drafts is not None:
            location = locate_output(index, ids, drafts, prompt_tokens)
        elif mtp and index:
            location = "MTP decode"
            if draft_log and draft_log.is_file():
                position = prompt_tokens + index - 1
                with draft_log.open() as stream:
                    for number, row in enumerate(csv.DictReader(stream), 1):
                        offset = position - int(row["position"])
                        if 0 <= offset < int(row["rows"]):
                            location = (
                                f"MTP verification round {number}, row {offset}"
                            )
                            break
        raise RuntimeError(
            f"{label}: output index {index}, {location}, expected {plain}, got {speculative}"
        )


class Benchmark:
    def __init__(self, args):
        self.args = args
        self.local = getattr(args, "local", False)
        self.command_prefix = (
            ["bash", "-c"]
            if self.local
            else [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=12",
                "-o",
                "UpdateHostKeys=no",
                "-o",
                "ControlPath=none",
                args.host,
            ]
        )
        self.last_report = time.monotonic()
        self.args.work.mkdir(parents=True, exist_ok=True)

    def remote(self, command, data=None):
        result = subprocess.run(
            [*self.command_prefix, command], input=data, capture_output=True
        )
        if result.returncode:
            transport = "Local" if self.local else "SSH"
            raise RuntimeError(
                f"{transport} command exited {result.returncode}\n"
                f"{result.stdout.decode(errors='replace')}"
                f"{result.stderr.decode(errors='replace')}"
            )
        return result.stdout

    def refresh_inbox(self):
        if self.local or self.args.inbox is None:
            return
        subprocess.run(
            ["git", "pull", "--rebase", "--autostash"],
            cwd=self.args.inbox,
            check=True,
        )
        if (self.args.inbox / "STOP").exists():
            raise RuntimeError("STOP is present in the task inbox")

    def report(self, note):
        if not self.local and self.args.inbox is not None:
            subprocess.run(
                ["./report.sh", "013", "running", note],
                cwd=self.args.inbox,
                check=True,
            )
        self.last_report = time.monotonic()

    def wait_for_board(self, label):
        """Defer a case that was rejected before the model started."""
        while True:
            time.sleep(60)
            self.refresh_inbox()
            response = self.remote(
                'set -eu; ls "$HOME/qwen4" >/dev/null; '
                'if pgrep -x "buddy-cli|verify_check" >/dev/null; then '
                'printf "busy\\n"; exit; else test "$?" -eq 1; fi; '
                "memory=$(free -m); "
                "processes=$(ps -eo uid=,rss=,pcpu=); "
                'if printf "%s\\n" "$memory" | '
                "awk '/^Mem:/ {ok=($2-$7 <= 1536)} END {exit !ok}' && "
                'printf "%s\\n" "$processes" | awk -v owner="$(id -u)" '
                "'$1 != owner && ($2 >= 1048576 || $3 >= 200) {busy=1} "
                "END {exit (NR == 0 || busy)}'; "
                'then printf "ready\\n"; else printf "busy\\n"; fi'
            ).strip()
            if response == b"ready":
                return
            if response != b"busy":
                raise RuntimeError(
                    f"unexpected K3 health response: {response!r}"
                )
            print(f"{label} waiting for other K3 work to finish", flush=True)
            if time.monotonic() - self.last_report > 30 * 60:
                self.report(f"K3 其他负载仍高，{label} 等待空闲")

    def count(self, text):
        output = subprocess.check_output(
            [self.args.count, self.args.vocab], input=text, text=True
        )
        return int(output)

    def launch(self, label, request):
        payload = json.dumps(request, ensure_ascii=False).encode()
        command = (
            'set -euC; umask 077; cd "$HOME/qwen4/bin-013"; '
            f'mkdir "runs/{label}"; cat > "runs/{label}/request.json"; '
            f"(exec nohup setsid python3 ./run-on-k3.py {label} "
            f'< /dev/null > "runs/{label}/supervisor.log" 2>&1) & '
            'printf "%s\\n" "$!"'
        )
        return int(self.remote(command, payload).strip())

    def collect(self, label, pid, directory):
        while True:
            time.sleep(60)
            status = self.remote(
                f'set -eu; base="$HOME/qwen4/bin-013/runs/{label}"; '
                'if [ -s "$base/exit" ]; then '
                'ls "$HOME/qwen4" >/dev/null; cat "$base/exit"; '
                f'elif ps -p {pid} -o args= | grep -Fq "python3 ./run-on-k3.py {label}"; then '
                'printf "pending\\n"; '
                'elif [ -s "$base/exit" ]; then '
                'ls "$HOME/qwen4" >/dev/null; cat "$base/exit"; '
                'else cat "$base/supervisor.log"; exit 4; fi'
            ).strip()
            if status != b"pending":
                break
            print(f"{label} is running (K3 PID {pid})", flush=True)
        archive = self.remote(
            f'tar -cf - -C "$HOME/qwen4/bin-013/runs/{label}" .'
        )
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as files:
            allowed = (
                "stdout.jsonl",
                "stderr.txt",
                "memory.tsv",
                "exit",
                "health.txt",
                "supervisor.log",
            )
            for item in files.getmembers():
                name = item.name.removeprefix("./")
                if name in allowed and item.isfile():
                    (directory / name).write_bytes(
                        files.extractfile(item).read()
                    )
        time.sleep(10)

    def case(self, label, prompt, *, steps=448, drafts=None, sampling=()):
        request = {
            "prompt": prompt,
            "max_tokens": steps,
            "draft_ids": drafts,
            "sampling": list(sampling),
        }
        base_label = label
        attempt = 0
        while True:
            directory = self.args.work / label
            if not directory.exists():
                if attempt:
                    self.wait_for_board(label)
                self.refresh_inbox()
                directory.mkdir()
                (directory / "request.json").write_text(
                    json.dumps(request, ensure_ascii=False)
                )
                pid = self.launch(label, request)
                (directory / "pid").write_text(f"{pid}\n")
                print(f"{label} started (K3 PID {pid})", flush=True)
            elif (
                json.loads((directory / "request.json").read_text()) != request
            ):
                raise RuntimeError(f"saved request differs for {label}")
            if not (directory / "exit").is_file():
                self.collect(
                    label, int((directory / "pid").read_text()), directory
                )
            status = int((directory / "exit").read_text())
            if status == 0:
                break
            errors = "\n".join(
                (directory / name).read_text(errors="replace")
                for name in ("stderr.txt", "supervisor.log")
                if (directory / name).is_file()
            )
            if (
                status != 1
                or (directory / "stdout.jsonl").exists()
                or "another user's process has a large load" not in errors
            ):
                raise RuntimeError(f"{label} exited {status}\n{errors}")
            print(
                f"{label} was deferred by the K3 preflight before model launch",
                flush=True,
            )
            attempt += 1
            label = f"{base_label}-retry-{attempt}"
        ids, stopped, row = case_result(directory, drafts)
        print(f"{label} complete: {row}", flush=True)
        if time.monotonic() - self.last_report > 30 * 60:
            self.report(f"K3 已完成 {label}，继续其余对照")
        return ids, stopped, row

    def compare(
        self, label, prompt, expected, drafts, prompt_tokens, **options
    ):
        ids, stopped, row = self.case(label, prompt, drafts=drafts, **options)
        require_match(label, (ids, stopped), expected, drafts, prompt_tokens)
        return row

    def long_prompt(self, prompt):
        repeated = prompt + "\n\n"
        text = repeated * (1950 // max(1, self.count(prompt) - 22) + 5)
        low, high = 0, len(text)
        while low + 1 < high:
            middle = (low + high) // 2
            if self.count(text[:middle]) <= 1950:
                low = middle
            else:
                high = middle
        while low:
            candidate = text[:low]
            size = self.count(candidate)
            if size <= 1950 and (MAX_CONTEXT - size) % 3:
                if size < 1900:
                    raise RuntimeError(f"long context is only {size} tokens")
                return candidate, size
            low -= 1
        raise RuntimeError("could not construct a long prompt")

    def run(self):
        records = [
            json.loads(line) for line in PROMPTS.read_text().splitlines()
        ]
        prompts = {record["id"]: record["prompt"] for record in records}
        if set(prompts) != set(range(12)):
            raise RuntimeError("expected twelve prompts numbered 0 through 11")
        base, lengths, rows = {}, {}, []
        resumed = (self.args.work / "b-9" / "exit").is_file()

        def append(group, prompt, size, row, identical="yes"):
            rows.append(
                dict(
                    group=group,
                    prompt=prompt,
                    prompt_tokens=size,
                    identical=identical,
                    **row,
                )
            )
            with (self.args.work / "timings.csv").open(
                "w", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)

        for prompt_id in [
            9,
            *[index for index in sorted(prompts) if index != 9],
        ]:
            text = prompts[prompt_id]
            size = lengths[prompt_id] = self.count(text)
            ids, stopped, row = self.case(f"a-{prompt_id}", text)
            base[prompt_id] = ids, stopped
            (self.args.work / f"a-{prompt_id}" / "answer.ids").write_text(
                " ".join(map(str, ids)) + "\n"
            )
            append("A", prompt_id, size, row, "reference")
            row = self.compare(
                f"b-{prompt_id}",
                text,
                base[prompt_id],
                change_ids(ids, prompt_id),
                size,
            )
            append("B", prompt_id, size, row)
            if prompt_id == 9 and not resumed:
                self.report(
                    "K3 提示词 9 的普通和 15% 错草稿输出逐词一致，继续其余用例"
                )

        for prompt_id in (0, 9):
            text, size = prompts[prompt_id], lengths[prompt_id]
            expected = base[prompt_id]
            row = self.compare(
                f"c-{prompt_id}", text, expected, expected[0], size
            )
            append("C", prompt_id, size, row)
            row = self.compare(
                f"d-{prompt_id}",
                text,
                expected,
                change_ids(expected[0], prompt_id, True),
                size,
            )
            if (
                row["rounds"] != 32
                or row["accepted_drafts"]
                or row["plain_steps"] == 0
            ):
                raise RuntimeError(
                    f"D/{prompt_id}: did not switch off after 32 incorrect rounds"
                )
            append("D", prompt_id, size, row)
            ids, stopped, row = self.case(
                f"e-plain-{prompt_id}", text, sampling=SAMPLING
            )
            append("E-plain", prompt_id, size, row, "reference")
            row = self.compare(
                f"e-draft-{prompt_id}",
                text,
                (ids, stopped),
                change_ids(ids, prompt_id),
                size,
                sampling=SAMPLING,
            )
            append("E-draft", prompt_id, size, row)

        for prompt_id in [
            6,
            *[index for index in sorted(prompts) if index != 6],
        ]:
            text, size = self.long_prompt(prompts[prompt_id])
            ids, stopped, row = self.case(
                f"f-plain-{prompt_id}", text, steps=MAX_CONTEXT
            )
            if stopped or len(ids) - 1 != MAX_CONTEXT - size:
                print(
                    f"F/{prompt_id} ended early at {len(ids)} tokens",
                    flush=True,
                )
                append("F-early-stop", prompt_id, size, row, "reference")
                continue
            append("F-plain", prompt_id, size, row, "reference")
            row = self.compare(
                f"f-draft-{prompt_id}",
                text,
                (ids, stopped),
                ids,
                size,
                steps=MAX_CONTEXT,
            )
            if row["plain_steps"] != (MAX_CONTEXT - size) % 3:
                raise RuntimeError(
                    f"F/{prompt_id}: did not use ordinary decode for the context tail"
                )
            append("F-draft", prompt_id, size, row)
            break
        else:
            raise RuntimeError("no long prompt filled the available context")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--count", type=Path)
    parser.add_argument("--vocab", type=Path)
    parser.add_argument("--host", default="k3")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run commands on this host without SSH or task inbox access",
    )
    parser.add_argument(
        "--mtp-queue",
        action="store_true",
        help="Use the prepared task 018 queue at WORK (requires --local)",
    )
    parser.add_argument("--inbox", type=Path)
    args = parser.parse_args()
    if args.mtp_queue:
        if not args.local:
            parser.error("--mtp-queue requires --local")
        raise SystemExit(
            importlib.import_module("queue-k3").Queue(args.work).run()
        )
    if not args.count or not args.vocab:
        parser.error("--count and --vocab are required without --mtp-queue")
    Benchmark(args).run()
