#!/usr/bin/env python3
"""Compare plain and replay-drafted Qwen4 generation on a prepared K3."""

import argparse
import csv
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


def case_result(directory, drafts):
    label = directory.name
    ids, stopped = read_tokens(directory / "stdout.jsonl")
    stderr = (directory / "stderr.txt").read_text()
    with (directory / "memory.tsv").open() as stream:
        memory = min(
            int(row["available_kib"])
            for row in csv.DictReader(stream, delimiter="\t")
        )
    if memory < 1024 * 1024:
        raise RuntimeError(f"{label} fell below 1 GiB of available memory")
    if drafts is None:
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
    return ids, stopped, row


def require_match(label, actual, expected, drafts, prompt_tokens):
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
        location = (
            locate_output(index, ids, drafts, prompt_tokens)
            if drafts is not None
            else ("prefill" if index == 0 else "ordinary decode")
        )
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
    parser.add_argument("--count", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--host", default="k3")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run commands on this host without SSH or task inbox access",
    )
    parser.add_argument("--inbox", type=Path)
    Benchmark(parser.parse_args()).run()
