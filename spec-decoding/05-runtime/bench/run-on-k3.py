#!/usr/bin/env python3
"""Run one Qwen4 case on K3 and sample available memory."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

QWEN = Path.home() / "qwen4"
BIN = QWEN / "bin-013"
MIN_AVAILABLE = 1024 * 1024
PREFLIGHT_DEFERRED = 75
START = r"""
set -eu
cd "$HOME/qwen4"
busy() {
  printf '%s\n' "$1" >&2
  if test -n "${BUDDY_K3_DEFERRED_FILE:-}"; then
    printf '%s\n' "$1" > "$BUDDY_K3_DEFERRED_FILE"
    exit 75
  fi
  exit "$2"
}
if pgrep -ax 'buddy-cli|verify_check' >&2; then
  busy 'A model process is already running' 4
else
  test "$?" -eq 1
fi
./verify-payload.sh >&2
memory=$(free -m)
printf '%s\n' "$memory" | awk '/^Mem:/ {ok=($2-$7 <= 1536)} END {exit !ok}' ||
  busy 'Available memory is more than 1536 MiB below total memory' 1
df -PB1 . | awk 'NR==2 {ok=($4 >= 20000000000)} END {exit !ok}'
findmnt -no OPTIONS -T . | awk -F, '{for (i=1; i<=NF; ++i) if ($i=="rw") rw=1} END {exit !rw}'
export TMPDIR="$PWD/tmp" BUDDY_RAX_PAYLOAD_DIR="$PWD/rax_payload"
ulimit -c 0
echo 1000 > /proc/self/oom_score_adj
echo 0 > /proc/set_ai_thread
if test "$1" = mtp2; then
  bin=bin-018
  model=bin-018
else
  bin=bin-013
  model=bin-012
fi
shift
exec "./$bin/buddy-cli" --model qwen4_moe.rax \
  --model-so "$PWD/$model/qwen4_moe_model.so" \
  --runner-so "$PWD/$bin/qwen4_moe_runner.so" "$@"
"""


class PreflightBusy(RuntimeError):
    pass


def available_kib():
    with Path("/proc/meminfo").open() as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    raise RuntimeError("MemAvailable is missing")


def stop_child(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def check_health(log):
    for args in (("who",), ("free", "-m"), ("df", "-h", QWEN)):
        subprocess.run(args, stdout=log, stderr=log, check=True)
    output = subprocess.check_output(
        ["ps", "-eo", "uid=,pid=,rss=,pcpu=,comm=", "--sort=-rss"], text=True
    )
    lines = output.splitlines()
    for line in lines[:12]:
        log.write(line + "\n")
    log.flush()
    for line in lines:
        uid, _, rss, cpu, _ = line.split(maxsplit=4)
        if int(uid) != os.getuid() and (
            int(rss) >= MIN_AVAILABLE or float(cpu) >= 200
        ):
            raise PreflightBusy(
                f"another user's process has a large load: {line.strip()}"
            )


def run_case(directory, request, defer_busy=False):
    environment = dict(
        os.environ, BUDDY_QWEN4_TIMING="1", BUDDY_QWEN4_REASONING="off"
    )
    deferred = directory / "deferred.txt"
    if defer_busy:
        environment["BUDDY_K3_DEFERRED_FILE"] = str(deferred)
    draft_ids = request["draft_ids"]
    model_build = request.get("model_build", "replay")
    mtp = request.get("mtp", False)
    if model_build == "mtp2":
        for key in (
            "BUDDY_QWEN4_DRAFT_IDS",
            "BUDDY_QWEN4_MTP_DIR",
            "BUDDY_QWEN4_DRAFT_LOG",
            "BUDDY_QWEN4_MIN_TOKENS_PER_ROUND",
        ):
            environment.pop(key, None)
        if mtp:
            environment["BUDDY_QWEN4_MTP_DIR"] = str(QWEN / "bin-018")
            if request["log_drafts"]:
                environment["BUDDY_QWEN4_DRAFT_LOG"] = str(
                    directory / "mtp-drafts.csv"
                )
                environment["BUDDY_QWEN4_MIN_TOKENS_PER_ROUND"] = "0"
    if draft_ids is not None:
        path = directory / "draft.ids"
        with path.open("x") as file:
            print(*draft_ids, file=file)
        environment["BUDDY_QWEN4_DRAFT_IDS"] = str(path)
    args = [
        "bash",
        "-c",
        START,
        "run-on-k3",
        model_build,
        "--prompt",
        request["prompt"],
        "--max-tokens",
        str(request["max_tokens"]),
        "--stream-jsonl",
        "--draft-tokens",
        "2" if mtp or draft_ids is not None else "0",
        *request["sampling"],
    ]
    with (directory / "health.txt").open("x") as health:
        try:
            check_health(health)
        except PreflightBusy as error:
            if not defer_busy:
                raise
            deferred.write_text(f"{error}\n")
            print(error, file=sys.stderr)
            return PREFLIGHT_DEFERRED
    with (
        (directory / "stdout.jsonl").open("x") as stdout,
        (directory / "stderr.txt").open("x") as stderr,
        (directory / "memory.tsv").open("x", buffering=1) as memory,
    ):
        memory.write("time_s\tavailable_kib\n")
        with subprocess.Popen(
            args, stdout=stdout, stderr=stderr, env=environment
        ) as child:
            try:
                while child.poll() is None:
                    tick = time.monotonic()
                    available = available_kib()
                    memory.write(f"{time.time():.3f}\t{available}\n")
                    if available < MIN_AVAILABLE:
                        stderr.write(
                            f"MemAvailable below 1 GiB: {available} KiB\n"
                        )
                        stderr.flush()
                        stop_child(child)
                        return 70
                    time.sleep(max(0, tick + 1 - time.monotonic()))
            finally:
                stop_child(child)
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--runs-root", type=Path)
    args = parser.parse_args()
    label = args.label
    if not re.fullmatch(r"[a-z][a-z0-9-]*", label):
        raise ValueError("invalid run label")
    directory = (args.runs_root or BIN / "runs").resolve() / label
    status = 1
    try:
        request = json.loads((directory / "request.json").read_text())
        status = run_case(
            directory, request, defer_busy=args.runs_root is not None
        )
    finally:
        pending = directory / "exit.pending"
        with pending.open("x") as file:
            file.write(f"{status}\n")
        pending.rename(directory / "exit")
    return status


if __name__ == "__main__":
    sys.exit(main())
