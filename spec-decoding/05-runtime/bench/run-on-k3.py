#!/usr/bin/env python3
"""Run one Qwen4 replay case on K3 and sample available memory."""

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
START = r"""
set -eu
cd "$HOME/qwen4"
if pgrep -ax 'buddy-cli|verify_check'; then
  printf '%s\n' 'A model process is already running' >&2
  exit 4
else
  test "$?" -eq 1
fi
./verify-payload.sh >&2
free -m | awk '/^Mem:/ {ok=($2-$7 <= 1536)} END {exit !ok}'
df -PB1 . | awk 'NR==2 {ok=($4 >= 20000000000)} END {exit !ok}'
findmnt -no OPTIONS -T . | awk -F, '{for (i=1; i<=NF; ++i) if ($i=="rw") rw=1} END {exit !rw}'
export TMPDIR="$PWD/tmp" BUDDY_RAX_PAYLOAD_DIR="$PWD/rax_payload"
ulimit -c 0
echo 1000 > /proc/self/oom_score_adj
echo 0 > /proc/set_ai_thread
exec ./bin-013/buddy-cli --model qwen4_moe.rax \
  --model-so "$PWD/bin-012/qwen4_moe_model.so" \
  --runner-so "$PWD/bin-013/qwen4_moe_runner.so" "$@"
"""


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
            raise RuntimeError(
                f"another user's process has a large load: {line.strip()}"
            )


def run_case(directory, request):
    environment = dict(
        os.environ, BUDDY_QWEN4_TIMING="1", BUDDY_QWEN4_REASONING="off"
    )
    draft_ids = request["draft_ids"]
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
        "--prompt",
        request["prompt"],
        "--max-tokens",
        str(request["max_tokens"]),
        "--stream-jsonl",
        "--draft-tokens",
        "0" if draft_ids is None else "2",
        *request["sampling"],
    ]
    with (directory / "health.txt").open("x") as health:
        check_health(health)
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
    label = sys.argv[1]
    if not re.fullmatch(r"[a-z][a-z0-9-]*", label):
        raise ValueError("invalid run label")
    directory = BIN / "runs" / label
    status = 1
    try:
        request = json.loads((directory / "request.json").read_text())
        status = run_case(directory, request)
    finally:
        pending = directory / "exit.pending"
        with pending.open("x") as file:
            file.write(f"{status}\n")
        pending.rename(directory / "exit")
    return status


if __name__ == "__main__":
    sys.exit(main())
