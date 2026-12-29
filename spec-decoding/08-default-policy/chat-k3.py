"""Stream one Qwen4 answer while applying the queue's memory guard."""

import argparse
import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

bench = importlib.import_module("benchmark-k3")
runner = importlib.import_module("run-on-k3")


def forward_text(path, finished):
    with path.open("rb") as stream:
        while True:
            complete = finished.is_set()
            position = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                if complete:
                    return
                stream.seek(position)
                finished.wait(0.05)
                continue
            event = json.loads(line)
            if event["event"] == "token" and not event["stopped"]:
                print(event["text"], end="", flush=True)


def chat(directory, prompt, mtp, *, queue=False):
    request = {
        "prompt": prompt,
        "max_tokens": 448,
        "draft_ids": None,
        "sampling": [],
        "model_build": "mtp2",
        "mtp": mtp,
        "log_drafts": False,
        "task": "021",
        "reasoning": "off",
        "smoke_chat": queue,
    }
    if (
        queue
        and json.loads((directory / "request.json").read_text()) != request
    ):
        raise ValueError("chat invocation differs from the queued request")

    path = directory / "stdout.jsonl"
    finished = Event()
    status = 1

    def output():
        while not path.is_file():
            if finished.wait(0.05) and not path.is_file():
                return
        forward_text(path, finished)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            reader = executor.submit(output)
            try:
                status = runner.run_case(directory, request, defer_busy=queue)
            finally:
                finished.set()
            reader.result()
        if status:
            stderr = directory / "stderr.txt"
            if stderr.is_file():
                print(
                    stderr.read_text(errors="replace"), end="", file=sys.stderr
                )
            print(f"Qwen4 exited with status {status}", file=sys.stderr)
            return status
        _, _, stats = bench.case_result(
            directory, None, mtp=mtp, mtp_build=True, task_021=True
        )
        per_round = (
            stats["tokens_per_round"] if mtp and stats["rounds"] else "n/a"
        )
        print(
            f"\n[Qwen4] output_tokens={stats['output_tokens']} "
            f"decode_tok_s={stats['decode_tok_s']} "
            f"tokens_per_round={per_round}",
            flush=True,
        )
        return status
    except BaseException:
        status = 1
        raise
    finally:
        if queue:
            runner.record_exit(directory, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plain", action="store_true", help="use plain decoding"
    )
    parser.add_argument("--queue-run", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("prompt")
    args = parser.parse_args()
    model_dir = runner.QWEN / "bin-021"
    if args.queue_run:
        directory = args.queue_run.resolve(strict=True)
        if directory.parent != (model_dir / "queue/runs").resolve(strict=True):
            parser.error("the smoke run directory must be inside the 021 queue")
        return chat(directory, args.prompt, not args.plain, queue=True)
    with TemporaryDirectory(dir=model_dir, prefix="chat-") as directory:
        return chat(Path(directory), args.prompt, not args.plain)


if __name__ == "__main__":
    sys.exit(main())
