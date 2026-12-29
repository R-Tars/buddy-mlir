#!/usr/bin/env python3
"""Run the remaining replay cases locally on K3 and export completed attempts."""

import argparse
import importlib
import io
import json
import shlex
import shutil
import sys
import tarfile
import time
from datetime import datetime, timedelta
from pathlib import Path

bench = importlib.import_module("benchmark-k3")
runner = importlib.import_module("run-on-k3")
DEFERRED = runner.PREFLIGHT_DEFERRED
MEMORY_STOP = runner.MEMORY_STOP

RETRY_INTERVAL = 300
WAIT_LIMIT = 3 * 60 * 60
INTER_RUN_INTERVAL = 10
CACHED_FILES = (
    "request.json",
    "exit",
    "stdout.jsonl",
    "stderr.txt",
    "memory.tsv",
    "draft.ids",
    "health.txt",
    "supervisor.log",
)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class WaitLimitReached(RuntimeError):
    pass


class Queue:
    def __init__(self, root, *, sleep=time.sleep, clock=time.monotonic):
        self.root = root.resolve()
        self.runs = self.root / "runs"
        self.runner = self.root / "run-on-k3.py"
        self.board = self.root.parent.parent
        self.model_build = None
        self.task_020 = False
        self.task_021 = False
        self.consecutive_memory_stops = 0
        self.benchmark = bench.Benchmark(
            argparse.Namespace(local=True, work=self.runs, inbox=None)
        )
        self.sleep = sleep
        self.clock = clock
        self.status = {
            "state": "running",
            "started_at": now(),
            "ended_at": None,
            "current": None,
            "completed": [],
            "attempts": [],
            "retry_wait_seconds": 0,
        }

    def publish(self):
        pending = self.root / "queue-status.pending"
        pending.write_text(json.dumps(self.status, indent=2) + "\n")
        pending.replace(self.root / "queue-status.json")

    def readable(self):
        self.benchmark.remote(
            f"set -eu; ls -- {shlex.quote(str(self.board))} >/dev/null"
        )

    def wait_to_retry(self):
        remaining = WAIT_LIMIT - self.status["retry_wait_seconds"]
        if remaining <= 0:
            raise WaitLimitReached("preflight wait reached three hours")
        delay = min(RETRY_INTERVAL, remaining)
        current = self.status["current"]
        current["phase"] = "waiting-for-resources"
        current["retry_after"] = (
            datetime.now().astimezone() + timedelta(seconds=delay)
        ).isoformat(timespec="seconds")
        self.publish()
        begin = self.clock()
        self.sleep(delay)
        self.status["retry_wait_seconds"] += self.clock() - begin
        self.publish()
        if self.status["retry_wait_seconds"] >= WAIT_LIMIT:
            raise WaitLimitReached("preflight wait reached three hours")

    def existing_c9(self, request):
        previous = self.root.parent / "runs" / "c-9"
        try:
            if (previous / "exit").read_text().strip() != "0":
                return None
            if json.loads((previous / "request.json").read_text()) != request:
                return None
            result = bench.case_result(previous, request["draft_ids"])
        except (OSError, RuntimeError, ValueError, KeyError):
            return None

        directory = self.runs / "c-9"
        directory.mkdir()
        for name in CACHED_FILES:
            source = previous / name
            if source.is_file():
                shutil.copyfile(source, directory / name)
        return result

    def attempt(self, name, label, request):
        self.readable()
        directory = self.runs / name
        directory.mkdir()
        (directory / "request.json").write_text(
            json.dumps(request, ensure_ascii=False)
        )
        current = {
            "label": label,
            "attempt": name,
            "phase": "running",
            "started_at": now(),
        }
        self.status["current"] = current
        self.publish()
        (directory / "load-before.txt").write_text(
            Path("/proc/loadavg").read_text()
        )
        if request.get("smoke_chat"):
            args = [str(self.board / "chat.sh"), "--queue-run", str(directory)]
            if not request["mtp"]:
                args.append("--plain")
            args.extend(("--", request["prompt"]))
        else:
            args = [
                sys.executable,
                "-B",
                str(self.runner),
                name,
                "--runs-root",
                str(self.runs),
            ]
        command = shlex.join(args)
        logfile = shlex.quote(str(directory / "supervisor.log"))
        output = self.benchmark.remote(
            f"{command} > {logfile} 2>&1; printf '%s\\n' \"$?\""
        )
        process_status = int(output)
        (directory / "load-after.txt").write_text(
            Path("/proc/loadavg").read_text()
        )
        self.status["attempts"].append(
            {
                "case": label,
                "directory": name,
                "started_at": current["started_at"],
                "ended_at": now(),
                "exit_code": process_status,
            }
        )
        self.publish()
        self.readable()
        exit_file = directory / "exit"
        if (
            not exit_file.is_file()
            or int(exit_file.read_text()) != process_status
        ):
            error = (directory / "supervisor.log").read_text(errors="replace")
            raise RuntimeError(
                f"{name}: missing or inconsistent runner exit record\n{error}"
            )
        return directory, process_status

    def run_case(
        self,
        label,
        prompt,
        *,
        steps=448,
        drafts=None,
        sampling=(),
        mtp=False,
        log_drafts=False,
        reasoning="off",
        smoke_chat=False,
    ):
        request = {
            "prompt": prompt["text"],
            "max_tokens": steps,
            "draft_ids": drafts,
            "sampling": list(sampling),
        }
        if self.model_build:
            request.update(
                model_build=self.model_build, mtp=mtp, log_drafts=log_drafts
            )
        if self.task_020:
            request["task"] = "020"
        if self.task_021:
            request.update(
                task="021", reasoning=reasoning, smoke_chat=smoke_chat
            )
        self.status["current"] = {
            "label": label,
            "phase": "preflight",
            "started_at": now(),
        }
        self.publish()
        if label == "c-9":
            reused = self.existing_c9(request)
            if reused is not None:
                self.status["current"].update(attempt=label, phase="validating")
                self.publish()
                return (*reused, "reused")
        if self.status.get("skipped") or any(
            case["source"] == "new" for case in self.status["completed"]
        ):
            self.sleep(INTER_RUN_INTERVAL)
        attempt = 0
        memory_retried = False
        while True:
            name = label if not attempt else f"{label}-retry-{attempt}"
            directory, status = self.attempt(name, label, request)
            if status == 0:
                self.status["current"]["phase"] = "validating"
                self.publish()
                result = bench.case_result(
                    directory,
                    drafts,
                    mtp=mtp,
                    mtp_build=self.model_build == "mtp2",
                    task_020=self.task_020,
                    task_021=self.task_021,
                )
                if log_drafts:
                    bench.check_mtp_log(
                        directory, result[0], result[2], prompt["tokens"]
                    )
                self.consecutive_memory_stops = 0
                return (*result, "new")
            if (self.task_020 or self.task_021) and status == MEMORY_STOP:
                if not memory_retried:
                    self.status["current"]["phase"] = (
                        "waiting-after-memory-stop"
                    )
                    self.publish()
                    self.sleep(60)
                    memory_retried = True
                    attempt += 1
                    continue
                self.status["skipped"].append(
                    {"label": label, "directory": name, "reason": "memory"}
                )
                self.status["current"] = None
                self.consecutive_memory_stops += 1
                self.publish()
                if self.consecutive_memory_stops >= 3:
                    raise RuntimeError(
                        "three consecutive cases stopped on memory"
                    )
                return None
            marker = directory / "deferred.txt"
            stdout = directory / "stdout.jsonl"
            if (
                status != DEFERRED
                or not marker.is_file()
                or (stdout.is_file() and stdout.stat().st_size)
            ):
                errors = "\n".join(
                    (directory / name).read_text(errors="replace")
                    for name in ("stderr.txt", "supervisor.log")
                    if (directory / name).is_file()
                )
                raise RuntimeError(
                    f"{directory.name} exited {status}\n{errors}"
                )
            self.status["current"]["deferred_reason"] = (
                marker.read_text().strip()
            )
            self.wait_to_retry()
            attempt += 1

    def finish_case(self, label, group, prompt, result, *, identical="yes"):
        _, _, row, source = result
        current = self.status["current"]
        self.status["completed"].append(
            {
                "label": label,
                "directory": current["attempt"],
                "source": source,
                "started_at": current["started_at"],
                "ended_at": now(),
                "row": dict(
                    group=group,
                    prompt=prompt["id"],
                    prompt_tokens=prompt["tokens"],
                    identical=identical,
                    **row,
                ),
            }
        )
        self.status["current"] = None
        self.publish()

    def compare(self, label, prompt, result, expected, drafts):
        directory = self.runs / self.status["current"]["attempt"]
        bench.require_match(
            label,
            result[:2],
            expected,
            drafts,
            prompt["tokens"],
            mtp=self.model_build == "mtp2" and result[2]["rounds"] > 0,
            draft_log=directory / "mtp-drafts.csv",
        )

    def sampled_pair(self, prompt, previous=None):
        key = prompt["id"]
        label = f"e-plain-{key}"
        plain = self.run_case(label, prompt, sampling=bench.SAMPLING)
        if previous is not None:
            self.compare(label, prompt, plain, previous, None)
        self.finish_case(
            label,
            "E-plain",
            prompt,
            plain,
            identical="reference" if previous is None else "yes",
        )
        label = f"e-draft-{key}"
        drafts = bench.change_ids(plain[0], key)
        speculative = self.run_case(
            label, prompt, sampling=bench.SAMPLING, drafts=drafts
        )
        self.compare(label, prompt, speculative, plain[:2], drafts)
        self.finish_case(label, "E-draft", prompt, speculative)

    def long_pair(self, candidates):
        for prompt in candidates:
            key = prompt["id"]
            label = f"f-plain-{key}"
            plain = self.run_case(label, prompt, steps=bench.MAX_CONTEXT)
            if plain[1]:
                self.finish_case(
                    label, "F-early-stop", prompt, plain, identical="reference"
                )
                continue
            tail = bench.MAX_CONTEXT - prompt["tokens"]
            if len(plain[0]) - 1 != tail:
                raise RuntimeError(
                    f"{label}: ordinary decode did not fill the context"
                )
            self.finish_case(
                label, "F-plain", prompt, plain, identical="reference"
            )
            label = f"f-draft-{key}"
            drafts = plain[0]
            speculative = self.run_case(
                label, prompt, steps=bench.MAX_CONTEXT, drafts=drafts
            )
            self.compare(label, prompt, speculative, plain[:2], drafts)
            if speculative[2]["plain_steps"] != tail % 3:
                raise RuntimeError(
                    f"{label}: expected ordinary decode for the context tail"
                )
            self.finish_case(label, "F-draft", prompt, speculative)
            return
        raise RuntimeError("no long prompt filled the available context")

    def ids(self, name):
        return [int(token) for token in (self.root / name).read_text().split()]

    def mtp_cases(self, config, prompts):
        self.model_build = "mtp2"
        for key in (9, *[i for i in range(12) if i != 9]):
            prompt = prompts[key]
            ids = self.ids(f"a-{key}.ids")
            expected = ids, ids[-1] in (248044, 248046)
            label = f"p-{key}"
            plain = self.run_case(label, prompt)
            self.compare(label, prompt, plain, expected, None)
            self.finish_case(label, "P", prompt, plain)
            for group, log_drafts in (("M0", True), ("M1", False)):
                label = f"{group.lower()}-{key}"
                result = self.run_case(
                    label, prompt, mtp=True, log_drafts=log_drafts
                )
                self.compare(label, prompt, result, plain[:2], None)
                self.finish_case(label, group, prompt, result)

        for key in (0, 9):
            prompt = prompts[key]
            label = f"e-plain-{key}"
            plain = self.run_case(label, prompt, sampling=bench.SAMPLING)
            self.finish_case(
                label, "E-plain", prompt, plain, identical="reference"
            )
            label = f"e-mtp-{key}"
            result = self.run_case(
                label, prompt, sampling=bench.SAMPLING, mtp=True
            )
            self.compare(label, prompt, result, plain[:2], None)
            self.finish_case(label, "E-mtp", prompt, result)

        prompt = config["long_prompts"][0]
        key = prompt["id"]
        label = f"f-plain-{key}"
        plain = self.run_case(label, prompt, steps=bench.MAX_CONTEXT)
        if (
            plain[1]
            or len(plain[0]) - 1 != bench.MAX_CONTEXT - prompt["tokens"]
        ):
            raise RuntimeError(
                f"{label}: ordinary decode did not fill the context"
            )
        self.finish_case(label, "F-plain", prompt, plain, identical="reference")
        label = f"f-mtp-{key}"
        result = self.run_case(label, prompt, steps=bench.MAX_CONTEXT, mtp=True)
        self.compare(label, prompt, result, plain[:2], None)
        self.finish_case(label, "F-mtp", prompt, result)

    def mtp_complete_cases(self, config):
        self.model_build = "mtp2"
        self.task_020 = True
        self.status["skipped"] = []
        baselines = {}
        for group, prompt, steps in bench.mtp_020_cases(config):
            key = prompt["id"]
            label = f"{group.lower()}-{key}"
            prefix = group.split("-", 1)[0]
            sampled = bench.SAMPLING if prefix == "E" else ()
            mtp = group in {"M", "L", "E-mtp", "F-mtp"}
            result = self.run_case(
                label,
                prompt,
                steps=steps,
                sampling=sampled,
                mtp=mtp,
                log_drafts=group == "L",
            )
            if result is None:
                continue
            if prefix in {"P", "M", "L"}:
                ids = self.ids(f"a-{key}.ids")
                expected = baselines.get(
                    ("P", key), (ids, ids[-1] in (248044, 248046))
                )
                identical = "yes"
            else:
                expected = baselines.get((prefix, key))
                identical = (
                    "reference"
                    if not mtp
                    else ("yes" if expected else "unpaired")
                )
            if expected is not None:
                self.compare(label, prompt, result, expected, None)
            if prefix == "F" and (
                result[1] or len(result[0]) - 1 != steps - prompt["tokens"]
            ):
                raise RuntimeError(f"{label}: decode did not fill the context")
            if group in {"M", "L"} and result[2]["plain_steps"]:
                raise RuntimeError(
                    f"{label}: unexpectedly switched to plain decode"
                )
            if not mtp:
                baselines[(prefix, key)] = result[:2]
            self.finish_case(label, group, prompt, result, identical=identical)

    def replay_cases(self, cfg, prompts):
        prompt = prompts[9]
        expected = self.ids("a-9.ids"), cfg["a9_stopped"]
        for group, drafts in (("C", expected[0]), ("D", self.ids("d-9.ids"))):
            label = f"{group.lower()}-9"
            result = self.run_case(label, prompt, drafts=drafts)
            self.compare(label, prompt, result, expected, drafts)
            row = result[2]
            if group == "D" and (
                row["rounds"] != 32
                or row["accepted_drafts"]
                or not row["plain_steps"]
            ):
                raise RuntimeError(
                    "D/9: did not switch off after 32 incorrect rounds"
                )
            self.finish_case(label, group, prompt, result)
        self.sampled_pair(prompt)
        self.long_pair(cfg["long_prompts"])
        self.sampled_pair(prompts[0], (self.ids("e-0.ids"), cfg["e0_stopped"]))

    def mtp_default_cases(self, config):
        self.model_build = "mtp2"
        self.task_021 = True
        self.status["skipped"] = []
        baselines = {}
        for group, prompt, steps in bench.mtp_021_cases(config):
            key = prompt["id"]
            label = f"{group.lower()}-{key}"
            mtp = group in {"D", "DT", "chat-mtp"}
            smoke = group.startswith("chat-")
            reasoning = "low" if group in {"PT", "DT"} else "off"
            result = self.run_case(
                label,
                prompt,
                steps=steps,
                mtp=mtp,
                reasoning=reasoning,
                smoke_chat=smoke,
            )
            if result is None:
                continue
            expected = baselines.get((key, reasoning))
            if not mtp and not smoke:
                baselines[(key, reasoning)] = result[:2]
            if smoke:
                identical = "smoke"
            elif mtp and expected is not None:
                self.compare(label, prompt, result, expected, None)
                identical = "yes"
            else:
                identical = "unpaired" if mtp else "reference"
            self.finish_case(label, group, prompt, result, identical=identical)

    def run(self):
        self.publish()
        try:
            cfg = json.loads((self.root / "queue.json").read_text())
            prompts = {p["id"]: p for p in cfg["prompts"]}
            if cfg.get("task") == "021":
                self.mtp_default_cases(cfg)
            elif cfg.get("task") == "020":
                self.mtp_complete_cases(cfg)
            elif cfg.get("model_build") == "mtp2":
                self.mtp_cases(cfg, prompts)
            else:
                self.replay_cases(cfg, prompts)
        except WaitLimitReached as error:
            self.status.update(state="gave-up", error=str(error))
        except Exception as error:
            self.status.update(state="failed", error=str(error))
        else:
            self.status["state"] = "done"
        finally:
            self.status["ended_at"] = now()
            self.publish()
        return 0 if self.status["state"] == "done" else 1


def export_results(root, stream):
    snapshot = (root / "queue-status.json").read_bytes()
    status = json.loads(snapshot)
    attempts = {entry["directory"] for entry in status["attempts"]}
    attempts.update(entry["directory"] for entry in status["completed"])
    with tarfile.open(fileobj=stream, mode="w|") as archive:
        item = tarfile.TarInfo("queue-status.json")
        item.size = len(snapshot)
        archive.addfile(item, io.BytesIO(snapshot))
        for attempt in sorted(attempts):
            archive.add(root / "runs" / attempt, arcname=f"runs/{attempt}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--export", action="store_true", help="Stream a snapshot as tar"
    )
    args = parser.parse_args()
    if args.export:
        export_results(args.root, sys.stdout.buffer)
        return 0
    return Queue(args.root).run()


if __name__ == "__main__":
    sys.exit(main())
