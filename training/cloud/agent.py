"""What runs on a rented machine: train its queue, say how it goes, and stop the machine in the end.

    python -m training.cloud.agent        # started by the machine's onstart, or by the launcher over ssh

It reads /workspace/queue.json (the runs and the limits the launcher
sent) and keeps /workspace/status.json, which the launcher reads: the
state of each run, the last training row and evaluation of the one
going on, and a heartbeat. Every run is started with `--resume`, so a
machine that was paused, or a new machine given the files of a lost
one, goes on from the last saved step. A command run is its own
command, run by bash in the code's folder, where `python` is the
Python that has torch; it resumes only as far as the command itself
skips what its results folder already holds. Only the standard library is
used here (and training.common, which uses no more), as the image has it;
training itself needs the pip packages.

When all runs have ended, the agent waits `linger_minutes` for the
launcher to take the results (it leaves /workspace/pulled), then stops
the machine itself; it also stops it after `max_hours`, whatever is
going on. A stopped machine keeps its disk, and costs only that.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from training.common import run_names            # the standard library alone, like this file

WORK = Path("/workspace")
CODE = WORK / "nsm"
QUEUE = WORK / "queue.json"
STATUS = WORK / "status.json"
PULLED = WORK / "pulled"
FIRST = WORK / "first_start"           # when the machine first ran the agent: max_hours counts from it
PID = WORK / "agent.pid"
LOGS = CODE / "training" / "checkpoints" / "_cloud_logs"
RUNS = CODE / "training" / "runs"
PIP_DONE = WORK / "pip.done"
BIN = WORK / "bin"                     # `python` for command runs: the Python that has torch


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def alone() -> bool:
    """True when no other agent is alive on this machine; this one is then recorded."""
    try:
        other = int(PID.read_text())
        if other != os.getpid():
            os.kill(other, 0)
            return False
    except (OSError, ValueError):
        pass
    PID.write_text(str(os.getpid()))
    return True


def container_env(name: str) -> str | None:
    """A variable vast.ai gave the container: an ssh session may not have it, PID 1 does."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        for item in Path("/proc/1/environ").read_bytes().split(b"\0"):
            key, _, value = item.decode(errors="replace").partition("=")
            if key == name:
                return value
    except OSError:
        pass
    return None


def stop_machine(reason: str) -> None:
    """Stop this instance with its own key: the disk stays, the GPU is let go."""
    log(f"stopping the machine: {reason}")
    instance, key = container_env("CONTAINER_ID"), container_env("CONTAINER_API_KEY")
    if not instance or not key:
        log("no CONTAINER_ID or CONTAINER_API_KEY: cannot stop myself")
        return
    request = urllib.request.Request(
        f"https://console.vast.ai/api/v0/instances/{instance}/", method="PUT",
        data=json.dumps({"state": "stopped"}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=30).read()
    except OSError as e:
        log(f"stop failed: {e}")


def log(text: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}", flush=True)


def tail_rows(path: Path, size: int = 200_000) -> list[dict]:
    """The last rows of a metrics.jsonl, read from its end."""
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - size))
            lines = f.read().decode(errors="replace").splitlines()[1:]
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def last_line(path: Path, size: int = 4000) -> str | None:
    """The last line of a log that is not empty, read from its end."""
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - size))
            lines = f.read().decode(errors="replace").replace("\r", "\n").splitlines()
    except OSError:
        return None
    lines = [line.strip() for line in lines if line.strip()]
    return lines[-1][-200:] if lines else None


def command_progress(run: dict, since: float | None) -> dict:
    """Where a command run is: the files in its results folder (those written here since it
    began are `new`), and the last line of its log."""
    out = {}
    if run.get("results"):
        folder = CODE / run["results"]
        files = [p for p in folder.rglob("*") if p.is_file()] if folder.is_dir() else []
        out["files"] = len(files)
        out["new"] = sum(1 for p in files if since and p.stat().st_mtime >= since)
    line = last_line(LOGS / f"{run['key']}.log")
    if line:
        out["line"] = line
    return out


def python_bin() -> Path:
    """A folder whose `python` and `python3` start this Python, the one that has torch:
    put first on a command run's PATH, `python -m ...` in its command runs with it. They
    are scripts, not links: a link to a venv's python would not find the venv's packages."""
    BIN.mkdir(parents=True, exist_ok=True)
    script = f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n'
    for name in ("python", "python3"):
        path = BIN / name
        if os.path.islink(path):
            path.unlink()
        if not path.exists() or path.read_text(encoding="utf-8") != script:
            path.write_text(script, encoding="utf-8", newline="\n")
        path.chmod(0o755)
    return BIN


def command_of(run: dict, queue: dict) -> tuple[list[str], dict]:
    """What starts a run, and what its environment adds to the agent's: `training.train`
    for a config run, the run's own command in bash for a command run. Both run in the
    code's folder with it on PYTHONPATH."""
    env = {"PYTHONPATH": str(CODE), "PYTHONIOENCODING": "utf-8"}
    if run.get("command"):
        env["PYTHONUNBUFFERED"] = "1"
        return ["bash", "-c", run["command"]], env
    command = [sys.executable, "-u", "-m", "training.train", run["config"], "--seed", str(run["seed"]),
               "--resume", "--save-minutes", str(queue["save_minutes"])]
    if run.get("no_books"):
        command.append("--no-books")
    if run.get("no_contrast"):
        command.append("--no-contrast")
    if run.get("legacy_qwen3"):
        command.append("--legacy-qwen3")
    if run.get("legacy_vg2"):
        command.append("--legacy-vg2")
    if run.get("legacy_vg21"):
        command.append("--legacy-vg2.1")
    if run.get("legacy_vg81"):
        command.append("--legacy-vg8.1")
    if run.get("legacy_vg8"):
        command.append("--legacy-vg8")
    if run.get("legacy_vg7"):
        command.append("--legacy-vg7")
    if run.get("legacy_vg61"):
        command.append("--legacy-vg6.1")
    if run.get("legacy_vg6"):
        command.append("--legacy-vg6")
    if run.get("legacy_vg51"):
        command.append("--legacy-vg5.1")
    if run.get("legacy_vg5"):
        command.append("--legacy-vg5")
    if run.get("legacy_vg41"):
        command.append("--legacy-vg4.1")
    if run.get("legacy_vg4"):
        command.append("--legacy-vg4")
    if run.get("legacy_vg31"):
        command.append("--legacy-vg3.1")
    if run.get("legacy_vg3"):
        command.append("--legacy-vg3")
    if run.get("tag"):
        command += ["--tag", run["tag"]]
    if run.get("backend"):
        command += ["--backend", run["backend"]]
    if "instruction_rate" in run:
        command += ["--instruction-rate", str(run["instruction_rate"])]
    if "book_min_passes" in run:
        command += ["--book-min-passes", str(run["book_min_passes"])]
    if run.get("epochs"):
        command += ["--epochs", str(run["epochs"])]
    if run.get("smoke"):
        command += ["--smoke"]
    if run.get("bench"):
        command += ["--bench"]
    return command, env


def progress(run: dict, since: float | None = None) -> dict:
    """Where a run is: its folder, steps, and its last training row and evaluation."""
    if run.get("command"):
        return command_progress(run, since)
    root = RUNS / "_smoke" if run["smoke"] else RUNS
    # training.train --resume goes on with a run begun under its config's old name (renamed.tsv)
    found = sorted((p for name in run_names(run["name"], run["config"])
                    for p in root.glob(f"*_{name}_d*_s{run['seed']}/run.json")),
                   key=lambda p: p.stat().st_mtime)
    if not found:
        return {}
    info = read_json(found[-1], {})
    rows = tail_rows(found[-1].parent / "metrics.jsonl")
    train = [r for r in rows if r.get("kind") == "train"]
    evals = [r for r in rows if r.get("kind") == "eval"]
    out = {"run_id": info.get("id"), "steps": info.get("steps"), "run_status": info.get("status"),
           "parameters": (info.get("parameters") or {}).get("total"),
           "epochs": (info.get("config") or {}).get("train", {}).get("epochs")}
    if train:
        out["train"] = {k: train[-1].get(k) for k in
                        ("step", "epoch", "loss", "lr", "tokens_per_second", "seconds", "memory_gb", "phase")}
        out["loss_curve"] = [[r["step"], round(r["loss"], 4)] for r in train[-200:]]
    if evals:
        e = evals[-1]
        out["eval"] = {"epoch": e.get("epoch"), "step": e.get("step"),
                       "valid_bpc": (e.get("valid/mean") or {}).get("bpc"),
                       "valid_accuracy": (e.get("valid/mean") or {}).get("accuracy"),
                       "probe_accuracy": (e.get("probe/mean") or {}).get("accuracy")}
    return out


def main() -> None:
    if not alone():
        return
    queue = read_json(QUEUE)
    if not queue:
        log("no queue.json yet")
        return
    if not FIRST.exists():
        FIRST.write_text(str(time.time()))
    first = float(FIRST.read_text())
    status = read_json(STATUS, {}) or {}
    runs = status.setdefault("runs", {})
    for run in queue["runs"]:
        runs.setdefault(run["key"], {"state": "queued", "attempts": 0})
    status.update({"machine": queue["machine"], "agent_started": time.time(), "state": "starting"})
    LOGS.mkdir(parents=True, exist_ok=True)

    times = status.setdefault("times", {})   # when each step of the start ended: the launcher reports them

    def beat(state: str | None = None) -> None:
        if state:
            status["state"] = state
        for name in ("container_up", "pip_start", "pip_done"):
            path = WORK / name.replace("_", ".")
            if name not in times and path.exists():
                try:
                    times[name] = float(path.read_text().strip())
                except ValueError:
                    pass
        status["heartbeat"] = time.time()
        status["hours"] = round((time.time() - first) / 3600, 3)
        write_json(STATUS, status)

    def out_of_time() -> bool:
        return time.time() - first > queue["max_hours"] * 3600

    beat("installing")
    while not PIP_DONE.exists():                  # onstart installs the pip packages
        if (WORK / "pip.failed").exists():
            beat("pip failed")
            return
        if out_of_time():
            stop_machine("max_hours")
            return
        time.sleep(3)
        beat()

    for run in queue["runs"]:
        entry = runs[run["key"]]
        while entry["state"] not in ("done", "failed"):
            if out_of_time():
                beat("out of time")
                stop_machine("max_hours")
                return
            if progress(run).get("run_status") == "done":   # ended before the last status was kept
                entry.update({"state": "done", "ended": time.time()})
                break
            entry["state"] = "running"
            entry["started"] = entry.get("started") or time.time()
            times.setdefault("training", time.time())
            beat("training")
            command, extra = command_of(run, queue)
            own = bool(run.get("command"))        # a command run is a shell and what it starts: a group
            log(f"{run['key']}: {run['command'] if own else ' '.join(command[3:])}")
            env = {**os.environ, **extra}
            if own:
                env["PATH"] = f"{python_bin()}:{env.get('PATH', '')}"
            with (LOGS / f"{run['key']}.log").open("a", encoding="utf-8") as out:
                proc = subprocess.Popen(command, cwd=CODE, env=env, stdout=out, stderr=subprocess.STDOUT,
                                        start_new_session=own)
                if own:
                    times.setdefault("first_step", time.time())   # nothing to watch for: it has begun
                while proc.poll() is None:
                    entry.update(progress(run, entry["started"]))
                    if "train" in entry and entry.get("run_status") == "running":
                        times.setdefault("first_step", time.time())
                    beat()
                    if out_of_time():
                        if own:
                            os.killpg(proc.pid, signal.SIGTERM)
                            try:
                                proc.wait(60)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid, signal.SIGKILL)
                                proc.wait()
                        else:
                            proc.send_signal(signal.SIGTERM)   # last.pt is at most save_minutes old
                            proc.wait(60)
                        break
                    time.sleep(5 if "first_step" not in times else 15)
            entry.update(progress(run, entry["started"]))
            if proc.returncode == 0:
                entry.update({"state": "done", "ended": time.time()})
                log(f"{run['key']}: done")
                beat()
                continue
            entry["attempts"] += 1                  # a machine paused mid-run is not a failure: it never gets here
            if entry["attempts"] >= 3:
                entry.update({"state": "failed", "ended": time.time(), "code": proc.returncode})
            else:
                entry["state"] = "retrying"
            log(f"{run['key']}: exit {proc.returncode}, {entry['state']}")
            beat()

    beat("finished")
    ended = time.time()
    while not PULLED.exists():
        if time.time() - ended > queue["linger_minutes"] * 60 or out_of_time():
            beat("stopping")
            stop_machine("finished and not emptied in time")
            return
        time.sleep(15)
        beat()
    beat("emptied")


if __name__ == "__main__":
    main()
