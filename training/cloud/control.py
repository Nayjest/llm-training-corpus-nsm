"""The launcher's loop: rent machines, send them the code, watch them, take the results home, let them go.

A launch is training/checkpoints/_cloud/<launch>/ (git-ignored, as the
weights are): launch.json holds its state, so `watch` can stop and be
started again at any time, logs/ the machines' logs and known_hosts their
ssh host keys. Each machine
goes through

    renting -> booting -> training -> finished -> done
                  ^          |
                  +----------+   paused longer than outbid_minutes, or lost:
                                 its runs go on on a new machine

and a run's files come home as soon as it is done: training/runs/<run>/
and training/checkpoints/<run>/{final,best}, where a run trained here
puts them too. Every `pull_minutes` the last.pt of a running run is
copied home as well, so a machine that is lost costs at most that much
work: the next one is given the copy and resumes from it.

A run's id names its recipe, not its code, so another run may have it
(training/README.md#run-ids). `up` refuses a launch whose ids are taken
(`taken`), and nothing comes home into folders that hold another run
(`common.clash`): such a run's files go to the launch's collided/ instead,
and only this launch's own copies are given to a new machine.
"""

from __future__ import annotations

import datetime as dt
import json
import shlex
import subprocess
import threading
import time
import tomllib
import traceback
from pathlib import Path

from training import common
from training.cloud import config as cloud_config
from training.cloud.ship import REMOTE, Ssh, endpoints, package
from training.cloud.vast import Vast, VastError
from training.common import CHECKPOINTS, REPO, RUNS

HOME = CHECKPOINTS / "_cloud"
BAD_HOSTS = HOME / "bad_hosts.json"   # hosts that failed to start a machine: skipped by every launch for a day
TICK = 20                         # seconds between looks at the machines
FAST_TICK = 5                     # while a machine is starting: every second of its start counts
PY = "export PATH=/usr/local/bin:/opt/conda/bin:$PATH;"
PAUSED = {"stopped", "exited", "offline", "unknown", "frozen"}
ORPHAN_MINUTES = 30               # a machine given no code by then destroys itself: its launcher is gone
COLLIDED = "collided"             # in a launch's folder: the runs whose id at home holds another run
RUNS_IN, CHECKPOINTS_IN = RUNS.relative_to(REPO), CHECKPOINTS.relative_to(REPO)


def bad_hosts() -> dict:
    """The hosts to skip, by vast.ai machine id, with why and until when."""
    try:
        found = common.read_json(BAD_HOSTS)
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in found.items() if v["until"] > time.time()}


def mark_bad_host(machine_id: int | None, why: str) -> None:
    if machine_id is None:
        return
    found = bad_hosts()
    found[str(machine_id)] = {"until": time.time() + 86400, "why": why}
    HOME.mkdir(parents=True, exist_ok=True)
    common.write_json(BAD_HOSTS, found)


def planned_ids(runs: list[dict]) -> list[tuple[dict, str]]:
    """The ids the config runs of a launch will have, with their runs: today's by this
    computer's clock and by UTC (a machine's), on the datasets this checkout sends."""
    version = common.stats()["version"]
    dates = sorted({dt.date.today().isoformat(), dt.datetime.now(dt.timezone.utc).date().isoformat()})
    return [(run, common.run_id(run["name"], version, run["seed"], date))
            for run in runs if not run.get("command") for date in dates]


def place(run: dict, run_id: str) -> str:
    """A run id with its folder: a smoke run's is under _smoke/, apart from a run of its id."""
    return f"_smoke/{run_id}" if run.get("smoke") else run_id


def git_lines(*args: str) -> list[str]:
    try:
        done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    except OSError:
        return []
    return done.stdout.splitlines() if done.returncode == 0 else []


def worktrees() -> list[Path]:
    """The repository's other checkouts: their runs meet this one's on main."""
    paths = [Path(line[len("worktree "):]) for line in git_lines("worktree", "list", "--porcelain")
             if line.startswith("worktree ")]
    return [p for p in paths if p.is_dir() and p.resolve() != REPO.resolve()]


def on_main() -> set[str]:
    """The run ids origin/main has, as of the last fetch: its runs/ folders and index.jsonl."""
    ids = {Path(line).name for line in git_lines("ls-tree", "-d", "--name-only", "origin/main", f"{RUNS_IN.as_posix()}/")}
    for line in git_lines("show", f"origin/main:{RUNS_IN.as_posix()}/index.jsonl"):
        try:
            ids.add(json.loads(line)["id"])
        except (ValueError, KeyError):
            pass
    return ids


def held_on_main(run_id: str) -> tuple[str, str]:
    """What origin/main holds under a run id it has, as `common.held` says it."""
    text = "\n".join(git_lines("show", f"origin/main:{RUNS_IN.as_posix()}/{run_id}/run.json"))
    try:
        return f"{RUNS_IN.as_posix()}/{run_id}", f"holds a run ({common.about(json.loads(text))})"
    except ValueError:
        return f"{RUNS_IN.as_posix()}/index.jsonl", "lists a run of this id"


def listed(places: list[str]) -> str:
    """Where a thing was found, in a few words: this checkout and origin/main by name, two
    other checkouts by path, more by count."""
    named = [p for p in places if p in ("this checkout", "origin/main")]
    others = [p for p in places if p not in named]
    if len(others) > 2:
        others = [f"{len(others)} other checkouts (one is {others[0]})"]
    return ", ".join(named + others)


def launched(home: Path) -> dict[str, str]:
    """The run ids (as `place` gives them) of the launches still running in a checkout's
    launch folder, with the launch: those they planned (`ids`) and those their machines began."""
    found = {}
    for path in home.glob("*/launch.json"):
        try:
            s = common.read_json(path)
        except (OSError, ValueError):
            continue
        if s.get("state") != "running":
            continue
        began = [place(run, e["run_id"]) for m in s.get("machines", []) for run in m.get("queue", [])
                 if (e := m.get("runs", {}).get(run.get("key"), {})).get("run_id")]
        for run_id in [*s.get("ids", []), *began]:
            found[run_id] = s.get("name", path.parent.name)
    return found


def taken(runs: list[dict]) -> list[str]:
    """Why the ids this launch's runs would have are not free, an id and what holds it, then
    a line for each thing found and where: a run's folders or a line of index.jsonl in this
    checkout, in another checkout of the repository or on origin/main, or a launch still
    running that trains a run of the id. Smoke runs meet only this checkout's."""
    places = [(REPO, RUNS, CHECKPOINTS, HOME)] + [
        (w, w / RUNS_IN, w / CHECKPOINTS_IN, w / CHECKPOINTS_IN / "_cloud") for w in worktrees()]
    running = [(root, launched(home)) for root, _, _, home in places]
    main = None
    out = []
    for run, run_id in planned_ids(runs):
        sub = "_smoke" if run["smoke"] else ""
        found: dict[tuple[str, str], list[str]] = {}      # (path in a checkout, what) -> where
        for root, runs_dir, ckpt, _ in places[:1] if sub else places:
            hit = common.held(runs_dir / sub / run_id, ckpt / sub / run_id,
                              index=None if sub else runs_dir / "index.jsonl")
            if hit:
                where = "this checkout" if root == REPO else root.as_posix()
                found.setdefault((hit[0].relative_to(root).as_posix(), hit[1]), []).append(where)
        if not sub:
            main = on_main() if main is None else main
            if run_id in main:
                found.setdefault(held_on_main(run_id), []).append("origin/main")
        for root, ids in running[:1] if sub else running:
            if place(run, run_id) in ids:
                where = "this checkout" if root == REPO else root.as_posix()
                found.setdefault(("", f"launch {ids[place(run, run_id)]} is training a run of this id"),
                                 []).append(where)
        if found:
            out.append(f"{run_id} ({run['key']}):")
            out += [f"  {(path + ' ') if path else ''}{what}: {listed(where)}" for (path, what), where in found.items()]
    return out


def languages(runs: list[dict]) -> set[str]:
    """The dataset languages the runs train on: only their files are sent."""
    langs: set[str] = set()
    for run in runs:
        if run.get("command"):
            langs |= set(run.get("languages") or [])
            continue
        langs |= set(tomllib.loads((REPO / run["config"]).read_text(encoding="utf-8"))["data"]["languages"])
    return langs


# The Python that has PyTorch: images put it in different places (vast.ai's own in /venv/main).
FIND_PYTHON = ("for p in /venv/main/bin/python /opt/conda/bin/python /usr/bin/python3 python3 python; do "
               "$p -c 'import torch' 2>/dev/null && { command -v $p > /workspace/python || echo $p > /workspace/python; "
               "break; }; done; PYBIN=$(cat /workspace/python)")


def onstart(pip: list[str]) -> str:
    """The machine's start script: it runs on every start, so it does each thing once."""
    packages = " ".join(shlex.quote(p) for p in pip)
    # With no packages, pip install fails ("You must give at least one requirement"): skip it.
    install = ("$PYBIN -m pip freeze 2>/dev/null | grep -i '^torch==' > /tmp/pins.txt; "
               f"PIP_BREAK_SYSTEM_PACKAGES=1 $PYBIN -m pip install -q --no-cache-dir -c /tmp/pins.txt {packages} "
               "> pip.log 2>&1 && date +%s.%N > pip.done || touch pip.failed; fi") if pip else \
        "date +%s.%N > pip.done; fi"
    return "\n".join([
        "#!/bin/bash",
        PY,
        "mkdir -p /workspace && [ -f /workspace/container.up ] || date +%s.%N > /workspace/container.up",
        FIND_PYTHON,
        "env | grep -E '^(CONTAINER_|VAST_)' >> /etc/environment",
        "mkdir -p /workspace && cd /workspace",
        # PyTorch is the image's: pinned to it, pip can never replace it (and spend minutes on a wheel).
        # The image's Python is the system's (PEP 668); the container is ours alone, so install into it.
        "if [ ! -f pip.done ]; then rm -f pip.failed; date +%s.%N > pip.start; " + install,
        "if [ -f queue.json ] && [ -f nsm/training/cloud/agent.py ]; then cd nsm && PYTHONPATH=/workspace/nsm "
        "nohup $PYBIN -u -m training.cloud.agent >> /workspace/agent.log 2>&1 < /dev/null & fi",
        ORPHAN_WATCH,
    ])


# A machine rented by a launcher that died before sending the code would cost money with
# nothing to stop it: it destroys itself, with its own key, if no queue.json came in time.
_DESTROY_SELF = ("import json, urllib.request as u; "
                 "e = dict(x.split('=', 1) for x in open('/proc/1/environ').read().split(chr(0)) if '=' in x); "
                 "u.urlopen(u.Request('https://console.vast.ai/api/v0/instances/' + e['CONTAINER_ID'] + '/', "
                 "method='DELETE', headers={'Authorization': 'Bearer ' + e['CONTAINER_API_KEY']}), timeout=30)")
ORPHAN_WATCH = (f"if [ ! -f /workspace/queue.json ]; then (sleep {ORPHAN_MINUTES * 60}; "
                f"[ -f /workspace/queue.json ] || $PYBIN -c \"{_DESTROY_SELF}\") "
                ">> /workspace/orphan.log 2>&1 < /dev/null & fi")


# The redirections are the whole background job's: with them on python alone, the shell
# around it keeps ssh's pipes open and the ssh command never returns.
START_AGENT = (f"{PY} PYBIN=$(cat /workspace/python 2>/dev/null || echo python); "
               f"(cd {REMOTE} && PYTHONPATH={REMOTE} exec setsid nohup $PYBIN -u -m training.cloud.agent) "
               ">> /workspace/agent.log 2>&1 < /dev/null &")


class Launch:
    def __init__(self, folder: Path, vast: Vast):
        self.folder, self.vast = folder, vast
        self.path = folder / "launch.json"
        self.state = common.read_json(self.path)
        self.cfg = self.state["config"]
        self.lock = threading.Lock()
        self.renting = threading.Lock()   # one machine rents at a time: two must not pick the same host
        self.balance_checked = 0.0
        self.packing: threading.Thread | None = None
        self.steps: dict[str, threading.Thread] = {}   # each machine's step under way, by its name

    # creating and finding launches

    @classmethod
    def create(cls, cfg: dict, source: Path, vast: Vast) -> "Launch":
        name = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        folder = HOME / name
        folder.mkdir(parents=True)
        queues = cloud_config.share(cfg["runs"], cfg["machines"])
        state = {
            "name": name, "source": source.as_posix(), "created": time.time(), "config": cfg,
            "ids": sorted({place(r, i) for r, i in planned_ids(cfg["runs"])}),   # for `taken` of later launches
            "state": "running", "cost": 0.0, "balance_start": vast.balance(), "balance": None,
            "machines": [{"name": f"m{i + 1}", "queue": q, "state": "renting", "instance": None,
                          "instances": [], "runs": {}, "events": [], "cost": 0.0}
                         for i, q in enumerate(queues)],
        }
        common.write_json(folder / "launch.json", state)
        launch = cls(folder, vast)
        launch.packing = threading.Thread(target=package,
                                          args=(languages(cfg["runs"]), folder / "code.tar.gz", cfg["runs"]),
                                          daemon=True)
        launch.packing.start()            # made while the first machine is rented and starts
        return launch

    @staticmethod
    def latest() -> Path | None:
        found = sorted(p.parent for p in HOME.glob("*/launch.json"))
        return found[-1] if found else None

    def save(self) -> None:
        with self.lock:
            for _ in range(20):
                try:
                    common.write_json(self.path, self.state)
                    return
                except RuntimeError:                   # a machine's step changed the state as it was written
                    time.sleep(0.05)

    def event(self, machine: dict, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        print(f"{stamp} {machine['name']}: {text}", flush=True)
        machine["events"] = [*machine["events"][-49:], f"{stamp} {text}"]

    # the loop

    def watch(self, once: bool = False, until=None) -> None:
        """Look at the machines every few seconds until the launch ends (or `once`, or `until()`).
        Each machine's step runs on its own: one taking its results home for half an hour keeps
        neither the other machines nor the check of the budget waiting."""
        last = time.time()
        while True:
            try:
                instances = {i["id"]: i for i in self.vast.instances()}
            except VastError as e:
                print(f"vast.ai: {e}", flush=True)
                instances = None
            now = time.time()
            if instances is not None:
                self.bill(instances, now - last)
                last = now
                self.start_steps(instances)
                if once:
                    self.wait_steps()
                if self.state["cost"] >= self.cfg["budget"] and self.state["state"] == "running":
                    self.state["state"] = "over budget"
                    print(f"the budget of ${self.cfg['budget']} is spent: emptying and destroying", flush=True)
                if all(m["state"] in ("done", "failed") for m in self.state["machines"]):
                    self.wait_steps()
                    if self.state["state"] == "running":
                        self.state["state"] = "done"
                    self.save()
                    print(f"launch {self.state['name']}: {self.state['state']}, "
                          f"about ${self.state['cost']:.2f}", flush=True)
                    for m in self.state["machines"]:
                        if m["instance"] and self.state["state"] != "stopped by hand":   # see transfer_failed
                            print(f"{m['name']}: instance {m['instance']} is kept, stopped, with results not "
                                  f"taken home: python -m training.cloud down destroys it", flush=True)
                    return
                if now - self.balance_checked > 300:
                    try:
                        self.state["balance"] = self.vast.balance()
                    except VastError:
                        pass
                    self.balance_checked = now
            if once or (until and until()):
                self.wait_steps()                  # what they found is saved before the watch ends
                self.save()
                return
            self.save()
            starting = any(m["state"] in ("renting", "booting") or
                           (m["instances"] and "start" not in m["instances"][-1])
                           for m in self.state["machines"] if m["state"] not in ("done", "failed"))
            time.sleep(FAST_TICK if starting else TICK)

    def bill(self, instances: dict, seconds: float) -> None:
        """What the machines cost since the last look: their price for the time they ran."""
        for m in self.state["machines"]:
            inst = instances.get(m["instance"])
            if inst and inst.get("actual_status") == "running":
                rec = m["instances"][-1]
                price = rec["price"]
                m["cost"] += price * seconds / 3600
                rec["cost"] = rec.get("cost", 0.0) + price * seconds / 3600
        self.state["cost"] = round(sum(m["cost"] for m in self.state["machines"]), 4)

    def start_steps(self, instances: dict) -> None:
        """A step for each machine at work whose last one has ended; one still under way goes on.
        The threads are daemons: a watch stopped by hand does not wait for a transfer, which the
        next watch makes again."""
        for m in self.state["machines"]:
            if m["state"] in ("done", "failed") or (m["name"] in self.steps and self.steps[m["name"]].is_alive()):
                continue
            self.steps[m["name"]] = threading.Thread(target=self.step, args=(m, instances),
                                                     name=f"step-{m['name']}", daemon=True)
            self.steps[m["name"]].start()

    def wait_steps(self) -> None:
        for thread in list(self.steps.values()):
            thread.join()

    def step(self, m: dict, instances: dict) -> None:
        try:
            self._step(m, instances)
        except Exception as e:                     # one machine's trouble must not stop the others
            self.event(m, f"error: {e}")
            m["error"] = traceback.format_exc()[-2000:]

    def _step(self, m: dict, instances: dict) -> None:
        over = self.state["state"] != "running"
        inst = instances.get(m["instance"]) if m["instance"] else None
        if m["instance"] and inst is None:
            if time.time() - m["instances"][-1]["rented"] < 180:
                return                             # a new instance may not be listed yet
            self.event(m, f"instance {m['instance']} is gone")
            self.vast.destroy(m["instance"])       # in case it is only unlisted: never pay for a lost one
            self.lost(m)
            inst = None
        if over and inst is None:
            m["state"] = "done" if all(self.pulled(m, r) for r in m["queue"]) else "failed"
            return
        if inst is None:
            if not self.left(m):
                m["state"] = "done"
                return
            self.rent(m)
            return
        status = inst.get("actual_status")
        m["actual_status"] = status
        m["status_msg"] = (inst.get("status_msg") or "")[:200]
        now = time.time()
        if status in PAUSED:
            if m["state"] == "finished" or (m.get("agent") or {}).get("state") in ("stopping", "finished"):
                if not m.get("restart_asked"):     # the agent stopped it: start it to empty it
                    self.event(m, "stopped with results on it: starting it again to take them")
                    self.vast.set_state(m["instance"], "running")
                    m["restart_asked"] = now
                return
            m.setdefault("paused_since", now)
            if not m["instances"][-1].get("shipped"):
                self.event(m, f"paused before it began ({status}): another machine")
                self.drop(m, bad=True)             # nothing on it to wait for
                return
            if over or now - m["paused_since"] > self.cfg["outbid_minutes"] * 60:
                self.event(m, f"paused for {(now - m['paused_since']) / 60:.0f} min: moving on")
                self.drop(m)
            return
        m.pop("paused_since", None)
        if status == "running":
            m["instances"][-1].setdefault("running", now)
        if status != "running":
            m["state"] = "booting"
            if now - m["instances"][-1]["rented"] > self.cfg["boot_minutes"] * 60 \
                    and not m["instances"][-1].get("shipped"):
                self.event(m, f"not running after {self.cfg['boot_minutes']} min ({status}): another machine")
                self.drop(m, bad=True, host=True)
            return
        where = endpoints(inst, first=m["instances"][-1].get("via"))
        ssh = Ssh(where, self.cfg["ssh_key"], self.folder / "known_hosts",
                  say=lambda text: self.event(m, text)) if where else None
        if ssh is None or not ssh.ok():
            if now - m["instances"][-1]["rented"] > self.cfg["boot_minutes"] * 60 \
                    and not m["instances"][-1].get("shipped"):
                self.event(m, "no ssh: another machine")
                self.drop(m, bad=True, host=True)
            return
        rec = m["instances"][-1]
        rec.setdefault("ssh", now)
        if not rec.get("shipped"):
            self.ship(m, ssh)
            return
        agent = self.read_status(m, ssh)
        if (agent or {}).get("state") == "pip failed":
            # the packages, not the host: every other machine would fail the same way
            self.event(m, "pip install failed: see logs/pip.log; fix `pip` in the yml")
            self.fetch_logs(m, ssh)
            self.drop(m)
            m["state"] = "failed"
            return
        if agent is None or now - agent.get("heartbeat", 0) > 120:
            if (agent or {}).get("state") not in ("emptied", "stopping", "finished"):
                self.event(m, "the agent is not running: starting it")
                ssh.run(START_AGENT)
                return
        m["state"] = "training" if agent.get("state") != "finished" else "finished"
        times = agent.get("times") or {}
        # said once the first step is seen, or once a run ends before it was (a short smoke run)
        ended = any(e.get("state") in ("done", "failed") for e in agent.get("runs", {}).values())
        if (times.get("first_step") or ended) and "start" not in rec:
            rec["first_step"] = times.get("first_step")
            t0 = rec["rented"]
            parts = [("container", times.get("container_up")), ("running", rec.get("running")),
                     ("ssh", rec.get("ssh")), ("code sent", rec.get("shipped")),
                     ("pip done", times.get("pip_done")), ("training", times.get("training")),
                     ("first step", times.get("first_step"))]
            rec["start"] = {k: round(v - t0) for k, v in parts if v}
            self.event(m, "start: " + ", ".join(f"{k} +{v - t0:.0f} s" for k, v in parts if v))
        idle = over or agent.get("state") in ("finished", "stopping", "emptied")
        try:
            for run in m["queue"]:
                entry = agent["runs"].get(run["key"], {})
                if entry.get("state") in ("done", "failed") and not self.pulled(m, run):
                    self.pull_run(m, ssh, run, entry)
            if over or now - rec.get("pulled_at", rec["rented"]) > self.cfg["pull_minutes"] * 60:
                rec["pulled_at"] = now             # a failed copy too: tried again in pull_minutes, not at every look
                self.pull_progress(m, ssh)
            if idle:
                self.fetch_logs(m, ssh)
                ssh.run("touch /workspace/pulled")
        except (OSError, subprocess.TimeoutExpired) as e:
            self.transfer_failed(m, e, idle)
            return
        finally:
            if ssh.routes[0] != where[0]:          # a fetch found the other way better: it stays first
                rec["via"] = f"{ssh.host}:{ssh.port}"
        rec.pop("failing", None)
        if idle:
            self.event(m, "emptied: destroying the machine")
            self.vast.destroy(m["instance"])
            self.lost(m)
            if not self.left(m):
                m["state"] = "done"
            elif over:
                m["state"] = "failed"          # its unfinished runs' last.pt are at home: --resume goes on

    # renting and letting go

    def all_shipped(self) -> bool:
        """Every machine still at work has its code, so it can finish and stop on its own."""
        return all(m["state"] in ("done", "failed") or (m["instances"] and m["instances"][-1].get("shipped"))
                   for m in self.state["machines"])

    def left(self, m: dict) -> list[dict]:
        """The machine's runs that have not come home yet."""
        return [r for r in m["queue"] if not self.pulled(m, r)]

    def pulled(self, m: dict, run: dict) -> bool:
        return m["runs"].get(run["key"], {}).get("pulled", False)

    def rent(self, m: dict) -> None:
        with self.renting:
            self._rent(m)

    def _rent(self, m: dict) -> None:
        cfg = self.cfg
        if self.state["cost"] >= cfg["budget"]:
            return
        bad = set(self.state.setdefault("bad_offers", []))
        skip_hosts = set(bad_hosts())
        offers = [o for o in self.vast.offers(cloud_config.filters(cfg), cfg["interruptible"], cfg["offer"]["disk"])
                  if str(o.get("machine_id")) not in skip_hosts]
        # one machine per host where possible: GPUs of one host share its link, and its image pull
        busy = {str(x["instances"][-1].get("machine_id")) for x in self.state["machines"]
                if x is not m and x["instance"] and x["instances"]}
        spread = [o for o in offers if str(o.get("machine_id")) not in busy]
        ranked = cloud_config.choose(spread, cfg, skip=bad) or cloud_config.choose(offers, cfg, skip=bad)
        if not ranked:
            if not m.get("no_offer_said"):
                self.event(m, f"no offer within ${cfg['max_price']}/h of {list(cfg['gpus'])}: waiting")
                m["no_offer_said"] = True
            return
        m.pop("no_offer_said", None)
        for price, offer in ranked[:5]:
            # ssh_direct: the machine's own port 22 too, faster than vast.ai's proxy (`endpoints`)
            body = {"image": cfg["image"], "disk": cfg["offer"]["disk"], "runtype": "ssh_direct",
                    "label": f"nsm-{self.state['name']}-{m['name']}", "onstart": onstart(cfg["pip"]),
                    "cancel_unavail": True}
            if cfg["interruptible"]:
                body["price"] = price
            try:
                instance = self.vast.create(offer["id"], body)
            except VastError as e:
                if "insufficient_credit" in str(e):    # the account, not the offer: keep the offer
                    if not m.get("no_credit_said"):
                        self.event(m, "the vast.ai account has no credit: renting waits until there is some")
                        m["no_credit_said"] = True
                    return
                self.event(m, f"offer {offer['id']} not rented: {str(e)[:120]}")
                bad.add(offer["id"])
                continue
            m["instance"] = instance
            m["state"] = "booting"
            m["instances"].append({"id": instance, "offer": offer["id"], "machine_id": offer.get("machine_id"),
                                   "gpu": offer.get("gpu_name"),
                                   "price": price, "where": offer.get("geolocation"),
                                   "reliability": offer.get("reliability2"), "rented": time.time(),
                                   "cpu_cores": offer.get("cpu_cores_effective"),
                                   "inet_down": offer.get("inet_down")})
            self.event(m, f"rented {offer.get('gpu_name')} at ${price:.3f}/h "
                          f"({offer.get('geolocation')}), instance {instance}")
            m.pop("no_credit_said", None)
            break
        self.state["bad_offers"] = sorted(bad)

    def drop(self, m: dict, bad: bool = False, host: bool = False) -> None:
        """Destroy the machine; its runs go on, from the last copies at home, on the next one.
        `bad`: its offer is not tried again in this launch. `host`: the host failed to start
        it, and every launch skips the host for a day."""
        if bad and m["instances"]:
            self.state.setdefault("bad_offers", []).append(m["instances"][-1]["offer"])
        if host and m["instances"]:
            mark_bad_host(m["instances"][-1].get("machine_id"), m["events"][-1] if m["events"] else "")
        if m["instance"]:
            self.vast.destroy(m["instance"])
        self.lost(m)

    def lost(self, m: dict) -> None:
        if m["instances"]:
            m["instances"][-1]["ended"] = time.time()
        m["instance"] = None
        m["state"] = "renting"
        m.pop("agent", None)
        m.pop("restart_asked", None)
        m.pop("paused_since", None)

    # sending and taking files

    def ship(self, m: dict, ssh: Ssh) -> None:
        """The code, the queue, and the files of runs another machine began."""
        started = time.time()
        rec = m["instances"][-1]
        if self.packing is not None:
            self.packing.join()
        if not (self.folder / "code.tar.gz").exists():     # a watch started again: make it now
            package(languages(self.cfg["runs"]), self.folder / "code.tar.gz", self.cfg["runs"])
        runs = self.left(m)
        queue = {"machine": m["name"], "runs": runs, "max_hours": self.cfg["max_hours"],
                 "save_minutes": self.cfg["save_minutes"], "linger_minutes": self.cfg["linger_minutes"]}
        ssh.send_tar(self.folder / "code.tar.gz")
        carried = self.carry(m, runs)
        if carried:
            ssh.send_tar(carried)
            self.event(m, f"sent the saved state of {len(self.carried(m, runs))} run(s)")
        ssh.run("cat > /workspace/queue.json", data=json.dumps(queue).encode())
        ssh.run(START_AGENT)
        rec["shipped"] = time.time()
        m["state"] = "training"
        self.event(m, f"code sent in {time.time() - started:.0f} s, "
                      f"{time.time() - rec['rented']:.0f} s after renting; training {len(runs)} run(s)")

    def carried(self, m: dict, runs: list[dict]) -> list[tuple[dict, list[Path]]]:
        """The runs another machine began, with their files at home that the next one is given:
        a config run's folder, last.pt and best/; a command run's results folder."""
        found = []
        for run in runs:
            entry = m["runs"].get(run["key"], {})
            if run.get("command"):
                folder = REPO / run["results"] if run.get("results") else None
                if folder and entry.get("started") and folder.is_dir():
                    found.append((run, [folder]))
                continue
            run_id = entry.get("run_id")
            if not run_id:
                continue
            root = self.home(m, run)
            runs_dir, ckpt = self.run_dirs(run, run_id, root)
            # Only this launch's own copy: what was at home before it is another run's (F44).
            ours = entry.get("collided") or (entry.get("run_started") and
                                             self.started_at(runs_dir) == entry["run_started"])
            if ours and (ckpt / "last.pt").exists():
                found.append((run, [runs_dir, *(ckpt / p for p in ("last.pt", "best") if (ckpt / p).exists())]))
        return found

    def carry(self, m: dict, runs: list[dict]) -> Path | None:
        import tarfile
        found = self.carried(m, runs)
        if not found:
            return None
        out = self.folder / f"carry-{m['name']}.tar.gz"
        with tarfile.open(out, "w:gz", compresslevel=1) as tar:
            for run, paths in found:
                root = self.home(m, run)
                for path in paths:
                    tar.add(path, arcname=path.relative_to(root).as_posix())
        return out

    @staticmethod
    def run_dirs(run: dict, run_id: str, root: Path | None = None) -> tuple[Path, Path]:
        """A run's folder and its checkpoints' folder, where training.train puts them, under
        the repository or another `root` (a launch's collided/)."""
        sub = "_smoke" if run["smoke"] else ""
        root = REPO if root is None else root
        return root / RUNS_IN / sub / run_id, root / CHECKPOINTS_IN / sub / run_id

    def home(self, m: dict, run: dict) -> Path:
        """Where a run's files come home: the repository, or the launch's collided/ once its
        id there was found to hold another run (`check_home`)."""
        return self.folder / COLLIDED if m["runs"].get(run["key"], {}).get("collided") else REPO

    @staticmethod
    def started_at(runs_dir: Path) -> str | None:
        try:
            return common.read_json(runs_dir / "run.json").get("started")
        except (OSError, ValueError):
            return None

    def check_home(self, m: dict, ssh: Ssh, run: dict, run_id: str) -> Path:
        """Where the files of a config run may come home, looked at before every copy: the
        repository while its runs/<id> and checkpoints/<id> there are empty or hold this run
        (the same start, decoder and config as the run.json on the machine), the launch's
        collided/ from the first look that finds another run there, said once. On 2026-12-28 a
        launch copied a Value-Gated run into the folders of a Qwen3 run of the same id."""
        entry = m["runs"].setdefault(run["key"], {})
        if entry.get("collided"):
            return self.folder / COLLIDED
        runs_dir, ckpt = self.run_dirs(run, run_id)
        there = None
        if (runs_dir / "run.json").exists():              # this run's, or another's: the machine's says
            sub = "_smoke/" if run["smoke"] else ""
            try:
                there = json.loads(ssh.run(f"cat {REMOTE}/{RUNS_IN.as_posix()}/{sub}{run_id}/run.json"))
            except ValueError as e:                        # being written: the next look reads it
                raise OSError(f"{run_id}/run.json on the machine: {e}") from e
        why = common.clash(runs_dir, ckpt, there, index=None if run["smoke"] else RUNS / "index.jsonl")
        if not why:
            return REPO
        entry["collided"] = why
        self.event(m, f"{run['key']}: {why}. Its files go to {common.shown(self.folder / COLLIDED)}/ "
                      f"instead; a tag in the yml gives a run an id of its own ({common.RUN_IDS})")
        return self.folder / COLLIDED

    def came_home(self, m: dict, run: dict, run_id: str, root: Path) -> None:
        """Note the start of the run that is now at home: a new machine is given only its files."""
        if root == REPO:
            started = self.started_at(self.run_dirs(run, run_id)[0])
            if started:
                m["runs"].setdefault(run["key"], {})["run_started"] = started

    def read_status(self, m: dict, ssh: Ssh) -> dict | None:
        try:
            agent = json.loads(ssh.run("cat /workspace/status.json 2>/dev/null || echo null"))
        except (OSError, ValueError):
            return m.get("agent")
        if agent:
            m["agent"] = agent
            for key, entry in agent.get("runs", {}).items():
                mine = m["runs"].setdefault(key, {})
                mine.update({k: v for k, v in entry.items()})
        return agent

    def run_paths(self, run: dict, run_id: str, parts: tuple[str, ...]) -> list[str]:
        runs_dir, ckpt = self.run_dirs(run, run_id)
        return [runs_dir.relative_to(REPO).as_posix(), *((ckpt / p).relative_to(REPO).as_posix() for p in parts)]

    def pull_run(self, m: dict, ssh: Ssh, run: dict, entry: dict) -> None:
        """A run that ended: its folder and its final and best weights, and its line of runs/index.jsonl;
        a command run's results folder."""
        run_id = entry.get("run_id")
        if run.get("command"):
            if run.get("results"):
                started = time.time()
                n = ssh.fetch([run["results"]], REPO)
                self.event(m, f"{run['key']} {entry['state']}: {run['results']} taken home "
                              f"({n / 2**20:.1f} MB in {time.time() - started:.0f} s)")
            else:
                self.event(m, f"{run['key']} {entry['state']}: its log is in logs/")
        elif run_id:
            started = time.time()
            root = self.check_home(m, ssh, run, run_id)
            n = ssh.fetch(self.run_paths(run, run_id, ("final", "best")), root)
            self.came_home(m, run, run_id, root)
            self.merge_index(ssh, run_id, root)
            where = "taken home" if root == REPO else f"taken to {common.shown(root)}/, not home"
            self.event(m, f"{run['key']} {entry['state']}: {run_id} {where} "
                          f"({n / 2**20:.0f} MB in {time.time() - started:.0f} s)")
        else:
            self.event(m, f"{run['key']} {entry['state']} before it began: see logs/")
        self.fetch_logs(m, ssh)
        m["runs"].setdefault(run["key"], {})["pulled"] = True

    def pull_progress(self, m: dict, ssh: Ssh) -> None:
        """The running runs' folders and last.pt, for the next machine should this one be lost;
        the results folders of the command runs that have begun."""
        paths: dict[Path, list[str]] = {}         # by where they go: home, or the launch's collided/
        came: list[tuple[dict, str, Path]] = []
        for run in self.left(m):
            entry = m["runs"].get(run["key"], {})
            if run.get("command"):
                if run.get("results") and entry.get("started") and run["results"] not in paths.get(REPO, []):
                    paths.setdefault(REPO, []).append(run["results"])
                continue
            run_id = entry.get("run_id")
            if run_id:
                root = self.check_home(m, ssh, run, run_id)
                paths.setdefault(root, []).extend(self.run_paths(run, run_id, ("last.pt", "best")))
                came.append((run, run_id, root))
        for root, some in paths.items():
            n = ssh.fetch(some, root)
            where = "home" if root == REPO else f"to {common.shown(root)}/"
            self.event(m, f"saved state copied {where} ({n / 2**20:.0f} MB)")
        for run, run_id, root in came:
            self.came_home(m, run, run_id, root)

    def fetch_logs(self, m: dict, ssh: Ssh) -> None:
        logs = self.folder / "logs" / m["name"]
        ssh.fetch(["."], logs, base=f"{REMOTE}/training/checkpoints/_cloud_logs")
        ssh.fetch(["agent.log", "pip.log", "status.json"], logs, base="/workspace")

    def transfer_failed(self, m: dict, error: Exception, idle: bool) -> None:
        """A transfer failed every way: said, with how long transfers have failed. A machine with
        nothing left to train is given up once they have failed for `linger_minutes`, as its agent
        would: it is stopped with the results on its disk, costing only the storage, and kept for
        `down` to destroy, so a launch never pays for a machine it cannot empty."""
        rec = m["instances"][-1]
        now = time.time()
        minutes = (now - rec.setdefault("failing", now)) / 60
        why = f"no answer in {error.timeout:.0f} s" if isinstance(error, subprocess.TimeoutExpired) else str(error)
        self.event(m, f"transfer failed, {minutes:.0f} min of failures so far: {why[-240:]}")
        if idle and minutes >= self.cfg["linger_minutes"]:
            self.vast.set_state(m["instance"], "stopped")
            m["state"] = "failed"
            self.event(m, f"results not taken home in {minutes:.0f} min: instance {m['instance']} is stopped "
                          f"with them on its disk; python -m training.cloud down destroys it")

    def merge_index(self, ssh: Ssh, run_id: str, root: Path | None = None) -> None:
        text = ssh.run(f"cat {REMOTE}/training/runs/index.jsonl 2>/dev/null || true")
        index = RUNS / "index.jsonl" if root in (None, REPO) else root / RUNS_IN / "index.jsonl"
        index.parent.mkdir(parents=True, exist_ok=True)
        have = {json.loads(l)["id"] for l in index.read_text(encoding="utf-8").splitlines() if l} \
            if index.exists() else set()
        for line in text.splitlines():
            if line.strip() and json.loads(line)["id"] == run_id and run_id not in have:
                with index.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(line.strip() + "\n")

    # stopping by hand

    def down(self) -> None:
        """Take what can be taken, then destroy every machine of the launch."""
        self.state["state"] = "stopped by hand"
        self.watch(once=True)
        for m in self.state["machines"]:
            if m["instance"]:
                self.vast.destroy(m["instance"])
                self.event(m, f"instance {m['instance']} destroyed")
                self.lost(m)
            m["state"] = "done" if not self.left(m) else "failed"
        self.save()
