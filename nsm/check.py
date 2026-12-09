"""Every check before a merge, in one command, in parallel.

    python -m nsm.check                    # the whole chain
    python -m nsm.check --fast             # without the capacity, the release and the guess
    python -m nsm.check --scenario kettle_boils,icicle_melts   # these on their own too

Each step is the command one would type, run as a process of its own,
all at once: the validator under four hash seeds and two seeds (the
order of a set follows the hash seed, so each needs a process of its
own), the validator per record kind (`validate.RECORDS`) and per
`--scenario`, the audit, the concept cards (`--audit --draw`), the tests
(explorer, concept cards, docs, release, guess), pyflakes, the closure
audit, twenty defrule records, the generator capacity (`nsm.capacity`),
the release and the questions a reader could answer without the text
(`nsm.guess`). A step that reads what another writes waits for it: the
tests read `docs/`, `datasets/` and the READMEs, the guess reads the
released records. The capacity runs below normal priority: it is the
largest and is waited for by nobody, so the rest go first. It prints no
speed here — under the load of every other step the number means
nothing; `python -m nsm.capacity` alone gives it.

A step prints when it ends: ok or FAIL, seconds, and the lines worth
reading — what `tail` or `grep -c` would show; a failed step prints the
end of its output instead. Then the generated files that differ from
git (`git diff --stat`), and the total. The exit status is 1 if any
step failed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from nsm.validate import RECORDS

REPO = Path(__file__).resolve().parent.parent
HASH_SEEDS = (0, 1, 2, 3)
SEEDS = (0, 1)
DEFRULES = 20
GENERATED = ("datasets", "docs", "README.md")
FAILED_TAIL = 20            # lines of output shown for a failed step


def last(n: int) -> Callable[[str], list[str]]:
    return lambda out: out.splitlines()[-n:]


def counted(word: str, total: int = 0) -> Callable[[str], list[str]]:
    """`grep -c word`, and of how many."""
    def lines(out: str) -> list[str]:
        found = sum(word in line for line in out.splitlines())
        return [f"{found} of {total} {word}" if total else f"{found} {word}"]
    return lines


def lines_with(*marks: str) -> Callable[[str], list[str]]:
    return lambda out: [line for line in out.splitlines() if line.startswith(marks)]


def every(out: str) -> list[str]:
    return out.splitlines()


@dataclass
class Step:
    name: str
    args: list[str]                                  # after `python -m`
    summary: Callable[[str], list[str]] = last(1)    # the lines worth reading
    ok: Callable[[int, str], bool] = lambda code, out: code == 0
    hash_seed: int | None = None
    after: tuple[str, ...] = ()                      # steps that write what it reads
    low: bool = False                                # below normal priority


def steps(fast: bool, scenarios: list[str]) -> list[Step]:
    # the release first: its longest task is one random stream (`defrule`)
    found = [Step("release", ["nsm.release"], every)] if not fast else []
    found += [Step(f"validate --seed {s} (hash {h})", ["nsm.validate", "--seed", str(s)],
                   hash_seed=h) for h in HASH_SEEDS for s in SEEDS]
    found += [Step(f"validate --scenario {name}", ["nsm.validate", "--scenario", name], last(3))
              for name in [*RECORDS, *scenarios]]
    found += [
        Step("audit", ["nsm.audit"], last(4)),
        Step("concepts --audit --draw", ["nsm.concepts", "--audit", "--draw"],
             lambda out: counted("ERROR")(out) + out.splitlines()[:1],
             lambda code, out: code == 0 and "ERROR" not in out),
        Step("pyflakes", ["pyflakes", "nsm", "explorer"], lambda out: out.splitlines() or ["clean"]),
        Step("closure --audit", ["nsm.lexicon.closure", "--audit"],
             ok=lambda code, out: code == 0 and out.startswith("all allowed words have forms")),
        Step("defrule --check", ["nsm.lexicon.defrule", "--check", "--n", str(DEFRULES),
                                 "--seed", "0"], counted("closed", DEFRULES),
             lambda code, out: code == 0 and counted("closed")(out) == [f"{DEFRULES} closed"]),
        Step("unittest", ["unittest", "explorer.test_app", "nsm.concepts.test_concepts",
                          "nsm.test_docs", "nsm.test_release", "nsm.test_guess", "nsm.test_forms",
                          "nsm.test_words", "nsm.test_naming", "nsm.test_grid",
                          "nsm.test_shape", "nsm.test_numbers", "nsm.test_logic", "nsm.test_relation",
                          "nsm.test_sequence",
                          "nsm.test_mind",
                          "nsm.test_predict",
                          "nsm.test_steps",
                          "nsm.test_estimate",
                          "nsm.test_people",
                          "nsm.test_figure",
                          "nsm.test_game",
                          "nsm.test_group",
                          "nsm.test_tasks",
                          "nsm.test_effort",
                          "nsm.test_couple",
                          "nsm.test_motives",
                          "nsm.test_social",
                          "nsm.test_choice",
                          "nsm.test_ethics",
                          "nsm.test_answers",
                          "nsm.test_levels"],
             lines_with("Ran ", "OK", "FAILED"),
             after=("concepts --audit --draw",) + (() if fast else ("release",))),
    ]
    if not fast:
        found += [
            Step("guess", ["nsm.guess"], lambda out: [l for l in out.splitlines()
                                                      if not l.startswith(" ")],
                 after=("release",)),
            Step("capacity", ["nsm.capacity", "--no-speed"], every, low=True),
        ]
    return found


def command(step: Step) -> tuple[list[str], dict]:
    """The command line and how to start it: its hash seed, its priority."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))}
    if step.hash_seed is not None:
        env["PYTHONHASHSEED"] = str(step.hash_seed)
    args, how = [sys.executable, "-m", *step.args], {"env": env}
    if step.low and sys.platform == "win32":
        how["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS   # its workers inherit it
    elif step.low and shutil.which("nice"):
        args = ["nice", "-n", "10", *args]
    return args, how


def report(step: Step, code: int, out: str, seconds: float) -> tuple[bool, str]:
    passed = step.ok(code, out)
    shown = step.summary(out) if passed else out.splitlines()[-FAILED_TAIL:] + [f"exit {code}"]
    head = f"{'ok' if passed else 'FAIL':4} {seconds:6.1f}s  {step.name}"
    if len(shown) == 1:
        return passed, f"{head}: {shown[0]}"
    return passed, "\n".join([head, *(f"{'':14}{line}" for line in shown)])


def run(chosen: list[Step]) -> list[str]:
    """Every step at once, each when the steps it waits for have ended;
    the names of those that failed."""
    ended = {step.name: threading.Event() for step in chosen}
    failed: list[str] = []
    lock = threading.Lock()

    def one(step: Step) -> None:
        for name in step.after:
            ended[name].wait()
        start = time.perf_counter()
        args, how = command(step)
        try:
            done = subprocess.run(args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", **how)
            code, out = done.returncode, done.stdout
        except OSError as error:
            code, out = -1, str(error)
        passed, text = report(step, code, out.strip("\n"), time.perf_counter() - start)
        with lock:
            print(text, flush=True)
            if not passed:
                failed.append(step.name)
        ended[step.name].set()

    threads = [threading.Thread(target=one, args=(step,)) for step in chosen]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return failed


def changed() -> str:
    """The generated files that differ from git, as `git diff --stat` says."""
    try:
        done = subprocess.run(["git", "diff", "--stat", "--", *GENERATED], cwd=REPO,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    except OSError:
        return "generated files: git not found"
    stat = done.stdout.strip("\n")
    return f"generated files changed:\n{stat}" if stat else "generated files: unchanged"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true", help="skip the capacity, the release and the guess")
    ap.add_argument("--scenario", default="",
                    help="comma-separated scenarios to validate on their own as well")
    a = ap.parse_args()

    start = time.perf_counter()
    chosen = steps(a.fast, [s for s in a.scenario.split(",") if s])
    failed = run(chosen)
    print(changed())
    seconds = time.perf_counter() - start
    if failed:
        print(f"FAILED {len(failed)} of {len(chosen)} steps in {seconds:.1f}s: {', '.join(failed)}")
        raise SystemExit(1)
    print(f"all {len(chosen)} steps passed in {seconds:.1f}s")


if __name__ == "__main__":
    main()
