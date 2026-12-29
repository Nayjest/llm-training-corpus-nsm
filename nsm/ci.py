"""The checks CI runs on every pull request: the quick part of `nsm.check`.

    python -m nsm.ci                 # all of them
    python -m nsm.ci --shard 1/2     # the first of two halves, as a CI job runs it
    python -m nsm.ci --since main    # focus on documentation and bench-only changes

Every test module, found as `python -m unittest` finds it, each a
process of its own but those that read the same records (`TOGETHER`),
which build them once in one; the audit; the concept cards (`--audit --draw`);
pyflakes; the closure audit; and twenty defrule records. As many run at
once as there are processors, the longest first; only the tests that
read the concept cards (`READERS`) wait for them to be drawn. Each step
passes or fails as in `nsm.check` and prints the same line. What takes
minutes is left to `nsm.check` and to the Full check workflow: the
validator, the release, the guess and the capacity.

The shards share the steps out by how long each takes (`SECONDS`), every
step in exactly one of them. A step not listed there, a new test module
too, still runs: it only counts as a short one, so a stale number costs
time and never a check.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

from nsm.check import REPO, Step, command, lines_with, modules, report, steps
from nsm.diff import part

DRAW = "concepts --audit --draw"
# the tests that read what the cards' step draws in docs/
READERS = ("nsm.concepts.test_concepts", "nsm.test_docs", "explorer.test_coverage")
# Share the two prefix checks. The full translation suite runs independently.
TOGETHER = ("nsm.test_edges", "nsm.test_names")
# Only these generator tests may start before the language folders arrive.
# New tests wait by default, even if they need no entry in SECONDS.
EARLY = {"nsm.test_translate", "nsm.test_levels", "nsm.test_episode", "nsm.test_language",
         "nsm.test_conversation", "nsm.test_forms", "nsm.test_people", "nsm.test_mind",
         "nsm.test_symbolic", "nsm.test_names", "nsm.test_edges", "nsm.test_relation",
         "nsm.test_propername", "nsm.test_estimate", "nsm.test_meaning", "nsm.test_logic"}
# Approximate seconds with four workers, from the last three PRs (#456–458)
# and the local speedup for prefix checks. Other steps count as SHORT.
SECONDS = {
    f"unittest {' '.join(TOGETHER)}": 98, "unittest nsm.test_translate": 81,
    "unittest explorer.test_app": 76, "unittest nsm.test_levels": 67,
    "unittest nsm.test_people": 44, "unittest nsm.test_language": 37,
    "unittest nsm.test_mind": 37, "unittest nsm.test_episode": 34,
    "unittest nsm.test_conversation": 34, "unittest nsm.test_symbolic": 29,
    "unittest nsm.test_chat": 25, "unittest nsm.test_relation": 25, DRAW: 22,
    "unittest nsm.concepts.test_concepts": 21, "unittest nsm.test_meaning": 16,
    "unittest nsm.test_forms": 15, "audit": 15, "unittest nsm.test_estimate": 14,
    "unittest nsm.test_propername": 13, "unittest nsm.test_docs": 12,
    "unittest nsm.test_game": 12, "unittest nsm.test_spelling": 9,
    "unittest nsm.test_known": 9, "unittest nsm.test_typos": 8,
}
SHORT = 4


def seconds(step: Step) -> int:
    return SECONDS.get(step.name, SHORT)


def chosen() -> list[Step]:
    """Every step, the cards first, then the longest first."""
    found = [step for step in steps(True, []) if not step.name.startswith(("validate", "unittest"))]
    alone = [(name,) for name in modules() if name not in TOGETHER]
    found += [Step(f"unittest {' '.join(names)}", ["unittest", *names], lines_with("Ran ", "OK", "FAILED"),
                   after=(DRAW,) if set(names) & set(READERS) else ())
              for names in [TOGETHER, *alone]]
    return sorted(found, key=lambda step: (step.name != DRAW, -seconds(step), step.name))


def for_changes(paths: list[str]) -> list[Step]:
    """Keep the full suite for generated files, code and any unfamiliar path."""
    def focused(path: str) -> bool:
        if path.startswith("bench/") or path in ("LICENSE", "LICENSE-DATA"):
            return True
        if path == "docs/concepts.md":
            return False
        return path.endswith(".md") and ("/" not in path or path.startswith("docs/"))

    if paths and all(map(focused, paths)):
        # Check examples and links, including links into bench/. Nothing rewrites the cards.
        found = [Step(f"unittest {name}", ["unittest", name])
                 for name in ("nsm.test_docs", "explorer.test_coverage")]
    else:
        found = chosen()
    if any(path.startswith("bench/") for path in paths):
        found += [Step("bench cases", ["bench.run", "--check"]),
                  Step("unittest bench.test_run", ["unittest", "bench.test_run"]),
                  Step("pyflakes bench", ["pyflakes", "bench"])]
    return found


def changed(base: str) -> list[str]:
    # A rename out of the generator must still count as a deletion there.
    paths = subprocess.check_output(["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"],
                                    cwd=REPO)
    return [os.fsdecode(p) for p in paths.split(b"\0") if p]


def shard(found: list[Step], i: int, n: int) -> list[Step]:
    """The steps of shard `i` of `n`, counted from 1: the longest first,
    each to the shard with the least so far. The cards and the tests that
    read them go together."""
    together = [step for step in found if step.name == DRAW or DRAW in step.after]
    units = ([together] if together else []) + [[step] for step in found if step not in together]
    units.sort(key=lambda unit: -sum(map(seconds, unit)))
    shards: list[list[Step]] = [[] for _ in range(n)]
    for unit in units:
        min(shards, key=lambda s: sum(map(seconds, s))).extend(unit)
    return [step for step in found if step in shards[i - 1]]


def one(step: Step) -> bool:
    start = time.perf_counter()
    args, how = command(step)
    try:
        done = subprocess.run(args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", **how)
        code, out = done.returncode, done.stdout
    except OSError as error:
        code, out = -1, str(error)
    passed, text = report(step, code, out.strip("\n"), time.perf_counter() - start)
    print(text, flush=True)
    return passed


def independent(step: Step) -> bool:
    """Only generator tests can start before the published splits arrive."""
    return step.args[:1] == ["unittest"] and len(step.args) > 1 and EARLY.issuperset(step.args[1:])


def fetch_datasets() -> None:
    start = time.perf_counter()
    subprocess.run(["git", "sparse-checkout", "add", "/datasets/*/"], cwd=REPO, check=True)
    print(f"Fetched datasets in {time.perf_counter() - start:.1f}s", flush=True)


def run(found: list[Step], workers: int, *, sparse: bool = False) -> list[str]:
    """The steps in order, `workers` at a time, a step that waits for
    another only once that one has ended; the names of those that failed."""
    waiting, running, failed = list(found), {}, []
    ended: set[str] = set()
    with ThreadPoolExecutor(workers + int(sparse)) as pool:
        checkout = pool.submit(fetch_datasets) if sparse else None
        while waiting or running or checkout:
            ready = [s for s in waiting if ended.issuperset(s.after) and (not checkout or independent(s))]
            for step in ready[:workers - len(running)]:
                waiting.remove(step)
                future: Future[bool] = pool.submit(one, step)
                running[future] = step
            pending = list(running)
            if checkout:
                pending.append(checkout)
            if not pending:
                raise ValueError(f"wait for steps that are not here: {[s.name for s in waiting]}")
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                if future is checkout:
                    checkout.result()  # A failed checkout must never look like an empty release.
                    checkout = None
                    continue
                step = running.pop(future)
                ended.add(step.name)
                if not future.result():
                    failed.append(step.name)
    return failed


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", metavar="COMMIT", help="select PR checks by the files changed against COMMIT")
    ap.add_argument("--fetch-datasets", action="store_true",
                    help="expand the CI sparse checkout while generator tests run")
    ap.add_argument("--shard", type=part, default=(1, 1), metavar="I/N",
                    help="only the steps of shard I of N, counted from 1")
    a = ap.parse_args()

    start = time.perf_counter()
    selected = for_changes(changed(a.since)) if a.since else chosen()
    found = shard(selected, *a.shard)
    if not found:
        print("All selected checks are in other shards.")
        return
    failed = run(found, os.cpu_count() or 1, sparse=a.fetch_datasets)
    took = time.perf_counter() - start
    if failed:
        print(f"FAILED {len(failed)} of {len(found)} steps in {took:.1f}s: {', '.join(failed)}")
        raise SystemExit(1)
    print(f"all {len(found)} steps passed in {took:.1f}s")


if __name__ == "__main__":
    main()
