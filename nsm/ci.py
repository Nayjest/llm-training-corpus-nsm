"""The checks CI runs on every pull request: the quick part of `nsm.check`.

    python -m nsm.ci

Every test module, found as `python -m unittest` finds it, each a
process of its own; the audit; the concept cards (`--audit --draw`);
pyflakes; the closure audit; and twenty defrule records. As many run at
once as there are processors, the tests after the concept cards they
read. Each step passes or fails as in `nsm.check` and prints the same
line. What takes minutes is left to `nsm.check` and to the Full check
workflow: the validator, the release, the guess and the capacity.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from nsm.check import REPO, Step, command, lines_with, report, steps

PACKAGES = ("nsm", "explorer")


def modules() -> list[str]:
    """The test modules of the packages, by name."""
    return sorted(".".join(path.relative_to(REPO).with_suffix("").parts)
                  for package in PACKAGES for path in (REPO / package).rglob("test_*.py"))


def chosen() -> tuple[list[Step], list[Step]]:
    """The steps in two waves: the tests read what the first wave draws."""
    first = [step for step in steps(True, []) if not step.name.startswith(("validate", "unittest"))]
    tests = [Step(f"unittest {name}", ["unittest", name], lines_with("Ran ", "OK", "FAILED"))
             for name in modules()]
    return first, tests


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


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    start = time.perf_counter()
    failed: list[str] = []
    waves = chosen()
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        for wave in waves:
            failed += [step.name for step, passed in zip(wave, pool.map(one, wave)) if not passed]
    total, seconds = sum(map(len, waves)), time.perf_counter() - start
    if failed:
        print(f"FAILED {len(failed)} of {total} steps in {seconds:.1f}s: {', '.join(failed)}")
        raise SystemExit(1)
    print(f"all {total} steps passed in {seconds:.1f}s")


if __name__ == "__main__":
    main()
