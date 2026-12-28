"""What a change does to the output: a fixed sample of every record kind,
here and at another commit.

    python -m nsm.diff                      # this checkout against origin/main
    python -m nsm.diff HEAD~1 --lang en     # against the last commit, English only
    python -m nsm.diff main --out diff      # and write both samples and their diff to diff/
    python -m nsm.diff --shard 1/2          # half of the languages, as a CI job runs it

The sample is what `python -m nsm --lang L --each 10 --seed 0 --print`
prints under PYTHONHASHSEED=0: ten records of every kind, every story
scenario among them, the same on every run and every machine. It is made
in this checkout, uncommitted changes included, and in the other
commit's `nsm/`, taken out with `git archive` into a temporary
directory. Then, per language, the kinds whose records changed, appeared
or went.

A change that should leave the output alone, a refactor, can show it in
seconds instead of a release: the exit status is 0 when every sample is
the same, 1 when one differs and 2 when one fails. CI runs it on every
pull request and puts what it prints on the run's page. A sample is not
the release, though: a form that none of its records uses can change
unseen, and `python -m nsm.release` with `git diff datasets/` stays the
whole test.
"""

from __future__ import annotations

import argparse
import difflib
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EACH = 10
SEED = 0


def sample(root: Path, lang: str, each: int) -> str | None:
    """What `python -m nsm --print` gives in the tree at `root`; None if it fails."""
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(root)}
    done = subprocess.run([sys.executable, "-m", "nsm", "--lang", lang, "--each", str(each),
                           "--seed", str(SEED), "--print"],
                          cwd=root, env=env, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        print(f"{lang} at {root}: exit {done.returncode}", *done.stderr.splitlines()[-10:],
              sep="\n    ", file=sys.stderr)
        return None
    return done.stdout


def records(text: str, lang: str) -> dict[str, list[str]]:
    """The records of a sample by kind, in order. A record starts with the
    line `— kind, lang`; a line of dialogue may start with a dash too, so
    the language must follow."""
    head = re.compile(rf"^— ([^,\s]+), {re.escape(lang)}(?:   \[outside layer: .*\])?$")
    kinds: dict[str, list[list[str]]] = {}
    current: list[str] = []
    for line in text.splitlines():
        found = head.match(line)
        if found:
            current = [line]
            kinds.setdefault(found.group(1), []).append(current)
        else:
            current.append(line)
    return {kind: ["\n".join(lines).rstrip("\n") for lines in texts] for kind, texts in kinds.items()}


def compare(base: dict[str, list[str]], here: dict[str, list[str]]) -> dict[str, list[str]]:
    """The kinds that are new, gone or changed. The stories share one
    random stream, so a new scenario changes the stories after it too."""
    found: dict[str, list[str]] = {"new": [], "gone": [], "changed": []}
    for kind in sorted(base.keys() | here.keys()):
        if kind not in base:
            found["new"].append(kind)
        elif kind not in here:
            found["gone"].append(kind)
        elif base[kind] != here[kind]:
            found["changed"].append(kind)
    return found


def part(text: str) -> tuple[int, int]:
    """"1/2" as (1, 2)."""
    i, _, n = text.partition("/")
    if not (i.isdecimal() and n.isdecimal() and 1 <= int(i) <= int(n)):
        raise argparse.ArgumentTypeError(f"{text!r} is not a shard: 1/2 is the first of two")
    return int(i), int(n)


def commit(ref: str) -> str:
    done = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                          cwd=REPO, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"no such commit: {ref}")
    return done.stdout.strip()


def extract(sha: str, into: Path) -> None:
    """The commit's `nsm/` into a directory: all that `python -m nsm` reads."""
    done = subprocess.run(["git", "archive", "--format=tar", sha, "nsm"], cwd=REPO,
                          capture_output=True)
    if done.returncode:
        raise SystemExit(done.stderr.decode("utf-8", "replace"))
    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(into, filter="data")
        else:                                                     # before 3.10.12
            tar.extractall(into)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base", nargs="?", default="origin/main", help="the commit to compare with")
    ap.add_argument("--lang", default="", help="comma-separated; every language by default")
    ap.add_argument("--shard", type=part, default=(1, 1), metavar="I/N",
                    help="only the languages of shard I of N, counted from 1")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, metavar="N",
                    help="maximum concurrent sample processes (default: CPU count)")
    ap.add_argument("--each", type=int, default=EACH, metavar="K", help="records of every kind")
    ap.add_argument("--out", type=Path, help="write both samples and their diff here")
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("--workers must be positive")

    from nsm.core.realize import Language
    langs = a.lang.split(",") if a.lang else Language.available()
    langs = langs[a.shard[0] - 1::a.shard[1]]
    sha = commit(a.base)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        there = Path(tmp)
        extract(sha, there)
        # a language the base has no folder for is new: told here only
        new = {lang for lang in langs if not (there / "nsm" / "langs" / lang).is_dir()}
        jobs = [(root, lang) for lang in langs for root in (there, REPO)
                if not (root is there and lang in new)]
        with ThreadPoolExecutor(a.workers) as pool:
            made = list(pool.map(lambda job: sample(job[0], job[1], a.each), jobs))
    samples = {(root is REPO, lang): text for (root, lang), text in zip(jobs, made)}
    samples.update({(False, lang): None for lang in new})

    print(f"against {a.base} ({sha[:9]}), {a.each} records of every kind, "
          f"seed {SEED}, in {time.perf_counter() - start:.0f}s:")
    differ = failed = False
    for lang in langs:
        base, here = samples[False, lang], samples[True, lang]
        if lang in new and here is not None:
            kinds = records(here, lang)
            print(f"{lang}: new, {len(kinds)} kinds, {sum(map(len, kinds.values()))} records")
            differ = True
            if a.out:
                a.out.mkdir(parents=True, exist_ok=True)
                (a.out / f"here-{lang}.txt").write_text(here, encoding="utf-8", newline="\n")
            continue
        if base is None or here is None:
            print(f"{lang}: fails {'here' if here is None else 'at the base'}")
            failed = True
            continue
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            for name, text in (("base", base), ("here", here)):
                (a.out / f"{name}-{lang}.txt").write_text(text, encoding="utf-8", newline="\n")
        kinds = records(here, lang)
        if base == here:
            print(f"{lang}: the same, {len(kinds)} kinds, {sum(map(len, kinds.values()))} records")
            continue
        differ = True
        found = compare(records(base, lang), kinds)
        print(f"{lang}: {sum(map(len, found.values()))} of {len(kinds)} kinds differ")
        for how, names in found.items():
            if names:
                print(textwrap.fill(", ".join(names), 100, initial_indent=f"  {how} ({len(names)}): ",
                                    subsequent_indent="    "))
        if a.out:
            diff = difflib.unified_diff(base.splitlines(keepends=True), here.splitlines(keepends=True),
                                        f"base/{lang}", f"here/{lang}")
            (a.out / f"{lang}.diff").write_text("".join(diff), encoding="utf-8", newline="\n")
    if failed:
        raise SystemExit(2)
    print("the output differs" if differ else "the output is the same")
    raise SystemExit(1 if differ else 0)


if __name__ == "__main__":
    main()
