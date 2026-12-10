"""The version of the datasets: the newest heading of `datasets/CHANGELOG.md`.

    python -m nsm.version                       # the version the next release writes
    python -m nsm.version --since origin/main   # does the change to datasets/ have one of its own?

`python -m nsm.release` writes the version into `datasets/stats.json` and
`datasets/README.md`, with the sha256 of every file of the language
folders, so whatever reads the datasets can say which bytes it read. A
pull request that changes `datasets/` adds a version to the changelog
first, and the release writes it:

- major when the format changes: the files, how a record is laid out,
  the splits. No check can tell this one; it is by review;
- minor when a record changes: any file of a language's folder;
- patch when only the metadata does: `stats.json`, `README.md`.

`--since` compares the datasets with a commit, as CI does on every pull
request. It fails when `datasets/` changed and the version did not move
far enough, and when the changelog has a version the release has not
written yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parent.parent
DATASETS = REPO / "datasets"
CHANGELOG = DATASETS / "CHANGELOG.md"
HEADING = re.compile(r"^## (\d+\.\d+\.\d+)\b", re.M)
META = frozenset({"stats.json", "README.md"})     # a change to these alone is a patch
BUMPS = ("patch", "minor", "major")              # the smallest first


def versions(changelog: str) -> list[str]:
    """The versions a changelog lists, in its order: the newest first."""
    return HEADING.findall(changelog)


def newest(changelog: str | None = None) -> str:
    """The newest version of the changelog: the one the release writes."""
    found = versions(CHANGELOG.read_text(encoding="utf-8") if changelog is None else changelog)
    if not found:
        raise SystemExit(f"{CHANGELOG.relative_to(REPO).as_posix()}: no '## X.Y.Z' heading")
    return found[0]


def parts(version: str) -> tuple[int, int, int]:
    major, minor, patch = (int(n) for n in version.split("."))
    return major, minor, patch


def bump(old: str, new: str) -> str | None:
    """What `old` → `new` is: the part that grows by one, those after it
    back at zero; None when it is no such step."""
    a, b = parts(old), parts(new)
    for i, kind in enumerate(reversed(BUMPS)):
        if a[i] != b[i]:
            return kind if b[i] == a[i] + 1 and not any(b[i + 1:]) else None
    return None


def following(version: str, kind: str) -> str:
    """The version one `kind` after this one."""
    i = len(BUMPS) - 1 - BUMPS.index(kind)
    grown = [*parts(version)[:i], parts(version)[i] + 1, 0, 0][:3]
    return ".".join(map(str, grown))


def needed(changed: Iterable[str]) -> str | None:
    """The smallest bump a change to these files needs, by their paths
    in `datasets/`; the changelog is not the datasets. None: no release."""
    files = set(changed) - {CHANGELOG.name}
    if not files:
        return None
    return "patch" if files <= META else "minor"


def problems(changed: Iterable[str], old: str | None, new: str | None,
             listed: str | None) -> list[str]:
    """What is wrong with a change to `datasets/`: `changed` the paths it
    touched there, `old` and `new` the version of `stats.json` before
    and after it (None: it has none), `listed` the newest version of the
    changelog after it (None: no changelog)."""
    need = needed(changed)
    if listed is None:
        return [f"{CHANGELOG.relative_to(REPO).as_posix()}: no version"]
    if need is None:
        if old is not None and listed != old:
            return [f"the changelog has {listed}, the datasets are still {old}: "
                    "run python -m nsm.release and commit datasets/"]
        return []
    if new != listed:
        return [f"stats.json says {new}, the changelog {listed}: run python -m nsm.release"]
    if old is None:
        return []
    kind = bump(old, new)
    if kind is None:
        return [f"datasets/ changed, so it needs a version after {old}, such as "
                f"{following(old, need)}, in the changelog; it has {new}"]
    if BUMPS.index(kind) < BUMPS.index(need):
        return [f"a record changed, so {old} → {new}, a {kind}, is too small: "
                f"{following(old, need)} at least"]
    return []


def checksums(langs: Iterable[str], folder: Path = DATASETS) -> dict[str, str]:
    """The sha256 of every file of the languages' folders, by its path in
    `folder`."""
    return {f"{lang}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
            for lang in sorted(langs) for path in sorted((folder / lang).iterdir())
            if path.is_file()}


def released(stats: str | None) -> str | None:
    """The version a `stats.json` text names, if it names one."""
    return json.loads(stats).get("version") if stats else None


def at(commit: str, path: str) -> str | None:
    """A file as it is in a commit; None if it is not there."""
    done = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=REPO, capture_output=True,
                          text=True, encoding="utf-8")
    return done.stdout if done.returncode == 0 else None


def since(commit: str) -> list[str]:
    """`problems` of the change from a commit to the working tree."""
    done = subprocess.run(["git", "diff", "--name-only", commit, "--", "datasets"], cwd=REPO,
                          capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(done.stderr.strip() or f"git diff {commit} failed")
    changed = [line.removeprefix("datasets/") for line in done.stdout.splitlines()]
    stats = DATASETS / "stats.json"
    listed = versions(CHANGELOG.read_text(encoding="utf-8")) if CHANGELOG.exists() else []
    return problems(changed, released(at(commit, "datasets/stats.json")),
                    released(stats.read_text(encoding="utf-8")) if stats.exists() else None,
                    listed[0] if listed else None)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", metavar="COMMIT",
                    help="check the change to datasets/ since this commit")
    a = ap.parse_args()
    if not a.since:
        print(newest())
        return
    found = since(a.since)
    for problem in found:
        print(problem)
    if found:
        raise SystemExit(1)
    print(f"datasets/: version {newest()}")


if __name__ == "__main__":
    main()
