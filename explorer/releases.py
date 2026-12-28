"""Compare checked-in dataset releases without switching branches or checking out files."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter, defaultdict
from functools import cache, lru_cache
from pathlib import Path

from nsm.concepts import NOT_CARDS
from nsm.core import yamlio

ROOT = Path(__file__).resolve().parents[1]
LOCAL = "workspace"
VERSION = re.compile(r"\d+\.\d+\.\d+")


def git(*args: str, data: bytes = b"") -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, input=data, capture_output=True,
                          check=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout


def blobs(names: list[str]) -> dict[str, bytes]:
    """Batch small objects to avoid launching Git per file, especially on Windows."""
    data = git("cat-file", "--batch", data="".join(n + "\n" for n in names).encode())
    offset, result = 0, {}
    for name in names:
        end = data.index(b"\n", offset)
        header = data[offset:end].split()
        offset = end + 1
        if header[-1] == b"missing":
            continue
        size = int(header[-1])
        result[name] = data[offset:offset + size]
        offset += size + 1
    return result


@cache
def history() -> dict:
    local = json.loads((ROOT / "datasets/stats.json").read_bytes())
    releases = {LOCAL: {"ref": "", "stats": local}}
    # Some releases have no tag. Use the version in the file at each change.
    try:
        refs = ["HEAD"]
        if git("branch", "-r", "--list", "origin/main").strip():
            refs.append("origin/main")
        commits = git("log", "--format=%H", *refs, "--", "datasets/stats.json").decode().splitlines()
        files = blobs([f"{ref}:datasets/stats.json" for ref in commits])
    except (OSError, subprocess.SubprocessError):
        return releases  # source archives and checkouts with no usable history
    found = {}
    for file, raw in files.items():
        data = json.loads(raw)
        version = data.get("version", "")
        if VERSION.fullmatch(version):
            found.setdefault(version, {"ref": file.split(":")[0], "stats": data})
    for version in sorted(found, key=lambda v: tuple(map(int, v.split("."))), reverse=True):
        releases[version] = found[version]
    return releases


def read(ref: str, path: str) -> str:
    if not ref:
        return (ROOT / path).read_text(encoding="utf-8")
    return git("show", f"{ref}:{path}").decode("utf-8")


@lru_cache(maxsize=6)
def cards(ref: str) -> dict:
    if ref:
        names = git("ls-tree", "--name-only", f"{ref}:nsm/concepts").decode().splitlines()
        files = blobs([f"{ref}:nsm/concepts/{name}" for name in names
                       if name.endswith(".yaml") and name not in NOT_CARDS])
    else:
        files = {p.name: p.read_bytes() for p in (ROOT / "nsm/concepts").glob("*.yaml")
                 if p.name not in NOT_CARDS}
    definitions = defaultdict(list)
    for name, raw in files.items():
        for r in yamlio.loads(raw.decode("utf-8")):
            if "id" in r or "deeper" in r:
                definitions[r.get("id") or r["deeper"]].append((name.split("/")[-1], r))
    return definitions


@lru_cache(maxsize=4)
def records(ref: str, lang: str, kind: str) -> Counter:
    """Count complete rows, preserving duplicates and changes of split or layer."""
    raw = read(ref, f"datasets/{lang}/records.yaml")
    selected = re.findall(r"(?ms)^- type: " + re.escape(kind) + r"\r?\n.*?(?=^- type: |\Z)", raw)
    return Counter((r["split"], str(r.get("layer", "")), r.get("word", ""), r["text"])
                   for r in yamlio.loads("".join(selected)))


def compare(before: str, after: str, lang: str, kind: str, page: int) -> dict:
    versions = history()
    if len(versions) == 1:
        return dict(versions=versions)
    after = after or LOCAL
    if after not in versions:
        raise ValueError("Unknown destination release")
    new = versions[after]
    if not before:
        keys = list(versions)[1:]
        v = new["stats"]["version"]
        before = keys[min(keys.index(v) + 1, len(keys) - 1)] if v in keys else keys[0]
    if before not in versions:
        raise ValueError("Unknown source release")
    old = versions[before]
    a, b = old["stats"]["languages"], new["stats"]["languages"]
    languages = sorted(set(a) | set(b))
    if lang not in languages:
        raise ValueError("No such language in this comparison")
    left = a.get(lang, {}).get("types", {})
    right = b.get(lang, {}).get("types", {})
    kinds = sorted(set(left) | set(right), key=lambda k: (-abs(right.get(k, 0) - left.get(k, 0)), k))
    first, last = cards(old["ref"]), cards(new["ref"])
    changes = {"Added": sorted(last.keys() - first.keys()), "Removed": sorted(first.keys() - last.keys()),
               "Revised": sorted(k for k in first.keys() & last.keys() if first[k] != last[k])}
    details = {}
    if kind:
        if kind not in kinds:
            raise ValueError("No such record type in this comparison")
        x = records(old["ref"], lang, kind) if kind in left else Counter()
        y = records(new["ref"], lang, kind) if kind in right else Counter()
        added, removed = y - x, x - y
        pages = max(1, -(-max(added.total(), removed.total()) // 10))
        page = min(max(1, page), pages)
        details = dict(added=added.total(), removed=removed.total(), page=page, pages=pages,
                       sides=[(label, list(rows.elements())[(page-1)*10:page*10])
                              for label, rows in (("Removed", removed), ("Added", added))])
    notes = []
    changelog = read(new["ref"], "datasets/CHANGELOG.md")
    def number(v):
        return tuple(map(int, v.split(".")))

    start, end = number(old["stats"]["version"]), number(new["stats"]["version"])
    for v, body in re.findall(r"(?ms)^## (\d+\.\d+\.\d+)[^\n]*\n(.*?)(?=^## |\Z)", changelog):
        if start < number(v) <= end or number(v) == end:
            notes.append((v, body.strip()))
    return dict(versions=versions, before=before, after=after, a=a, b=b, languages=languages,
                lang=lang, left=left, right=right, kinds=kinds, kind=kind, changes=changes,
                notes=notes, **details)
