"""Browse one edition index at a time. Never discover books by walking text folders."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1] / "civilization_books"
SETS = {"default": "Training", "held": "Evaluation", "historical": "Historical",
        "extended": "Extended", "study": "Study", "catalog": "Catalog only"}
PAGE_SIZE = 25


def tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def external(value: str | None) -> str:
    url = urlsplit(value or "")
    return value if url.scheme in ("https", "http") and url.netloc else ""


@cache
def catalogue(root: Path) -> tuple[str, dict[str, dict]]:
    # The published catalogue includes entries without text. In a collector's
    # checkout the equivalent index is revision/combined, with extra local paths.
    if (root / "quality/catalog.tsv").is_file():
        source = "quality/catalog.tsv"
        rows = tsv(root / source)
        credits = root / "quality/attribution.tsv"
        if credits.is_file():
            by_id = {r["document_id"]: r for r in tsv(credits)}
            for row in rows:
                row.update(by_id.get(row["document_id"], {}))
    elif (root / "revision/combined.jsonl").is_file():
        source = "revision/combined.jsonl"
        rows = jsonl(root / source)
    else:
        return "", {}
    for row in rows:
        row["words"] = int(row["words"])
        row["search"] = " ".join(str(row.get(field) or "") for field in
                                 ("title", "author", "translator", "work_id", "document_id",
                                  "license", "source", "publication_year")).casefold()
        for field in ("source_url", "license_url"):
            row[field] = external(row.get(field))
        if row["distribution"] == "catalog":
            row["clean_path"] = ""
    return source, {row["document_id"]: row for row in rows}


def overview(query: str, language: str, group: str, page: int) -> dict:
    source, entries = catalogue(ROOT)
    needle = query.strip().casefold()
    pool = [r for r in entries.values() if needle in r["search"]]
    matrix = Counter((r["language"], r["distribution"]) for r in pool)
    languages = sorted({r["language"] for r in entries.values()})
    found = [r for r in pool if (not language or r["language"] == language)
             and (not group or r["distribution"] == group)]
    found.sort(key=lambda r: (r["title"].casefold(), r["language"], r["document_id"]))
    texts = [r for r in found if r["distribution"] != "catalog"]
    pages = max(1, -(-len(found) // PAGE_SIZE))
    page = min(max(page, 1), pages)
    return dict(source=source, groups=SETS, matrix=matrix, languages=languages,
                totals=Counter(r["distribution"] for r in pool),
                by_language=Counter(r["language"] for r in pool), pool=len(pool),
                total=len(found), texts=len(texts), works=len({r["work_id"] for r in texts}),
                words=sum(r["words"] for r in texts), page=page, pages=pages,
                rows=found[(page - 1) * PAGE_SIZE:page * PAGE_SIZE])


@cache
def windows(root: Path) -> dict[str, dict]:
    path = root / "quality/sampling.tsv"
    return {r["document_id"]: r for r in tsv(path)} if path.is_file() else {}


def preview(root: Path, row: dict, offset: int = 0, length: int = 1500) -> tuple[str, str]:
    """Only show a verified excerpt of an indexed text, never an arbitrary path."""
    if row["distribution"] == "catalog":
        return "", "This edition has a catalog entry only."
    try:
        path = (root / row["clean_path"]).resolve()
        if not path.is_relative_to(root.resolve()) or path.suffix != ".txt" or not path.is_file():
            return "", "Text unavailable in this checkout."
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["clean_sha256"]:
            return "", "The file differs from its catalog SHA-256. Preview withheld."
        return data.decode("utf-8")[offset:offset + length], ""
    except (OSError, UnicodeError):
        return "", "Cannot read this text as UTF-8."


def edition(document_id: str, window: int = 0) -> dict | None:
    source, entries = catalogue(ROOT)
    row = entries.get(document_id)
    if row is None:
        return None
    audit = windows(ROOT).get(document_id) if source == "quality/catalog.tsv" else None
    offsets = []
    if audit and audit["clean_sha256"] == row["clean_sha256"]:
        # SAMPLING.md defines these as five 950-character windows, not byte offsets.
        offsets = [int(audit[f"offset_{i}"]) for i in range(1, 6)]
    if not 0 <= window <= len(offsets):
        return None
    sample, notice = (preview(ROOT, row, offsets[window - 1], 950) if window
                      else preview(ROOT, row))
    others = [r for r in entries.values() if r["work_id"] == row["work_id"] and r != row]
    questions = []
    reading = ROOT / "quality/reading.jsonl"
    if row["distribution"] == "held" and source == "quality/catalog.tsv" and reading.is_file():
        questions = [r for r in jsonl(reading) if r["chunk"].rsplit(":", 1)[0] == document_id]
    return dict(book=row, source=source, groups=SETS, sample=sample, notice=notice,
                others=others, questions=questions, window=window, offsets=offsets)
