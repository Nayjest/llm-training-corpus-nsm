"""Inventory every committed result artifact for later analysis.

    python -m experiments.symbolic_foundations.manifest

Writes results/MANIFEST.json: for each file under results/,
tokenizers/ and img/ — relative path, byte size, sha256 (first 16
hex chars), and for JSON files the top-level keys plus run/record
counts where present. Regenerate after any rerun so the inventory
cannot silently drift from the logs it describes. Provenance (which
command produced what) is documented in VERIFY.md's traceability
table; this manifest is the byte-level check that the files on disk
are the ones the report cites.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = ("results", "tokenizers", "img")


def describe(path: Path) -> dict:
    raw = path.read_bytes()
    entry = {"path": str(path.relative_to(HERE)), "bytes": len(raw),
             "sha256_16": hashlib.sha256(raw).hexdigest()[:16]}
    if path.suffix == ".json":
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return entry
        if isinstance(data, dict):
            entry["keys"] = sorted(data.keys())
            for key in ("runs", "arms", "records"):
                if isinstance(data.get(key), list):
                    entry[key] = len(data[key])
            if "log" in data:
                entry["log_rows"] = len(data["log"])
    return entry


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    files = []
    for root in ROOTS:
        files += [describe(p) for p in sorted((HERE / root).rglob("*"))
                  if p.is_file() and p.name != "MANIFEST.json"]
    out = HERE / "results" / "MANIFEST.json"
    out.write_text(json.dumps({"generated_by": "manifest.py", "files": files},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(files)} artifacts -> {out}")


if __name__ == "__main__":
    main()
