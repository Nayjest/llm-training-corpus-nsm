"""Rebuild the six release-specific access inventories before packaging the 0.35.0 study."""
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from training import common

RELEASE = "15d8c8cdfedd437284b26ca2429f91d93858e6d6"


def main():
    release_stats = json.loads(subprocess.check_output(["git", "show", RELEASE+":datasets/stats.json"]))
    if common.stats() != release_stats or release_stats["version"] != "0.35.0":
        raise RuntimeError("run in the study checkout with the original 0.35.0 stats.json")
    with tempfile.TemporaryDirectory() as tmp:
        # Run the data generator at release time without switching the trainer revision.
        archive = Path(tmp)/"source.tar"
        subprocess.run(["git", "archive", "-o", str(archive), RELEASE, "nsm", "training/common.py",
                        "training/access_pool.py", "training/__init__.py", "datasets/stats.json"], check=True)
        with tarfile.open(archive) as source:
            source.extractall(tmp, filter="data")
        code = """
from training import common, access_pool
for lang, meta in common.stats()["languages"].items():
    access_pool.ensure(lang, meta["access_pool"])
"""
        subprocess.run([sys.executable, "-c", code], cwd=tmp, check=True)
        folder = common.CHECKPOINTS/"_access"
        folder.mkdir(parents=True, exist_ok=True)
        for lang, meta in release_stats["languages"].items():
            digest = meta["access_pool"]["sha256"]
            name = f"{lang}-{digest}.jsonl"
            path = Path(tmp)/"training"/"checkpoints"/"_access"/name
            if common.sha256(path) != digest:
                raise RuntimeError(f"release digest mismatch for {lang}")
            dest = folder/name
            if not dest.exists():
                with dest.open("xb") as out:
                    out.write(path.read_bytes())
            if common.sha256(dest) != digest:
                raise RuntimeError(f"existing cache differs for {lang}")
            print(lang, digest, flush=True)


if __name__ == "__main__":
    main()
