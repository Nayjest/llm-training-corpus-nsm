"""Content-addressed inventory shared by local training and cloud packaging.

A release pins each language's complete access inventory (`access_pool`
in datasets/stats.json), and the trainer rebuilds it. The generator that
wrote the pin is the one at the release's tag, `datasets-v<version>`.
Code merged after the release can ask more questions (a new concept
brings its definitions), so the pool is built from that tag, and only
from this checkout's generator when the checkout lacks the tag (a
shallow clone, a copy without .git). Either way it must match the pin.
"""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

from training import common

# Runs in the release's own copy of nsm/, not in this checkout's.
BUILD = """\
import json, sys
root, code, seed, out = sys.argv[1:]
sys.path.insert(0, root)
from nsm.core.access.pool import build
content, pin = build(code, int(seed))
with open(out, "wb") as f:
    f.write(content)
with open(out + ".pin", "w", encoding="utf-8") as f:
    json.dump(pin, f)
"""
# Python 3.12 extracts only plain files and folders inside the target with it.
SAFE = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}


def pins(settings):
    """Releases before the first access pool keep their original training path."""
    enabled = settings.get("access_rotation", True)
    if type(enabled) is not bool:
        raise ValueError("data.access_rotation must be a boolean")
    if not enabled or (settings.get("weights") or {}).get("access") == 0:
        return {}
    languages = common.stats().get("languages", {})
    return {code: languages[code]["access_pool"] for code in settings["languages"]
            if "access_pool" in languages.get(code, {})}


def ensure(code, pin):
    path = common.CHECKPOINTS / "_access" / f"{code}-{pin['sha256']}.jsonl"
    if path.is_file() and common.sha256(path) == pin["sha256"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tried = []
    for source in (released, checkout):
        built = source(code, pin["seed"])
        if built is None:
            continue
        name, content, actual = built
        if actual == pin and hashlib.sha256(content).hexdigest() == pin["sha256"]:
            break
        tried.append(f"{name} builds {actual.get('records')}")
    else:
        raise ValueError(f"{code}: access inventory differs from datasets/stats.json "
                         f"({'; '.join(tried)}, the pin has {pin.get('records')})")
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    os.replace(tmp.name, path)
    return path


def released(code, seed):
    """The inventory as the release's tag builds it, or None without the tag."""
    tag = f"datasets-v{common.stats().get('version')}"
    try:
        # the committed bytes, whatever this checkout does with line ends
        tree = subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=tar", tag, "nsm"],
                              cwd=common.REPO, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    with TemporaryDirectory(dir=common.CHECKPOINTS / "_access") as tmp:
        with tarfile.open(fileobj=io.BytesIO(tree)) as archive:
            archive.extractall(tmp, **SAFE)
        out = Path(tmp) / "pool.jsonl"
        done = subprocess.run([sys.executable, "-c", BUILD, tmp, code, str(seed), str(out)],
                              cwd=tmp, capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise RuntimeError(f"{code}: the access generator of {tag} failed:\n{done.stderr[-4000:]}")
        content = out.read_bytes()
        pin = json.loads(Path(f"{out}.pin").read_text(encoding="utf-8"))
    return tag, content, pin


def checkout(code, seed):
    """The inventory as this checkout's generator builds it."""
    from nsm.core.access.pool import build
    return ("this checkout", *build(code, seed))
