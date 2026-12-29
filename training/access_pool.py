"""Content-addressed inventory shared by local training and cloud packaging."""

import os
from tempfile import NamedTemporaryFile

from training import common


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
    from nsm.core.access.pool import build

    path = common.CHECKPOINTS / "_access" / f"{code}-{pin['sha256']}.jsonl"
    if path.is_file() and common.sha256(path) == pin["sha256"]:
        return path
    content, actual = build(code, pin["seed"])
    if actual != pin:
        raise ValueError(f"{code}: access inventory differs from datasets/stats.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    os.replace(tmp.name, path)
    return path
