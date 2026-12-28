"""Paths, the dataset version, provenance and small file helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parent.parent
HERE = REPO / "training"
DATASETS = REPO / "datasets"
RUNS = HERE / "runs"
SMOKE = RUNS / "_smoke"                 # runs of --smoke: never committed
TOKENIZERS = HERE / "tokenizers"
CHECKPOINTS = HERE / "checkpoints"      # weights: never committed, published to the HF Hub
PAPER = HERE / "paper"
SPLITS = ("train", "valid", "probe")
EOS = "<|endoftext|>"
END = "<|end|>"
ROLE_TOKENS = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}
SPECIALS = [EOS, *ROLE_TOKENS.values(), END]
CHAT_TEMPLATE = """{% for message in messages %}<|{{ message.role }}|>
{{ message.content }}<|end|>
{% endfor %}{% if add_generation_prompt %}<|assistant|>
{% endif %}"""


ARCHITECTURES = ("qwen3", "value", "parallel")
BACKENDS = ("native", "packed")


def architecture(model: dict) -> str:
    """Select the decoder independently from Qwen3's projection layout."""
    arch = model.get("arch", "qwen3")
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown model.arch {arch!r}, expected one of {ARCHITECTURES}")
    if arch != "qwen3":
        if backend(model) != "native":
            raise ValueError("model.backend=packed is only an option for Qwen3")
        if model.get("logit_scale", 1.) != 1.:
            raise ValueError(f"{arch} requires model.logit_scale=1")
    return arch


def backend(model: dict) -> str:
    """A missing backend denotes the native layout, including for historical runs."""
    name = model.get("backend", "native")
    if name not in BACKENDS:
        raise ValueError(f"Unknown model.backend {name!r}, expected one of {BACKENDS}")
    return name


def run_name(cfg: dict) -> str:
    """The trainer and the cloud agent must agree on the output folder."""
    books = cfg.get("books", {})
    name = cfg["name"] + ("-" + books.get("schedule", "ordered") if books.get("enabled") else "")
    model = cfg.get("model", {})
    arch = architecture(model)
    if arch != "qwen3":
        return arch + name[5:] if name.startswith("qwen3-") else f"{name}-{arch}"
    return name + ("-packed" if backend(model) == "packed" else "")


def load_env() -> None:
    """KEY=VALUE lines of training/.env into the environment (the HF token)."""
    path = HERE / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def stats() -> dict:
    return json.loads((DATASETS / "stats.json").read_text(encoding="utf-8"))


def dataset(langs: Iterable[str], splits: Iterable[str] = SPLITS) -> dict:
    """The version of datasets/ and the sha256 of the files a run reads,
    checked against stats.json: a run never reads bytes no version names."""
    s = stats()
    if "version" not in s:
        raise SystemExit("datasets/stats.json names no version: run python -m nsm.release")
    files = {f"{lang}/{split}.txt" for lang in langs for split in splits}
    found = {}
    for name in sorted(files):
        digest = sha256(DATASETS / name)
        if s["sha256"].get(name) != digest:
            raise SystemExit(f"datasets/{name} is not the bytes of version {s['version']}: "
                             "release the datasets before training on them")
        found[name] = digest
    return {"version": s["version"], "sha256": found}


def records(lang: str, split: str, version: str | None = None) -> list[str]:
    """The records of a split, in the file's order: of datasets/, or of
    the given version of them."""
    text = dataset_file(lang, f"{split}.txt", version)
    return [r for r in text.rstrip("\n").split("\n\n") if r]


def dataset_file(lang: str, name: str, version: str | None = None) -> str:
    """A file of datasets/<lang>/: the one on disk, or, for another version,
    the one its tag datasets-v<version> holds (.github/workflows/tag.yml)."""
    if version is None or version == stats()["version"]:
        return (DATASETS / lang / name).read_text(encoding="utf-8")
    return tagged(f"datasets-v{version}", f"datasets/{lang}/{name}")


@cache
def tagged(tag: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{tag}:{path}"], cwd=REPO, check=True,
                          capture_output=True, encoding="utf-8").stdout


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git() -> dict:
    """The commit the code is at, and whether the code differs from it
    (a dirty run keeps its diff next to it). A copy of the code shipped
    without .git (training/cloud/) carries the same in git.json."""
    shipped = REPO / "git.json"
    if not (REPO / ".git").exists() and shipped.exists():
        return read_json(shipped)
    def out(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              encoding="utf-8").stdout
    diff = out("diff", "HEAD", "--", "training/*.py", "training/configs", "nsm")
    return {"commit": out("rev-parse", "HEAD").strip(), "branch": out("branch", "--show-current").strip(),
            "dirty": bool(diff), "diff": diff}


def environment() -> dict:
    import numpy
    import tokenizers
    import torch
    import transformers
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    driver = None
    if gpu:
        done = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True)
        driver = done.stdout.strip() or None
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
            "numpy": numpy.__version__, "gpu": gpu, "driver": driver,
            "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
            if gpu else None}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                    newline="\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
