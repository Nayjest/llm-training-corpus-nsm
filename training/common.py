"""Paths, the dataset version, provenance and small file helpers."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import re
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


BACKENDS = ("native", "packed")


def backend(model: dict, *, historical: bool = False) -> str:
    """Pack new training. Old run metadata without a layout predates packing."""
    name = model.get("backend", "native" if historical else "packed")
    if name not in BACKENDS:
        raise ValueError(f"Unknown model.backend {name!r}, expected one of {BACKENDS}")
    return name


# One opportunity per run, shared by main-only and chat recipes.
INSTRUCTION_ROWS = 768


def standard_contrast(cfg: dict) -> bool:
    """Regular recipes use padding. Fixed dialogue experiments own their row mix."""
    data = cfg.get("data", {})
    chat = cfg.get("chat", {})
    enabled = data.get("contrast", True)
    if type(enabled) is not bool:
        raise ValueError("data.contrast must be a boolean")
    if not enabled and "contrast" in chat:
        raise ValueError("data.contrast = false conflicts with chat.contrast")
    return enabled and bool(data.get("languages")) and "dialogue" not in chat and "contrast" not in chat


def disable_contrast(cfg: dict) -> None:
    """Use the pre-family run identity and configuration for a replay control."""
    cfg.get("chat", {}).pop("contrast", None)
    cfg["data"]["contrast"] = False


def instruction_rate(cfg: dict) -> float:
    """Share of the bounded NSM row window to try filling in place."""
    chat = cfg.get("chat") or {}
    rate = chat.get("instruction_rate", 0.5)
    if type(rate) not in (int, float) or not 0 <= rate <= 1:
        raise ValueError("chat.instruction_rate must be a number in [0, 1]")
    return float(rate)


def book_min_passes(books: dict) -> int:
    """Read a resolved plan. Saved runs without this field predate full passes."""
    minimum = books.get("min_passes", 0)
    maximum = books.get("max_passes", 2)
    if type(minimum) is not int or type(maximum) is not int or not 0 <= minimum <= maximum:
        raise ValueError("books.min_passes must be an integer from 0 to books.max_passes")
    schedule = books.get("schedule", "ordered")
    if schedule in ("none", "levels"):
        return 0
    if minimum and schedule != "mixed":
        raise ValueError("books.min_passes requires the mixed book schedule")
    return minimum


def book_config(cfg: dict, *, disable: bool = False, smoke: bool = False) -> dict:
    """One bounded mix for training, cloud packaging and run identity."""
    books = dict(enabled=True, schedule="mixed", share=0.05, fixed_rows=True,
                 manifest="quality/training.jsonl", held_manifest="quality/held.jsonl",
                 reading_index="quality/reading.jsonl", max_passes=2, max_work_share=0.05,
                 min_tokens=64, question_chars=300, chat_questions=0.0)
    books.update(cfg.get("books", {}))
    # A chat-only comparison must not inherit the main-phase treatment.
    books.setdefault("question_share", 0.0 if books["chat_questions"] else 0.5)
    if type(disable) is not bool or type(books["enabled"]) is not bool:
        raise ValueError("no_books and books.enabled must be booleans")
    if disable or not books["enabled"]:
        return {"enabled": False}
    # Resolve at launch only. A smoke check uses a sliver of both corpora.
    books.setdefault("min_passes", 1 if books["schedule"] == "mixed" and not smoke else 0)
    train = cfg.get("train", {})
    if book_min_passes(books) and (train.get("steps") or train.get("plateau")):
        raise ValueError("books.min_passes needs whole epochs. Remove the step cap or plateau stopping, "
                         "or set books.min_passes = 0 for a budgeted control")
    # Save the release's choice with the run. Replaying a saved configuration
    # must never borrow a supplement from the current checkout.
    books.pop("supplement", None)
    if books["manifest"] == "quality/training.jsonl":
        if supplement := stats().get("book_supplement"):
            books["supplement"] = supplement
    if type(books.get("records", False)) is not bool:
        raise ValueError("books.records must be true or false")
    for key in ("question_share", "chat_questions"):
        value = books.get(key, 0)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"books.{key} must be a number in [0, 1]")
    if books["schedule"] in ("levels", "none"):
        books["chat_questions"] = 0.0
    if books["chat_questions"] and not (cfg.get("chat") or {}).get("enabled"):
        raise ValueError("books.chat_questions requires an enabled chat phase")
    return books


# The configs. A config's `name` is its file's stem, unique over all the folders: a run id
# names the config by it (training/configs/README.md). Until 2026-12-31 every name began
# with `qwen3-`; renamed.tsv maps each old name to the file that holds the config now.
CONFIGS = HERE / "configs"
RENAMED = CONFIGS / "renamed.tsv"


@cache
def renamed() -> dict[str, str]:
    """Old config name -> the file under training/configs/ that holds the config now."""
    rows = [line.split("\t") for line in RENAMED.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")]
    return {old: new for old, new in rows[1:]}


def config_files() -> list[Path]:
    """Every config: the recipes in training/configs/, and its experiments/ and archive/."""
    return sorted(CONFIGS.rglob("*.toml"))


def config_path(config: str | Path) -> Path:
    """The file of a config: `config` itself when it exists, else the config of its name
    (`s-c`, `s-c.toml`, or a path that ends in one) under training/configs/, an old name
    (`qwen3-s-c`) through renamed.tsv. A launch file, script or command that names a config
    by its old path still finds it. A name that no config has comes back as it was given."""
    path = Path(config)
    if path.exists():
        return path
    if not path.is_absolute() and (REPO / path).exists():
        return REPO / path
    name = path.name.removesuffix(".toml")
    found = [CONFIGS / renamed()[name]] if name in renamed() else \
        [p for p in config_files() if p.stem == name]
    if len(found) != 1 or not found[0].exists():
        return path
    try:
        return found[0].relative_to(Path.cwd())
    except ValueError:
        return found[0]


def config_names(name: str) -> list[str]:
    """A config's names, the present one first: ["s-c", "qwen3-s-c"] for `s-c` or for
    `qwen3-s-c`. Its runs have one of them at the head of their names."""
    now = Path(renamed()[name]).stem if name in renamed() else name
    return [now, *(old for old, new in renamed().items() if Path(new).stem == now and old != now)]


def run_names(run: str, config: str | Path) -> list[str]:
    """The names a run of `config` (a name or a path) may have: `run`, and the same with
    each other name of its config in front, as a run begun before a rename is called
    (`qwen3-s-c-families-vg2` for `s-c-families-vg2`)."""
    names = config_names(Path(config).name.removesuffix(".toml"))
    head = next((n for n in sorted(names, key=len, reverse=True) if run == n or run.startswith(n + "-")), None)
    if head is None:
        return [run]
    return [run, *(n + run[len(head):] for n in names if n != head)]


# Each decoder has a version. It goes up whenever a change to the code makes old checkpoints
# mean something else: other weights, or another forward pass of the same weights. (The
# layout, `model.backend`, is apart from it: packed and native hold the same weights.) A new
# run's name ends with the decoder's mark and version, as in `-vg3`; run.json keeps the
# version as `config.model.arch_version`, and runs/index.jsonl as `arch_version`. A run
# without one has version 1, the decoder of its name before versions were kept: Qwen3 since
# #242, Value + Gated Attention since #480. `training.test_run_ids` fails when a decoder's
# outputs change and its version does not (training/README.md#decoder-versions).
# Keep whole versions as their existing integers. A dotted version is a string
# so 2.10 stays distinct from 2.1. Minor revisions may change training arithmetic, or, as
# vg3.1, what the decoder reads: vg3.1 is vg3's network on a tokenizer that keeps the decisive
# words whole (`whole_words`, training/README.md#vg31-decisive-words-kept-whole).
DECODERS = {"qwen3": ("qwen3v", 1), "value_gated": ("vg", 9)}     # arch: (mark, version)
NETWORKS = {"3.1": 3, "4.1": 4, "5.1": 5, "6.1": 6, "8.1": 8}           # a version that builds the network of another, as it is
WHOLE_SINCE = {"value_gated": "3.1"}     # the version from which a decoder's tokenizer keeps them whole


def network(version: int | str) -> int | str:
    """The version whose network a decoder version builds: vg3.1 builds vg3's, weights,
    shapes and forward pass alike. Code that asks which network it has asks this."""
    return NETWORKS.get(version, version)


def version_key(version: int | str) -> tuple[int, ...]:
    """A version as numbers, so versions compare: 2 < "2.1" < 3 < "3.1" < "3.10"."""
    return tuple(int(part) for part in str(version).split("."))


def whole_words(cfg: dict) -> bool:
    """Whether a config's tokenizer keeps the decisive words whole: `[data] whole` where it
    says, else its decoder's default, on from vg3.1 (`WHOLE_SINCE`). The decoder is the
    config's `model.arch_version` where it is set (the trainer sets it before choosing the
    tokenizer, from a legacy flag or a resumed run), else the one this code trains."""
    d = cfg.get("data") or {}
    if "whole" in d:
        if not isinstance(d["whole"], bool):
            raise ValueError(f"[data] whole is true or false, not {d['whole']!r}")
        return d["whole"]
    m = cfg.get("model") or {}
    arch = m.get("arch", "qwen3")
    since = WHOLE_SINCE.get(arch)
    return since is not None and version_key(m.get("arch_version", arch_version(arch))) >= version_key(since)


def arch_version(arch: str, *, legacy_vg2: bool = False, legacy_vg21: bool = False,
                 legacy_vg3: bool = False, legacy_vg31: bool = False, legacy_vg4: bool = False,
                 legacy_vg41: bool = False, legacy_vg5: bool = False,
                 legacy_vg51: bool = False, legacy_vg6: bool = False, legacy_vg61: bool = False,
                 legacy_vg7: bool = False, legacy_vg8: bool = False, legacy_vg81: bool = False) -> int | str:
    """The version of a decoder that this code trains and loads."""
    if arch not in DECODERS:
        raise ValueError(f"unknown model.arch {arch!r}, expected one of {sorted(DECODERS)}")
    flags = (("8.1", legacy_vg81), (8, legacy_vg8), (7, legacy_vg7), ("6.1", legacy_vg61), (6, legacy_vg6),
             ("5.1", legacy_vg51), (5, legacy_vg5), ("4.1", legacy_vg41), (4, legacy_vg4),
             ("3.1", legacy_vg31), (3, legacy_vg3), ("2.1", legacy_vg21), (2, legacy_vg2))
    selected = [version for version, enabled in flags if enabled]
    if selected:
        if len(selected) > 1 or arch != "value_gated":
            raise ValueError(f"--legacy-vg{selected[0]} requires Value + Gated and no other legacy flag")
        return selected[0]
    return DECODERS[arch][1]


def context_of(cfg: dict) -> int:
    """The model's context: the row of the corpus's records."""
    return cfg.get("model", {}).get("context", 512)


def longest_row(cfg: dict) -> int:
    """The longest row a run trains on: a book passage's (`[books] context`) or the model's."""
    books = cfg.get("books") or {}
    if books.get("enabled", True) is False:
        return context_of(cfg)
    return max(context_of(cfg), books.get("context", 0))


def run_name(cfg: dict, *, legacy_qwen3: bool = False, legacy_vg2: bool = False,
             legacy_vg21: bool = False, legacy_vg3: bool = False, legacy_vg31: bool = False,
             legacy_vg4: bool = False, legacy_vg41: bool = False, legacy_vg5: bool = False,
             legacy_vg51: bool = False, legacy_vg6: bool = False, legacy_vg61: bool = False,
             legacy_vg7: bool = False, legacy_vg8: bool = False, legacy_vg81: bool = False, versioned: bool = True) -> str:
    """The trainer and the cloud agent must agree on the output folder. The name ends with
    the decoder and its version (`DECODERS`), then the tag. `versioned` False gives the name a
    run had before decoder versions, which `--resume` still finds."""
    books = book_config(cfg)
    name = cfg["name"]
    if cfg.get("data", {}).get("access_rotation") is False:
        name += "-fixed-access"
    if standard_contrast(cfg):
        name += "-families"
    elif "contrast" in cfg.get("chat", {}):
        quota = cfg["chat"]["contrast"]
        name += f"-contrast{quota['each']}j{quota['journal']}"
    if books["enabled"]:
        name += "-" + books["schedule"]
        if minimum := book_min_passes(books):
            name += f"-full{minimum}"
        if books["question_share"] and books["schedule"] not in ("levels", "none"):
            name += f"-q{books['question_share']}"
        if books.get("chat_questions"):
            name += f"-chatq{books['chat_questions']}"
        if books.get("context", context_of(cfg)) != context_of(cfg):
            name += f"-long{books['context']}"
        if books.get("records"):
            name += "-longrec"
    if rate := instruction_rate(cfg):
        name += f"-inplace{rate}"
    # Preserve the ordinary run names and the explicit -packed names from #461.
    model = cfg.get("model", {})
    if "backend" in model and backend(model) == "packed":
        name += "-packed"
    if versioned:
        arch = "qwen3" if legacy_qwen3 else model.get("arch", "qwen3")
        version = arch_version(arch, legacy_vg2=legacy_vg2, legacy_vg21=legacy_vg21, legacy_vg3=legacy_vg3,
                               legacy_vg31=legacy_vg31, legacy_vg4=legacy_vg4, legacy_vg41=legacy_vg41,
                               legacy_vg5=legacy_vg5, legacy_vg51=legacy_vg51, legacy_vg6=legacy_vg6,
                               legacy_vg61=legacy_vg61, legacy_vg7=legacy_vg7, legacy_vg8=legacy_vg8,
                               legacy_vg81=legacy_vg81)
        mark = DECODERS[arch][0]
        name += f"-{mark}{version}"
    else:
        name += "-legacy-qwen3" if legacy_qwen3 else ""
    if "tag" in cfg:
        tag = cfg["tag"]
        if not isinstance(tag, str) or not TAG.fullmatch(tag):
            raise ValueError(f"tag {tag!r}: letters, digits, '.' and '-', beginning with a letter or digit")
        name += f"-{tag}"
    return name


# A tag ends a run's name: `_` would split the id, which names its parts with it.
TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")
RUN_IDS = "training/README.md#run-ids"


def run_id(name: str, version: str, seed: int, date: str | None = None) -> str:
    """The folder of a run in runs/ and checkpoints/: `<date>_<name>_d<version>_s<seed>`.
    It names the recipe and the decoder's version, not the rest of the code: another config
    of the same name trained the same day gets the same id, so the folders are checked first
    (`clash`) and a `tag` gives a run its own id (RUN_IDS)."""
    return f"{date or dt.date.today().isoformat()}_{name}_d{version}_s{seed}"


def decoder(info: dict) -> tuple[str, int | str]:
    """The decoder of a run.json and its version: a run from before `model.arch` was Qwen3,
    and one from before `model.arch_version` has version 1 (`DECODERS`)."""
    model = (info.get("config") or {}).get("model") or {}
    return model.get("arch", "qwen3"), model.get("arch_version", 1)


def decoder_name(info: dict) -> str:
    arch, version = decoder(info)
    return f"{arch} v{version}"


def about(info: dict) -> str:
    """A run.json in a few words, for messages: its start, decoder, config file and state."""
    return (f"started {info.get('started', '?')}, {decoder_name(info)}, "
            f"{info.get('config_file', '?')}, {info.get('status', '?')}")


def config_changes(before: dict, now: dict) -> list[str]:
    """The keys of two run configs that differ, a section's as `section.key`."""
    out = []
    for key in sorted(set(before) | set(now)):
        a, b = before.get(key), now.get(key)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            if key == "books":  # An explicit zero may resume a sample-only run from before full passes.
                a, b = {"min_passes": 0, **a}, {"min_passes": 0, **b}
            if key == "data":  # A saved run without this flag predates padding with contrast families.
                a, b = {"contrast": False, **a}, {"contrast": False, **b}
            out += [f"{key}.{k}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        else:
            out.append(key)
    return out


def other_run(have: dict, new: dict) -> list[str]:
    """How run.json `new` shows another run than `have`, the one under the same id: another
    start, decoder or config. Empty for the same run, resumed or copied again."""
    out = []
    if have.get("started") != new.get("started"):
        out.append(f"started {have.get('started')}, this one {new.get('started')}")
    if decoder(have) != decoder(new):
        out.append(f"decoder {decoder_name(have)}, this one {decoder_name(new)}")
    if changed := config_changes(have.get("config") or {}, new.get("config") or {}):
        out.append("config differs in " + ", ".join(changed[:6]) + (" ..." if len(changed) > 6 else ""))
    return out


def shown(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.as_posix()


def held(folder: Path, ckpt: Path, index: Path | None = None) -> tuple[Path, str] | None:
    """What the places of a run id hold already, if anything: the path, and a few words.
    `folder` is runs/<id>, `ckpt` checkpoints/<id>, `index` runs/index.jsonl."""
    if (folder / "run.json").exists():
        return folder, f"holds a run ({about(read_json(folder / 'run.json'))})"
    for where, what in ((folder, "files"), (ckpt, "weights")):
        if where.is_dir() and any(where.iterdir()):
            return where, f"holds the {what} of a run"
    if index is not None and any(row.get("id") == folder.name for row in read_jsonl(index)):
        return index, "lists a run of this id"
    return None


def clash(folder: Path, ckpt: Path, info: dict | None = None, index: Path | None = None) -> str:
    """Why the run whose run.json is `info` may not write into its `folder` (runs/<id>) and
    `ckpt` (checkpoints/<id>): they, or the `index` (runs/index.jsonl), hold another run of
    its id. `info` None is a run that has written nothing yet: anything there is another
    run's. "" when the run may write: the places are empty or hold this very run."""
    if info is not None and (folder / "run.json").exists():
        have = read_json(folder / "run.json")
        diff = other_run(have, info)
        return f"{shown(folder)} holds another run ({about(have)}): {'; '.join(diff)}" if diff else ""
    found = held(folder, ckpt, index)
    return f"{shown(found[0])} {found[1]}" if found else ""


def drop_rows(index: Path, run: str) -> None:
    """Take a run's lines out of runs/index.jsonl: --force replaces the run."""
    if not index.exists():
        return
    lines = [line for line in index.read_text(encoding="utf-8").splitlines() if line]
    kept = [line for line in lines if json.loads(line).get("id") != run]
    if len(kept) < len(lines):
        index.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8", newline="\n")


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


def training_manifests(root: Path, books: dict) -> list[str]:
    """Local and cloud runs use only the supplements pinned by their release."""
    names = [books.get("manifest", "quality/training.jsonl")]
    pins = books.get("supplement") or []
    if isinstance(pins, dict):  # Releases 0.29 and 0.30 saved one pin.
        pins = [pins]
    for pin in pins:
        name = pin["manifest"]
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != pin["sha256"]:
            raise ValueError(f"{name}: book supplement differs from datasets/stats.json")
        names.append(name)
    return names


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
