"""The launch file (training/cloud.yml): read, filled with defaults and checked."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path, PurePosixPath

from training.common import REPO, book_config, config_path, disable_contrast, run_name, shown

DEFAULT = REPO / "training" / "cloud.yml"
DEFAULTS = {
    "machines": 1, "gpus": {"RTX 3090": 1.0}, "interruptible": False, "bid": 1.5,
    "max_price": 0.3, "budget": 5.0, "max_hours": 8,
    "offer": {"reliability": 0.97, "inet_down": 500, "cpu_cores": 4, "cuda": 13.0,
              "verified": True, "disk": 30},
    "image": "pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime", "pip": [],
    "exclude_countries": ["CN"], "boot_minutes": 8, "price_slack": 0.15,
    "save_minutes": 10, "pull_minutes": 10, "outbid_minutes": 15, "linger_minutes": 60,
    "ssh_key": "~/.ssh/id_ed25519", "dashboard_port": 8790,
}


def load(path: Path = DEFAULT) -> dict:
    import yaml
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(raw) - set(DEFAULTS) - {"runs"}
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)}")
    cfg = {**DEFAULTS, **raw, "offer": {**DEFAULTS["offer"], **(raw.get("offer") or {})}}
    if not raw.get("runs"):
        raise SystemExit(f"{path}: no runs")
    if not cfg["gpus"]:
        raise SystemExit(f"{path}: no gpus")
    cfg["runs"] = expand(cfg["runs"])
    return cfg


COMMAND_KEYS = {"command", "name", "results", "weight", "languages"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def command_run(row: dict) -> dict:
    """A run that is a command of its own, run in the code's folder: its `name` is its key,
    its `results` folder comes home, and its `weight` (1 by default) shares runs out."""
    unknown = set(row) - COMMAND_KEYS
    if unknown:
        raise SystemExit(f"command run {row.get('name')!r}: unknown keys {sorted(unknown)}")
    name, command = row.get("name"), row.get("command")
    if not isinstance(command, str) or not command.strip():
        raise SystemExit(f"command run {name!r}: no command")
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise SystemExit(f"command run {name!r}: a name of letters, digits, '.', '_' and '-' is needed")
    results = None
    if row.get("results"):
        path = PurePosixPath(str(row["results"]).replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or not path.parts or path.parts == (".",):
            raise SystemExit(f"command run {name!r}: results must be a folder inside the repository")
        results = path.as_posix()
    weight = float(row.get("weight", 1))
    if weight <= 0:
        raise SystemExit(f"command run {name!r}: weight must be above 0")
    langs = row.get("languages") or []
    return {"key": name, "name": name, "command": command.strip(), "results": results,
            "languages": sorted([langs] if isinstance(langs, str) else langs), "weight": weight}


def expand(runs: list[dict]) -> list[dict]:
    """A run per config and seed, with what it costs, roughly: the model's
    size times its epochs, times the row's `weight` (1 by default: a run whose
    skill records add steps to its epochs is longer), enough to share the
    runs out fairly. A row with
    `command` instead of `config` is one run of its own (`command_run`)."""
    out = []
    for row in runs:
        if "command" in row:
            if "config" in row:
                raise SystemExit(f"run {row.get('name')!r}: a config or a command, not both")
            out.append(command_run(row))
            continue
        config = config_path(REPO / row["config"])          # an old name too (renamed.tsv)
        if not config.exists():
            raise SystemExit(f"no config {row['config']}")
        toml = tomllib.loads(config.read_text(encoding="utf-8"))
        m = toml["model"]
        epochs = 1 if row.get("smoke") else int(row.get("epochs") or toml["train"]["epochs"])
        width = m["layers"] * m["hidden_size"] * (4 * m["hidden_size"] + 3 * m["ffn"])
        if "backend" in row:
            toml["model"]["backend"] = row["backend"]
        if "instruction_rate" in row:
            toml.setdefault("chat", {})["instruction_rate"] = row["instruction_rate"]
        if type(row.get("no_contrast", False)) is not bool:
            raise ValueError("no_contrast must be a boolean")
        if row.get("no_contrast"):
            disable_contrast(toml)
        if "book_min_passes" in row:
            toml.setdefault("books", {})["min_passes"] = row["book_min_passes"]
        legacy = row.get("legacy_qwen3", False)
        if not isinstance(legacy, bool):
            raise ValueError("legacy_qwen3 must be a boolean")
        bench = row.get("bench", False)    # the chat bench on the machine, before the run is done
        if not isinstance(bench, bool):
            raise ValueError("bench must be a boolean")
        toml["books"] = book_config(toml, disable=row.get("no_books", False), smoke=row.get("smoke", False))
        if "tag" in row:                   # an id of its own: training/README.md#run-ids
            toml["tag"] = row["tag"]
        vg2 = row.get("legacy_vg2", False)
        if not isinstance(vg2, bool):
            raise ValueError("legacy_vg2 must be a boolean")
        vg21 = row.get("legacy_vg21", False)
        if not isinstance(vg21, bool):
            raise ValueError("legacy_vg21 must be a boolean")
        vg3 = row.get("legacy_vg3", False)
        if not isinstance(vg3, bool):
            raise ValueError("legacy_vg3 must be a boolean")
        vg31 = row.get("legacy_vg31", False)
        if not isinstance(vg31, bool):
            raise ValueError("legacy_vg31 must be a boolean")
        vg81 = row.get("legacy_vg81", False)
        if not isinstance(vg81, bool):
            raise ValueError("legacy_vg81 must be a boolean")
        vg8 = row.get("legacy_vg8", False)
        if not isinstance(vg8, bool):
            raise ValueError("legacy_vg8 must be a boolean")
        vg7 = row.get("legacy_vg7", False)
        if not isinstance(vg7, bool):
            raise ValueError("legacy_vg7 must be a boolean")
        vg61 = row.get("legacy_vg61", False)
        if not isinstance(vg61, bool):
            raise ValueError("legacy_vg61 must be a boolean")
        vg6 = row.get("legacy_vg6", False)
        if not isinstance(vg6, bool):
            raise ValueError("legacy_vg6 must be a boolean")
        vg51 = row.get("legacy_vg51", False)
        if not isinstance(vg51, bool):
            raise ValueError("legacy_vg51 must be a boolean")
        vg5 = row.get("legacy_vg5", False)
        if not isinstance(vg5, bool):
            raise ValueError("legacy_vg5 must be a boolean")
        vg41 = row.get("legacy_vg41", False)
        if not isinstance(vg41, bool):
            raise ValueError("legacy_vg41 must be a boolean")
        vg4 = row.get("legacy_vg4", False)
        if not isinstance(vg4, bool):
            raise ValueError("legacy_vg4 must be a boolean")
        name = run_name(toml, legacy_qwen3=legacy, legacy_vg2=vg2, legacy_vg21=vg21,
                        legacy_vg3=vg3, legacy_vg31=vg31, legacy_vg4=vg4, legacy_vg41=vg41,
                        legacy_vg5=vg5, legacy_vg51=vg51, legacy_vg6=vg6, legacy_vg61=vg61,
                        legacy_vg7=vg7, legacy_vg8=vg8, legacy_vg81=vg81)
        for seed in row.get("seeds", [0]):
            key = f"{name}_s{seed}" + ("_smoke" if row.get("smoke") else "")
            out.append({"key": key, "config": shown(config), "name": name,
                        **({"tag": row["tag"]} if "tag" in row else {}),
                        **({"backend": row["backend"]} if "backend" in row else {}),
                        **({"no_books": True} if row.get("no_books") else {}),
                        **({"no_contrast": True} if row.get("no_contrast") else {}),
                        **({"instruction_rate": row["instruction_rate"]} if "instruction_rate" in row else {}),
                        **({"book_min_passes": row["book_min_passes"]} if "book_min_passes" in row else {}),
                        **({"legacy_qwen3": True} if legacy else {}),
                        **({"legacy_vg2": True} if vg2 else {}),
                        **({"legacy_vg21": True} if vg21 else {}),
                        **({"bench": True} if bench else {}),
                        **({"legacy_vg3": True} if vg3 else {}),
                        **({"legacy_vg31": True} if vg31 else {}),
                        **({"legacy_vg81": True} if vg81 else {}),
                        **({"legacy_vg8": True} if vg8 else {}),
                        **({"legacy_vg7": True} if vg7 else {}),
                        **({"legacy_vg61": True} if vg61 else {}),
                        **({"legacy_vg6": True} if vg6 else {}),
                        **({"legacy_vg51": True} if vg51 else {}),
                        **({"legacy_vg5": True} if vg5 else {}),
                        **({"legacy_vg41": True} if vg41 else {}),
                        **({"legacy_vg4": True} if vg4 else {}),
                        "seed": int(seed), "epochs": row.get("epochs"), "smoke": bool(row.get("smoke")),
                        "weight": width * epochs * float(row.get("weight", 1)) * (0.02 if row.get("smoke") else 1)})
    keys = [r["key"] for r in out]
    if len(keys) != len(set(keys)):
        raise SystemExit("a config and seed, or a command run's name, is listed twice")
    return out


def share(runs: list[dict], machines: int) -> list[list[dict]]:
    """Runs over machines, the longest first onto the least loaded one."""
    queues: list[list[dict]] = [[] for _ in range(max(1, min(machines, len(runs))))]
    loads = [0.0] * len(queues)
    for run in sorted(runs, key=lambda r: -r["weight"]):
        i = loads.index(min(loads))
        queues[i].append(run)
        loads[i] += run["weight"]
    return queues


def filters(cfg: dict) -> dict:
    """The search for offers the launch file allows."""
    o = cfg["offer"]
    f = {"gpu_name": {"in": list(cfg["gpus"])}, "num_gpus": {"eq": 1},
         "rentable": {"eq": True}, "rented": {"eq": False},
         "reliability2": {"gte": o["reliability"]}, "inet_down": {"gte": o["inet_down"]},
         "cpu_cores_effective": {"gte": o["cpu_cores"]}, "cuda_max_good": {"gte": o["cuda"]},
         "disk_space": {"gte": o["disk"]}}
    if o["verified"]:
        f["verified"] = {"eq": True}
    if o.get("cpu_ram"):                    # GB; vast.ai counts the host's memory in MB
        f["cpu_ram"] = {"gte": int(o["cpu_ram"] * 1000)}
    return f


def price_of(offer: dict, cfg: dict) -> float:
    """What a machine would cost an hour: the bid for an interruptible one."""
    if cfg["interruptible"]:
        return round(max(offer.get("min_bid") or 0.0, 0.001) * cfg["bid"] + 0.001, 4)
    return float(offer["dph_total"])


def choose(offers: list[dict], cfg: dict, skip: set[int] = frozenset()) -> list[tuple[float, dict]]:
    """Offers within the price, with what we would pay. Those at most `price_slack` dearer
    per unit of work than the cheapest come first, the fastest link first: the start is
    mostly the host pulling the image, 30 s on a 5 Gbit/s link and over 3 minutes under
    1 Gbit/s, for a cent's difference. The others follow, cheapest per unit of work first."""
    ranked = []
    excluded = {c.upper() for c in cfg.get("exclude_countries") or []}
    for offer in offers:
        country = (offer.get("geolocation") or "").rsplit(",", 1)[-1].strip().upper()
        if country in excluded:
            continue
        speed = cfg["gpus"].get(offer.get("gpu_name"))
        price = price_of(offer, cfg)
        if speed and offer["id"] not in skip and price <= cfg["max_price"]:
            ranked.append((price / speed, -(offer.get("reliability2") or 0), price, offer))
    if not ranked:
        return []
    near = min(r[0] for r in ranked) * (1 + cfg.get("price_slack", 0.0))
    ranked.sort(key=lambda r: (r[0] > near, -(r[3].get("inet_down") or 0) if r[0] <= near else r[0], r[1]))
    return [(price, offer) for _, _, price, offer in ranked]
