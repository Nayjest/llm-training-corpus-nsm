"""Pinned production C configuration, including the default full book pass."""
import hashlib
import tomllib

from training import common, train

BPE = "3c9ffccf76da530e5c03d68cdbcb3fa55d938a37ff4b2dfeda66a667ebb189ad"


def recipe(size):
    file = common.HERE / f"configs/qwen3-{size}-c-e10.toml"
    cfg = tomllib.loads(file.read_text(encoding="utf-8"))
    cfg["books"] = common.book_config(cfg)
    cfg["chat"]["instruction_rate"] = common.instruction_rate(cfg)
    if cfg["train"]["lr"] != .001 or cfg["books"].get("chat_questions"):
        raise ValueError("the reference recipe changed")
    if common.book_min_passes(cfg["books"]) != 1 or "dialogue" in cfg["chat"]:
        raise ValueError("unexpected data recipe")
    cfg["train"]["epochs"] = 1
    train.prepare_text_schedule(cfg["train"], cfg["model"]["arch"], 1, None)
    return cfg


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()
