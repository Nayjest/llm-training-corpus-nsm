"""No config and no tokenizer a run would choose glues digits (paper §3.5, F19).

    python -m training.check_digits

A byte-level BPE merges digits like any other bytes, so `2048` becomes
`20|48` and the same digit lands in different tokens from record to
record; on such a tokenizer arithmetic skills fail that every digit as a
token of its own learns. So every tokenizer a run reads splits digits:

- every config in `training/configs/` and its folders leaves `[data] digits` out or says
  true, "split" or "retrained" (`tokenizer.digits_of`); `digits = false`
  fails here and in training;
- every tokenizer in `training/tokenizers/` whose note says it splits
  digits has `Digits(individual_digits=True)` in its `tokenizer.json`'s
  pre-tokenizer, the first step for a split one;
- a tokenizer that glues digits is kept only as the plain base a split
  one was made from (its note's `made_from`), or because a finished run
  read it (its `run.json`): one that is neither fails.

Only the standard library, so the light check runs it with no torch and
no `tokenizers`; `nsm.check` runs it too. `training/test_tokenizer.py`
encodes numbers with each config's tokenizer for the same rule.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = HERE / "configs"
TOKENIZERS = HERE / "tokenizers"
RUNS = HERE / "runs"
DIGITS = {"type": "Digits", "individual_digits": True}


def config_problems(root: Path = CONFIGS) -> list[str]:
    """Each config whose `[data] digits` would glue digits, or is not a value training takes."""
    found = []
    for path in sorted(root.rglob("*.toml")):
        value = tomllib.loads(path.read_text(encoding="utf-8")).get("data", {}).get("digits")
        if not (value is None or value is True or value in ("split", "retrained")):
            found.append(f"{path.relative_to(root).as_posix()}: [data] digits = {value!r} glues digits or means nothing; "
                         f"leave it out, or say true or \"retrained\"")
    return found


def splits(tok: dict, first: bool) -> bool:
    """Whether a `tokenizer.json` splits every digit off before anything
    else cuts the text (`first`), or anywhere in its pre-tokenizer."""
    pre = tok.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers", []) if pre.get("type") == "Sequence" else [pre]
    if first:
        return bool(steps) and steps[0] == DIGITS
    return DIGITS in steps


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def tokenizers_read_by_runs(root: Path = RUNS) -> set[str]:
    """The tokenizers finished runs read, by name."""
    found = set()
    for path in root.glob("*/run.json"):
        name = (read(path).get("tokenizer") or {}).get("name")
        if name:
            found.add(name)
    return found


def tokenizer_problems(root: Path = TOKENIZERS, runs: Path = RUNS) -> list[str]:
    """Each tokenizer that says it splits digits and does not, and each one
    that glues them with no reason to be kept."""
    metas = {p.parent.name: read(p) for p in sorted(root.glob("*/meta.json"))}
    bases = {m.get("made_from", {}).get("tokenizer") for m in metas.values() if m.get("digits") == "split"}
    read_by_runs = tokenizers_read_by_runs(runs)
    found = []
    for name, meta in metas.items():
        mode = meta.get("digits") or None
        tok = read(root / name / "tokenizer.json")
        if mode in ("split", "retrained"):
            if not splits(tok, first=mode == "split"):
                found.append(f"{name}: its note says digits are {mode}, its tokenizer.json does not split them")
            if not name.endswith("-digits" if mode == "split" else "-digits-retrained"):
                found.append(f"{name}: splits digits ({mode}) but is not named for it")
        elif splits(tok, first=False):
            found.append(f"{name}: splits digits but its note says digits = {mode!r}")
        elif name not in bases and name not in read_by_runs:
            found.append(f"{name}: glues digits, and is neither the base of a -digits tokenizer "
                         f"nor read by a finished run")
    return found


def main() -> None:
    problems = config_problems() + tokenizer_problems()
    configs = len(list(CONFIGS.rglob("*.toml")))
    tokenizers = len(list(TOKENIZERS.glob("*/meta.json")))
    if problems:
        print("\n".join(problems))
        print(f"{len(problems)} problems: digits glued in {configs} configs and {tokenizers} tokenizers")
        sys.exit(1)
    print(f"digits split: {configs} configs, {tokenizers} tokenizers (the glued ones only bases and past runs')")


if __name__ == "__main__":
    main()
