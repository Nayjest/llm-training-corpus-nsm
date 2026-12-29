"""Check a seed-zero access export against release building and training input.

Uses an existing chat tokenizer, a temporary encode cache and no model.
Run after `python -m nsm.core.access --out DIR`.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from nsm import release
from nsm.__main__ import build
from nsm.core.realize import Language
from training import common, data, tokenizer


def check(code, tok, context):
    held = release.Held.of(Language.load(code))
    items = release.unique(build(["access"], code, 0, 99, 0))
    expected = {item.text: release.split_of(item, held) for item in items}
    actual = {}
    for part in release.PARTS:
        for text in common.records(code, part):
            if text in actual:
                raise ValueError(f"{code}: duplicate in {part}: {text}")
            actual[text] = part
    if actual != expected:
        raise ValueError(f"{code}: {len(actual.items() ^ expected.items())} split differences")
    levels = {}
    types = data.types(code, levels=levels)
    if set(types) != set(actual) or set(types.values()) != {"access"}:
        raise ValueError(f"{code}: incomplete type index")
    if any(levels.get(item.text) != item.layer for item in items if expected[item.text] == "train"):
        raise ValueError(f"{code}: inconsistent layers")
    sample = common.records(code, "sample")
    if len(set(sample)) != len(sample) or any(expected.get(t) != "train" for t in sample):
        raise ValueError(f"{code}: repeated or held-out sample")
    rows = data.mixed(data.encode(tok, code, "train", types), {})
    if {r.text for r in rows} != set(levels) or not all(r.answers for r in rows):
        raise ValueError(f"{code}: missing training text or answer span")
    report = dict(lang=code, unique=len(items), train=len(rows), sample=len(sample))
    for layout in ("corpus", "chat"):
        places = data.rows_of(rows, context, 0, 0, tok, {layout: 1.0})
        if any(len(data.variant(r, tok, layout)[1]) != 1 for r in rows):
            raise ValueError(f"{code}: missing {layout} answer")
        kept = {r.text for r, place in zip(rows, places) if place >= 0}
        report[layout] = dict(rows=int(places.max()) + 1, train_kept=len(kept),
                              sample_kept=len(kept.intersection(sample)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tokenizer", default="bpe8k-de-en-es-fr-pl-uk-d0.26.1-chat-digits")
    parser.add_argument("--context", type=int, default=512)
    args = parser.parse_args()
    tok = tokenizer.load(args.tokenizer)
    if tok.token_to_id(common.ROLE_TOKENS["user"]) is None:
        parser.error("the tokenizer must support the chat layout")
    summaries = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    with TemporaryDirectory() as work, patch.object(common, "DATASETS", args.run), patch.object(
            data, "CHECKPOINTS", Path(work)):
        for summary in summaries:
            if summary["seed"] != 0 or summary["profile"] != "release":
                parser.error("the regular release uses the bounded seed-zero pass")
            result = check(summary["lang"], tok, args.context)
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
