"""Answers right of the structured records, by what they show
(docs/proposals/formats.md §9.2).

    python -m training.structured                         # the groups of the three largest models
    python -m training.structured qwen3-l-c-e10 d0.36.0   # groups whose name holds these words

A structured record carries its tags in `records.yaml` (§2.1): its
family (`structured:read`, `:transform`, `:convert`, `:repair`), its
kinds (`kind:sum`, `kind:sort_keys`), its source and target formats
(`from:csv`, `to:json`), its schema, and the held group it shows
(`held:pair`, `held:cell`). Each answer of a structured record is
counted under every tag of its record, so a row of the table reads
"the answers of records that show this".

An answer of one line is right or not. For an answer that is a block of
data the table also gives the share of its tokens the model got right
(each of the true answer's tokens against the model's most likely token
in its place, as `evaluate.answer_rows` writes it out) and the share of
blocks right to the last token. Means over seeds, ± their spread.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from functools import cache

from training import report

ORDER = ("structured:", "kind:", "from:", "to:", "held:", "schema:", "way:")


@cache
def tags_of(lang: str, version: str) -> dict[str, tuple[str, ...]]:
    """The tags of each structured record, by its text, from records.yaml."""
    from nsm.core import yamlio
    from training import common, data
    rows = yamlio.loads(common.dataset_file(lang, "records.yaml", version))
    return {row["text"].strip(data.NL): tuple(row.get("tags", ())) for row in rows
            if row["type"] == "structured"}


def token_share(tok, gold: str, predicted: str) -> tuple[int, int]:
    """(right, all) of a block's tokens: the true block's against the
    model's in the same places."""
    a = tok.encode(gold, add_special_tokens=False).ids
    b = tok.encode(predicted, add_special_tokens=False).ids
    return sum(x == y for x, y in zip(a, b)), len(a)


def answers(rows: dict, tok=None) -> list[dict]:
    """Each answer of a structured record: its split, its record's tags,
    right or not, and for a block (right tokens, tokens)."""
    from training import data
    found = []
    texts: dict = {}
    for (lang, split, record, _), r in rows.items():
        if r["type"] != "structured":
            continue
        key = (lang, split, r["version"])
        if key not in texts:
            texts[key] = report.records(lang, split, r["version"])
        text = texts[key][record].strip(data.NL)
        block = r["gold"].startswith("```")
        row = {"split": split, "tags": tags_of(lang, r["version"]).get(text, ()), "right": r["right"],
               "block": block}
        if block and tok is not None:
            row["tokens"] = token_share(tok, r["gold"], r.get("predicted", ""))
        found.append(row)
    return found


def rates(found: list[dict], split: str) -> dict[str, dict]:
    """Per tag: answers, the share right; blocks, their share of tokens
    right and of blocks right to the last token."""
    by: dict[str, dict] = defaultdict(lambda: {"answers": 0, "right": 0, "blocks": 0, "whole": 0,
                                               "tokens": 0, "tokens_right": 0})
    for a in found:
        if a["split"] != split:
            continue
        for tag in a["tags"]:
            t = by[tag]
            t["answers"] += 1
            t["right"] += a["right"]
            if a["block"]:
                t["blocks"] += 1
                t["whole"] += a["right"]
                if "tokens" in a:
                    t["tokens_right"] += a["tokens"][0]
                    t["tokens"] += a["tokens"][1]
    return dict(by)


def ordered(tags) -> list[str]:
    return sorted(tags, key=lambda t: (next((i for i, p in enumerate(ORDER) if t.startswith(p)), len(ORDER)), t))


def spread(values: list[float]) -> str:
    if not values:
        return "—"
    mean = sum(values) / len(values)
    if len(values) == 1:
        return f"{100 * mean:.1f}%"
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    return f"{100 * mean:.1f} ± {100 * sd:.1f}%"


def table(name: str, per: list[dict[str, dict]], split: str) -> list[str]:
    """The rows of one group of runs (`per`: each seed's `rates`)."""
    lines = [f"{name} ({len(per)} seed{'s' * (len(per) > 1)}), {split}:", "",
             "| tag | answers | right | blocks | tokens right | blocks right |",
             "|---|---:|---:|---:|---:|---:|"]
    for tag in ordered({t for p in per for t in p}):
        got = [p[tag] for p in per if tag in p]
        right = [g["right"] / g["answers"] for g in got if g["answers"]]
        whole = [g["whole"] / g["blocks"] for g in got if g["blocks"]]
        tokens = [g["tokens_right"] / g["tokens"] for g in got if g["tokens"]]
        lines.append(f"| {tag} | {got[0]['answers']} | {spread(right)} | {got[0]['blocks'] or ''} | "
                     f"{spread(tokens) if tokens else ''} | {spread(whole) if whole else ''} |")
    return lines + [""]


def main(words: list[str]) -> None:
    from training import tokenizer
    groups = report.groups(report.runs())
    chosen = [n for n in groups if all(w in n for w in words)] if words else list(groups)[-3:]
    for name in chosen:
        seeds = groups[name]
        per = {"valid": [], "probe": []}
        for r in seeds:
            name_of_tok = (r.get("tokenizer") or {}).get("name")
            tok = tokenizer.load(name_of_tok) if name_of_tok else None
            found = answers(report.answers(r["folder"] / "eval" / f"d{r['dataset']['version']}"), tok)
            for split in per:
                per[split].append(rates(found, split))
        for split, rated in per.items():
            if any(rated):
                print("\n".join(table(name, rated, split)))


if __name__ == "__main__":
    main(sys.argv[1:])
