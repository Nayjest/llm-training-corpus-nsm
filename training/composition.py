"""The composition probe (training/README.md#the-composition-probe): pretend's
geography facts told with values that no training record pairs with their
place. Each value stands in training, as another place's or as the world's;
only the pair is new. So a model that answers from the text applies a rule,
and one that answers from pairs it has learnt gives a lookup: the world's value,
or a false value training told of that place.

The probe is a split of its own, `comp`, scored with valid and probe at every
check. At the end each record's first answer is set against its lookups: the
share of records whose text answer the model finds likelier than every lookup
(`rule`), and the shares where the world's value (`world`) or a trained pair
(`seen`) wins instead.
"""

from __future__ import annotations

from functools import cache

from nsm.core import pretend
from nsm.core.realize import Language
from training import data, evaluate

SPLIT = "comp"
LOOKUP = "comp-lookup"
ANSWER_LINE = 2          # a pretend record: its text, the question of the text, the text's answer, ...


@cache
def made(lang: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Each probe record's text and its lookups (the world's value first)."""
    return tuple((text, tuple(lookups)) for text, lookups in pretend.composition_records(Language.load(lang)))


def sets(tok, langs, context: int) -> dict[tuple[str, str], list[data.Record]]:
    """The probe's records of each language that has them, as `data.encode` gives a split."""
    found = {}
    for lang in langs:
        texts = [text for text, _ in made(lang)]
        if texts:
            found[(lang, SPLIT)] = data.fitting(data.encode(tok, lang, SPLIT, texts=texts), context)
    return found


def lookups(tok, comp: dict[tuple[str, str], list[data.Record]]) -> dict[tuple[str, str], list]:
    """For each probe record, the same record with its first answer said as each
    lookup says it: (language, LOOKUP) → [((record index, "world" or "seen"), Record)]."""
    found = {}
    for (lang, _), recs in comp.items():
        table = made(lang)
        keys, texts = [], []
        for rec in recs:
            lines = rec.text.split("\n")
            world, *trained = table[rec.index][1]
            for kind, said in [("world", world), *(("seen", t) for t in trained)]:
                keys.append((rec.index, kind))
                texts.append("\n".join(lines[:ANSWER_LINE] + [f"< {said}"] + lines[ANSWER_LINE + 1:]))
        found[(lang, LOOKUP)] = list(zip(keys, data.encode(tok, lang, LOOKUP, texts=texts)))
    return found


def first_answer(rec: data.Record, scored: tuple) -> float:
    """The loss (nats) of a record's first answer, its tokens summed."""
    first, last, _ = rec.answers[0]
    return float(scored[0][first:last].sum())


def rule_shares(model, comp: dict, alts: dict, eos: int) -> dict:
    """Per language and on the mean: of the probe's records, the share whose text
    answer is likelier than every lookup (`rule`), else the share where the
    world's value (`world`) or a trained pair (`seen`) is the likeliest."""
    out = {}
    for (lang, _), recs in comp.items():
        pairs = alts[(lang, LOOKUP)]
        best: dict[int, dict[str, float]] = {}
        for ((index, kind), rec), s in zip(pairs, evaluate.score(model, [r for _, r in pairs], eos)):
            loss = first_answer(rec, s)
            best.setdefault(index, {})
            best[index][kind] = min(loss, best[index].get(kind, float("inf")))
        counts = {"rule": 0, "world": 0, "seen": 0}
        for rec, s in zip(recs, evaluate.score(model, recs, eos)):
            own, other = first_answer(rec, s), best.get(rec.index, {})
            world, seen = other.get("world", float("inf")), other.get("seen", float("inf"))
            counts["rule" if own < min(world, seen) else "world" if world <= seen else "seen"] += 1
        out[lang] = {"records": len(recs), **{k: v / len(recs) for k, v in counts.items()}}
    if out:
        langs = list(out)
        out["mean"] = {k: sum(out[lang][k] for lang in langs) / len(langs) for k in ("rule", "world", "seen")}
    model.train()
    return out


def report(model, sets_: dict, tok, eos: int, context: int, chat: bool) -> dict:
    """The final model's rule and lookup shares, in the corpus layout and, for a
    model with a chat phase, in the chat layout too."""
    comp = {k: v for k, v in sets_.items() if k[1] == SPLIT}
    if not comp:
        return {}
    alts = lookups(tok, comp)
    found = {"corpus": rule_shares(model, comp, alts, eos)}
    if chat:
        comp_chat, _ = evaluate.in_layout(comp, tok, "chat", context)
        # a record read in the chat layout keeps its index (its place among the lookups' texts)
        flat = {k: [r for _, r in pairs] for k, pairs in alts.items()}
        chat_flat, _ = evaluate.in_layout(flat, tok, "chat", context)
        keyed = {k: {r.index: key for key, r in alts[k]} for k in alts}
        alts_chat = {k: [(keyed[k][r.index], r) for r in chat_flat[k]] for k in alts}
        found["chat"] = rule_shares(model, comp_chat, alts_chat, eos)
    return found
