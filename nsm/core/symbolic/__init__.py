"""Symbolic records: short dialogues about symbols as written — copy and
edit a sequence, work a calculation out in steps, convert between
bases, track brackets, walk a ring.

    > Repeat exactly: The digits are 4 0 9 2.
    < 4 0 9 2.
    > Compute: Subtract step by step, tens then units: 58-24.
    < 58-24=50-20=30 ; 8-4=4 ; 58-24=34.
    > Only the result: 37+48.
    < 85.

The kinds are the skills of the symbolic-foundations pilot
(`experiments/catalogue/cases.py`), one module per category, levels L0
to L4 as the pilot set them: `sequences`, `calc`, `numbers`,
`brackets`; and `words`, the problems of twenty-five of them said in words
(«сім помножити на вісім»), each kind beside its `sibling` in digits. A kind whose answer shows its steps asks for them in its
prompt, and a kind that answers with the result alone where another
writes steps asks for the result alone (`result` frames), so every
output is decidable from its prompt. The grammar's `symbolic` section
says it: `asks` (frames by intent, each with `{data}`), `clauses` (per
kind, the wording that prints the canonical data — digits, an
expression, `n=`/`target=`/`ins=`/`value=`/`char=`/`k=`/`pos=`/`moves=`
notation identical in every language) and `turns` (the later questions
of a kind told a move a turn). `nsm.validate` reads every question back
(`read_question`) and works the answer out again.

The release takes `PER_KIND` records of each kind (`records`). A trainer
draws fresh ones, as many as it likes, one at a time:

    rng = random.Random(0)
    sample = symbolic.draw("add_column", rng, "uk")             # a train problem
    sample = symbolic.draw("add_column", rng, "uk", split="test")
    sample.text, sample.messages, sample.turns, sample.key

`canonical_key` is the problem without its wording or its order where
order does not matter (23+45 and 45+23 share one), and `is_test` puts a
sixteenth of the keys in the test split. A kind with at most
`FACT_LIMIT` problems is a table of facts (`is_fact`): it has no test
split, the whole table is trained, and a test asks for recall. The
release takes train problems only, so a trainer's test split is never
in the corpus.
"""

from __future__ import annotations

import json
import random
import re
import zlib
from collections.abc import Iterator
from dataclasses import fields
from functools import cache

from nsm.core.realize import Language, capitalized
from nsm.core.symbolic import brackets, calc, numbers, ring, sequences, words
from nsm.core.symbolic.base import Kind, Record
from nsm.core import draws

CATEGORIES = ("sequences", "calc", "numbers", "brackets", "words")
KINDS: dict[str, Kind] = {k.name: k for module in (sequences, ring, calc, numbers, brackets, words)
                          for k in module.KINDS}
PER_KIND = 40
TEST_SHARE = 16             # one problem in 16 is a test problem
FACT_LIMIT = 150            # a kind with at most this many problems is a table of facts
SYMMETRIC = frozenset({"compare_vals", "sort_seq", "digit_sum", "digit_prod"})
# the pilot's skills that are no corpus record, and why
EXCLUDED = {
    "copy_newline": "its answer is a column of digits, a line each: a record answers in one "
                    "line a turn (nsm.chat reads a later line as the user's turn), and the "
                    "filled question joins its lines into one",
    "copy_bullet": "its answer is a list of lines, as copy_newline's",
}


def compute(r: Record):
    """The answer: a string, a bool for a yes or no, or a tuple of
    strings, one per answer turn."""
    return KINDS[r.kind].answer(r)


def seq_text(r: Record) -> str:
    """The sequence as the clause prints it, in the kind's format."""
    return KINDS[r.kind].show(r)


def _signed(moves: tuple, at: int) -> str:
    return f"{moves[at]:+d}" if len(moves) > at else ""


def fields_of(r: Record) -> dict:
    """The slots the clause templates print."""
    two = [str(x) for x in r.seq[:2]] + ["", ""]
    return {"seq": seq_text(r), "expr": r.expr, "value": str(r.value), "n": str(r.n),
            "target": r.target, "ins": r.ins, "char": r.char, "k": str(r.k),
            "pos": str(r.pos), "moves": _signed(r.moves, 0), "move": _signed(r.moves, 0),
            "a": two[0], "b": two[1],
            "sep": {", ": ",", "\n": "newline"}.get(r.sep, "space")}


def _said(lang: Language, template: str, slots: dict) -> str:
    """A template filled, then its euphony. Data with a letter in it goes
    in after the euphony, which would read it as words: «char=a in» is
    no «char=an in», «o o» no «u o»."""
    held, safe = {}, {}
    for name, value in slots.items():
        if any(ch.isalpha() for ch in value):
            mark = f"{len(held)}"
            held[mark] = value
            safe[name] = mark
        else:
            safe[name] = value
    text = capitalized(lang.fill(template.format(**safe)))
    for mark, value in held.items():
        text = text.replace(mark, value)
    return text


def questions(lang: Language, r: Record) -> list[str]:
    """The record's questions: its clause in a frame of its intent, and
    for a kind told a move a turn, one more question a move; a kind in
    words asks in its own words (`words.question`)."""
    said, spec = lang.symbolic, KINDS[r.kind]
    if spec.sibling:
        return [words.question(lang, r)]
    clauses = said["clauses"][r.kind]
    frames = said["asks"][spec.intent]
    template = frames[r.variant % len(frames)].replace(
        "{data}", clauses[r.variant % len(clauses)])
    slots = fields_of(r)
    asked = [_said(lang, template, slots)]
    turns = said.get("turns", {}).get(r.kind, []) if spec.turns else []
    for at in range(1, len(r.moves) if turns else 0):
        asked.append(_said(lang, turns[(r.variant + at) % len(turns)],
                           {**slots, "move": _signed(r.moves, at)}))
    return asked


def answer_text(lang: Language, answer) -> str:
    """An answer as a record says it, without its stop: a yes or no in
    words, numbers in words where a kind in words says them, anything
    else as written."""
    if isinstance(answer, words.Said):
        return words.say(lang, answer)
    if isinstance(answer, words.Via):
        return words.say_via(lang, answer)
    if isinstance(answer, bool):
        return capitalized(lang.answers["yes" if answer else "no"].rstrip("."))
    return answer


def turns_of(lang: Language, r: Record) -> list[tuple[str, str]]:
    """(question, answer) for each turn, as the record writes them."""
    answer = compute(r)
    answers = answer if isinstance(answer, tuple) else (answer,)
    return [(q, f"{answer_text(lang, a)}.") for q, a in zip(questions(lang, r), answers)]


def render(lang: Language, r: Record) -> str:
    """One task as a short dialogue: the question, then the answer."""
    return "\n".join(f"> {q}\n< {a}" for q, a in turns_of(lang, r))


def _built(kind: str, rng: random.Random, i: int) -> Record:
    return Record(kind, variant=i, **KINDS[kind].build(rng, i))


def _problems() -> Iterator[Record]:
    """Every kind's records, the same problems in every language, train
    problems only."""
    for kind in KINDS:
        for i in range(PER_KIND):
            rng = draws.rng(f"symbolic:{kind}:{i}")
            r = _built(kind, rng, i)
            while is_test(r):
                r = _built(kind, rng, i)
            yield r


def made() -> list[Record]:
    return list(_problems())


def iter_records(lang: Language) -> Iterator[tuple[Record, str]]:
    for r in _problems():
        yield r, render(lang, r)


def records(lang: Language) -> list[tuple[Record, str]]:
    return list(iter_records(lang))


def read_question(kind: str, question: str, lang: Language | None = None) -> Record | None:
    """The record a question asks about, read back from its text alone;
    a kind in words reads it in `lang`'s words."""
    spec = KINDS[kind]
    found = spec.read(question, lang) if spec.sibling else spec.read(question)
    return Record(kind, **found) if found else None


# --- streaming for a trainer -------------------------------------------------

def _ordered(expr: str) -> str:
    """An expression with the operands of one sum, one product or a gcd
    sorted: 45+23 and 23+45 are one problem."""
    gcd = re.fullmatch(r"gcd\((\d+),(\d+)\)", expr)
    if gcd:
        return "gcd(" + ",".join(sorted(gcd.groups(), key=int)) + ")"
    for op in "+*":
        parts = expr.split(op)
        if len(parts) > 1 and all(x.isdigit() for x in parts):
            return op.join(sorted(parts, key=int))
    return expr


def canonical_key(r: Record) -> str:
    """The problem, without its wording, and sorted where its order does
    not change it: the operands of a sum, a product or a gcd, the two
    numbers compared, the numbers sorted, the digits summed or
    multiplied. Two kinds that ask about the same problem share its key,
    so a test problem is test in both (a sum asked for its result and
    for its steps, in digits and in words)."""
    data = {}
    for f in fields(Record):
        value = getattr(r, f.name)
        if f.name not in ("kind", "variant", "form") and value != f.default:
            data[f.name] = list(value) if isinstance(value, tuple) else value
    if (r.kind in SYMMETRIC or KINDS[r.kind].sibling in SYMMETRIC) and "seq" in data:
        data["seq"] = sorted(data["seq"])
    if "expr" in data:
        data["expr"] = _ordered(data["expr"])
    return json.dumps(data, sort_keys=True, ensure_ascii=False)


@cache
def is_fact(kind: str, draws: int = 3000) -> bool:
    """A table of facts: at most `FACT_LIMIT` problems in `draws` draws."""
    rng = random.Random(0)
    seen = set()
    for _ in range(draws):
        seen.add(canonical_key(_built(kind, rng, rng.randrange(1 << 20))))
        if len(seen) > FACT_LIMIT:
            return False
    return True


def is_test(r: Record) -> bool:
    """A test problem: never in the release, never drawn for training."""
    return (not is_fact(r.kind)
            and zlib.crc32(canonical_key(r).encode("utf-8")) % TEST_SHARE == 0)


from nsm.core.symbolic import stream  # noqa: E402  (it reads the names above)

Sample, draw = stream.Sample, stream.draw
