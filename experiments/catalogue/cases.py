"""Symbolic-foundations cases: seeded generators, answers from the payload,
and a validator that recomputes every answer from the rendered text alone.

Copied unchanged (apart from this paragraph and the module path below) from
`experiments/symbolic_foundations/cases.py` and `strings.yaml` of the
pilot (branch `exp/symbolic-foundations`, commit 07ffca9, PR #289), so
that the catalogue experiments train exactly the pilot's 81 skills.
`experiments.catalogue.run` replaces the pilot's split (`held_out`).

    python -m experiments.catalogue.cases --print 2   # 2 records per case (en)
    python -m experiments.catalogue.cases --lang uk --cases mul_table --print 3

A record is generated from a seed. The same seed gives the same record in
every language and every header: only the words around the canonical data
(digits, symbols, expressions) change. Language data (titles, clause
templates, intent frames, yes/no) lives in `strings.yaml`; this module
never branches on a language code.

Levels are a hypothesis, not a fact. `LEVELS` and `PREREQ` state which
skill is supposed to make which other skill learn faster; the training
experiment (`train_tiny.py`, `run_matrix.py`) tests the edges by ablation.
The validator (`verify`) is the contract from the main corpus: answers
are recomputed from what the text says, whatever the header or language.
"""

from __future__ import annotations

import argparse
import ast
import math
import re
import random
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from nsm.core.yamlio import loads as yaml_loads

HERE = Path(__file__).resolve().parent
LANGS = ("en", "uk", "es", "pl")
HEADERS = ("md", "hash", "plain", "caps", "chat", "chat_think")
TRACE_CASES = frozenset({"add_column", "sub_column", "div_steps", "binary_trace",
                         "powers_trace", "mul_large_scratch"})
SEPS = (" ", ", ")
LETTERS = "abcdefghijkmnopqrstuvwxyz"  # the full a-z minus 'l' (looks like 1)

# case id -> (level, intent, prerequisites). Prerequisites are the
# hypothesis the ablation runs test; see REPORT.md.
CASES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # L0: grounding — see a symbol as one symbol, copy it, find it, count it
    "copy_spaced": ("L0", "repeat", ()),
    "copy_comma": ("L0", "repeat", ()),
    "copy_digits": ("L0", "repeat", ()),
    "copy_letters": ("L0", "repeat", ()),
    "copy_packed": ("L0", "repeat", ()),
    "copy_newline": ("L0", "repeat", ("copy_digits",)),
    "copy_dash": ("L0", "repeat", ("copy_digits",)),
    "copy_bullet": ("L0", "repeat", ("copy_newline",)),
    "copy_arrow": ("L0", "repeat", ("copy_dash",)),
    "copy_arrow_tight": ("L0", "repeat", ("copy_dash",)),
    "copy_arrow_long": ("L0", "repeat", ("copy_arrow_tight",)),
    "mirror_digits": ("L0", "repeat", ("copy_digits",)),
    "reverse_seq": ("L0", "reverse", ("copy_digits",)),
    "count_up": ("L0", "list", ("copy_digits",)),
    "continue_count": ("L0", "continue", ("count_up",)),
    "nth_symbol": ("L0", "bare", ("copy_spaced", "count_up")),
    "nth_indexed": ("L0", "bare", ("nth_symbol", "copy_spaced")),
    "insert_at_indexed": ("L0", "list", ("insert_at", "nth_indexed")),
    "find_symbol": ("L0", "bare", ("copy_spaced",)),
    "count_symbol": ("L0", "bare", ("copy_spaced", "count_up")),
    "bytes_of_char": ("L0", "list", ("copy_digits",)),
    "insert_at": ("L0", "list", ("copy_spaced", "nth_symbol", "count_up")),
    "delete_at": ("L0", "list", ("nth_symbol",)),
    "replace_at": ("L0", "list", ("nth_symbol", "copy_spaced")),
    "swap_at": ("L0", "list", ("nth_symbol", "copy_spaced")),
    "duplicate_each": ("L0", "list", ("copy_spaced",)),
    "paren_depth": ("L1", "compute", ("paren_balance",)),
    "copy_bytes": ("L0", "repeat", ("copy_digits", "copy_comma")),
    # L1: counting made into operations on symbols (direct answer)
    "add_ones": ("L1", "compute", ("count_up", "continue_count")),
    "add_ones_long": ("L1", "compute", ("add_ones",)),
    "add_small": ("L1", "compute", ("add_ones",)),
    "add_100": ("L1", "compute", ("add_small",)),
    "sub_small": ("L1", "compute", ("add_small", "compare_vals")),
    "mixed_addsub": ("L1", "compute", ("add_100", "sub_small")),
    "compare_vals": ("L1", "compute", ("count_up",)),
    "paren_eval": ("L1", "compute", ("mixed_addsub", "mul_table", "paren_depth")),
    "paren_balance": ("L1", "judge", ("copy_comma",)),
    "mul_table": ("L1", "compute", ("add_small",)),
    "mul_as_add": ("L1", "compute", ("add_ones_long", "mul_table")),
    "cyclic_next": ("L1", "continue", ("nth_symbol", "count_up")),
    "insert_between_all": ("L1", "list", ("insert_at", "copy_spaced")),
    "insert_after_target": ("L1", "list", ("insert_at", "find_symbol")),
    "insert_after_marked": ("L1", "list", ("insert_after_target", "find_symbol")),
    "delete_all_target": ("L1", "list", ("delete_at", "count_symbol")),
    "paren_expr_balance": ("L1", "judge", ("paren_balance", "paren_depth")),
    "paren_complete": ("L1", "list", ("paren_depth",)),
    # L2: structure — division, bases, powers, sets
    "div_floor": ("L2", "compute", ("mul_table", "sub_small")),
    "div_steps": ("L2", "compute", ("div_floor", "sub_small")),
    "binary_trace": ("L2", "list", ("binary_enc", "div_mod")),
    "powers_trace": ("L2", "compute", ("powers_small", "mul_table")),
    "div_mod": ("L2", "compute", ("mul_table", "div_floor")),
    "binary_enc": ("L2", "list", ("div_mod", "partition")),
    "binary_dec": ("L2", "list", ("copy_digits",)),
    "hex_enc": ("L2", "list", ("div_mod",)),
    "oct_enc": ("L2", "list", ("div_mod",)),
    "hex_dec": ("L2", "list", ("copy_letters",)),
    "mul_tens": ("L2", "compute", ("mul_table", "count_up")),
    "powers_two": ("L2", "list", ("mul_table",)),
    "powers_small": ("L2", "compute", ("mul_table",)),
    "primes_list": ("L2", "list", ("div_mod",)),
    "is_prime": ("L2", "judge", ("div_mod", "primes_list")),
    "partition": ("L2", "list", ("div_mod",)),
    "sort_seq": ("L2", "list", ("compare_vals",)),
    "digit_sum": ("L2", "compute", ("add_small",)),
    "digit_prod": ("L2", "compute", ("mul_table",)),
    # L3: composition — where the direct answer starts to break
    "mul_large": ("L3", "compute", ("mul_table", "add_100")),
    "mul_large_scratch": ("L3", "compute", ("mul_as_add", "add_100")),
    "add_column": ("L3", "compute", ("add_100",)),
    "sub_column": ("L3", "compute", ("sub_small", "add_column")),
    "precedence_expr": ("L3", "compute", ("mul_table", "mixed_addsub")),
    "paren_expr": ("L3", "compute", ("paren_eval", "precedence_expr", "paren_complete")),
    "bits_bytes": ("L3", "compute", ("binary_enc", "powers_two")),
    "shift_byte": ("L3", "compute", ("bits_bytes",)),
    "progressions_next": ("L3", "continue", ("add_small", "mul_table")),
    "progressions_nth": ("L3", "compute", ("progressions_next", "mul_table")),
    "gcd_small": ("L3", "compute", ("div_mod", "primes_list")),
    "paren_fix_position": ("L2", "compute", ("paren_depth", "paren_complete")),
    # L4: iteration — one step at a time, then many turns
    "ring_direct": ("L4", "compute", ("nth_symbol", "cyclic_next")),
    "ring_multiturn": ("L4", "chat", ("ring_direct",)),
    "factorial_val": ("L4", "compute", ("mul_table",)),
    "collatz_steps": ("L4", "compute", ("partition", "div_mod")),
}
LEVEL_ORDER = ("L0", "L1", "L2", "L3", "L4")

# One line per case: what the record asks. `catalogue.py` renders this
# into DATA.md, so the catalogue cannot drift from the generators.
DESCRIBE: dict[str, str] = {
    "copy_spaced": "copy a random symbol sequence, symbols separated by spaces",
    "copy_comma": "copy a digit sequence separated by commas",
    "copy_digits": "copy a digit sequence separated by spaces",
    "copy_letters": "copy a letter sequence separated by spaces",
    "copy_packed": "copy a number written without separators",
    "copy_newline": "copy digits, one per line",
    "copy_dash": "copy digits separated by dashes",
    "copy_bullet": "copy a bullet list of digits",
    "copy_arrow": "copy digits joined by spaced arrows ->",
    "copy_arrow_tight": "copy digits joined by tight arrows ->",
    "copy_arrow_long": "copy digits joined by long arrows -->",
    "mirror_digits": "write the digits, then the same digits backwards",
    "reverse_seq": "write the digits backwards",
    "count_up": "write the counting sequence 1..n in the named separator",
    "continue_count": "continue a counting sequence by one or two",
    "nth_symbol": "give the symbol at position n of a sequence",
    "find_symbol": "give the first position of a target symbol",
    "count_symbol": "count occurrences of a target symbol",
    "bytes_of_char": "give the UTF-8 bytes of a character as decimal values",
    "copy_bytes": "copy a comma list of byte values (0-255)",
    "insert_at": "insert a given digit at a given position",
    "delete_at": "delete the digit at a given position",
    "replace_at": "replace the digit at a given position",
    "swap_at": "swap positions n and n+1",
    "duplicate_each": "write every digit twice in a row",
    "add_ones": "add ones, sum of at most 10",
    "add_ones_long": "add a long run of ones (length-scaled)",
    "add_small": "add 2-3 small numbers, sum at most 10",
    "add_100": "add 2-3 numbers, sum at most 100",
    "sub_small": "subtract, result non-negative",
    "mixed_addsub": "mixed + and - chain, left to right",
    "compare_vals": "which of two numbers is greater",
    "paren_eval": "evaluate an expression with one bracket pair",
    "paren_balance": "are the brackets in a bracket string balanced (yes/no)",
    "paren_depth": "deepest bracket nesting depth",
    "paren_expr_balance": "are the brackets in a full expression balanced (yes/no)",
    "paren_complete": "append the missing closing brackets to an expression prefix",
    "mul_table": "multiplication table, one pair",
    "mul_as_add": "rewrite a product as a sum of equal parts",
    "cyclic_next": "next symbol of a repeating group",
    "insert_between_all": "insert a digit between every pair of neighbours",
    "insert_after_target": "insert a digit after every occurrence of a target",
    "delete_all_target": "delete every occurrence of a target digit",
    "div_floor": "integer division quotient",
    "div_mod": "division remainder",
    "binary_enc": "decimal to binary, bits space-separated",
    "binary_dec": "binary bits to decimal",
    "hex_enc": "decimal to hexadecimal",
    "oct_enc": "decimal to octal",
    "hex_dec": "hexadecimal to decimal",
    "mul_tens": "multiply by ten, a hundred, or a round number",
    "powers_two": "value of 2^k",
    "powers_small": "value of a^b, small base and exponent",
    "primes_list": "list all primes up to a bound",
    "is_prime": "is the number prime (yes/no)",
    "partition": "split numbers into divisible-by-k and the rest",
    "sort_seq": "sort numbers ascending",
    "digit_sum": "sum of the digits of a sequence",
    "digit_prod": "product of the digits of a sequence",
    "mul_large": "large multiplication, direct answer",
    "mul_large_scratch": "large multiplication with partial products",
    "add_column": "two-digit addition step by step (tens, then units)",
    "precedence_expr": "evaluate with multiplication before addition",
    "paren_expr": "evaluate a nested-bracket expression",
    "bits_bytes": "bit length of a number (no leading zeros)",
    "shift_byte": "left/right shift inside one byte (mask 255)",
    "progressions_next": "next term of an arithmetic or geometric progression",
    "progressions_nth": "the n-th term of a progression",
    "gcd_small": "greatest common divisor",
    "paren_fix_position": "one bracket is flipped; give its position",
    "ring_direct": "position on a ring after a net move",
    "ring_multiturn": "ring walker as multi-turn chat, one step per turn",
    "factorial_val": "factorial value",
    "collatz_steps": "Collatz steps from n to 1",
    # P0 dataset-fix variants (REPORT §14): decomposed traces and
    # index-scaffolded positional tasks for families the learnability
    # screen (§13) classified not-at-budget in direct form.
    "sub_column": "subtraction step by step, tens then units (no borrow)",
    "div_steps": "division with quotient-remainder trace",
    "binary_trace": "decimal to binary by repeated halving, remainders shown",
    "powers_trace": "power by repeated multiplication steps",
    "nth_indexed": "nth symbol of a sequence with printed indices",
    "insert_at_indexed": "insert into an indexed sequence at position n",
    "insert_after_marked": "mark target positions, then insert after each",
}


def _load_strings() -> dict[str, dict]:
    rows = yaml_loads((HERE / "strings.yaml").read_text(encoding="utf-8"))
    return {r["lang"]: r for r in rows}


STRINGS = _load_strings()


@dataclass(frozen=True)
class Record:
    case: str
    lang: str
    header: str
    split: str                      # train | test
    scale: str                      # small | medium | long | extrapolate
    payload: dict = field(compare=False, repr=False)   # canonical data, language-neutral
    clause: str = ""                # the prompt without the header, after '> ' in plain render
    answer: str = ""                # canonical answer, no trailing marker

    @property
    def level(self) -> str:
        return CASES[self.case][0]

    def text(self) -> str:
        return render(self)

    def messages(self) -> list[dict]:
        """The same record as chat messages (the `chat` header's content)."""
        if self.case == "ring_multiturn":
            return ring_turns(self.payload)
        return [{"role": "user", "content": self.clause},
                {"role": "assistant", "content": self.answer}]


# --------------------------------------------------------------- sampling

def held_out(key: str, split: str) -> bool:
    """For finite universes: ~20% of combinations are test-only, by a hash
    of the combination itself, so train never shows them (the main
    corpus's probe idea, at case scale). A combination is held out (test
    only) when its hash lands in the held fifth, in either split."""
    return zlib.crc32(key.encode()) % 5 == 0


def draw(rng: random.Random, key: str, split: str, make, tries: int = 50):
    """Draw from `make(rng)` until the draw's split matches (train draws
    exclude held-out keys, test draws take only held-out keys)."""
    last = make(rng)
    for _ in range(tries):
        last = make(rng)
        if held_out(key_of(last), split) == (split == "test"):
            return last
    raise RuntimeError(f"draw: no {split} draw found for key {key!r} in {tries} tries")


def key_of(payload: dict) -> str:
    return str(payload.get("key") or payload.get("expr") or payload.get("seq") or "")


def seq_digits(rng: random.Random, n: int) -> list[int]:
    return [rng.randint(0, 9) for _ in range(n)]


def fmt_seq(seq, sep: str = " ") -> str:
    if sep == "bullet":
        return "\n".join("- " + str(x) for x in seq)
    return sep.join(str(x) for x in seq)


def len_for(scale: str, small: int, med: int, long_: int, extra: int) -> int:
    return {"small": small, "medium": med, "long": long_, "extrapolate": extra}[scale]


def scales_for(split: str, rng: random.Random) -> str:
    if split == "test":
        return rng.choices(("small", "medium", "long", "extrapolate"),
                           weights=(3, 3, 2, 2))[0]
    # train includes a few long sequences on purpose: priming for length
    # generalisation (Jelassi et al.), not only short ones
    return rng.choices(("small", "medium", "long"), weights=(5, 3, 1))[0]


# --------------------------------------------------------------- builders

def _expr(rng, terms):
    """terms: list of ints joined by operators in `terms`' companion list."""
    raise NotImplementedError


def build(case: str, rng: random.Random, split: str, scale: str) -> tuple[dict, str]:
    """(payload, canonical answer) for one record. The payload is what the
    clause templates print; `solve` recomputes the answer from it."""

    def seq_payload(seq, sep=" ", kind="digits"):
        return {"seq": list(seq), "sep": sep, "kind": kind}

    if case == "copy_spaced":
        n = len_for(scale, 4, 8, 16, 32)
        pool = "0123456789" + LETTERS
        seq = [rng.choice(pool) for _ in range(n)]
        return seq_payload(seq), fmt_seq(seq)
    if case == "copy_comma":
        n = len_for(scale, 4, 8, 16, 32)
        seq = seq_digits(rng, n)
        return seq_payload(seq, ", "), fmt_seq(seq, ", ")
    if case == "copy_digits":
        n = len_for(scale, 4, 8, 16, 32)
        seq = seq_digits(rng, n)
        return seq_payload(seq), fmt_seq(seq)
    if case == "copy_letters":
        n = len_for(scale, 4, 8, 16, 32)
        seq = [rng.choice(LETTERS) for _ in range(n)]
        return seq_payload(seq, kind="letters"), fmt_seq(seq)
    if case == "copy_packed":
        n = len_for(scale, 4, 6, 10, 16)
        seq = seq_digits(rng, n)
        if seq[0] == 0:
            seq[0] = rng.randint(1, 9)
        return seq_payload(seq, sep=""), fmt_seq(seq, "")
    if case == "copy_newline":
        n = len_for(scale, 4, 8, 16, 32)
        seq = seq_digits(rng, n)
        return seq_payload(seq, sep="\n"), fmt_seq(seq, "\n")
    if case == "copy_dash":
        n = len_for(scale, 4, 8, 16, 32)
        seq = seq_digits(rng, n)
        return seq_payload(seq, sep=" - "), fmt_seq(seq, " - ")
    if case == "copy_bullet":
        n = len_for(scale, 4, 8, 16, 32)
        seq = seq_digits(rng, n)
        return seq_payload(seq, sep="bullet"), fmt_seq(seq, "bullet")
    if case in ("copy_arrow", "copy_arrow_tight", "copy_arrow_long"):
        n = len_for(scale, 4, 8, 16, 32)
        seq = seq_digits(rng, n)
        sep = {"copy_arrow": " -> ", "copy_arrow_tight": "->",
               "copy_arrow_long": "-->"}[case]
        return seq_payload(seq, sep=sep), fmt_seq(seq, sep)
    if case == "mirror_digits":
        n = len_for(scale, 2, 4, 6, 10)
        seq = seq_digits(rng, n)
        return seq_payload(seq), fmt_seq([*seq, *reversed(seq)])
    if case == "reverse_seq":
        n = len_for(scale, 3, 6, 10, 20)
        seq = seq_digits(rng, n)
        return seq_payload(seq), fmt_seq([*reversed(seq)])
    if case == "count_up":
        top = len_for(scale, 5, 12, 30, 64)
        sep = rng.choice((*SEPS, "\n"))
        return {"n": top, "sep": sep}, fmt_seq(range(1, top + 1), sep)
    if case == "continue_count":
        start = rng.randint(0, 20)
        n = len_for(scale, 3, 5, 8, 12)
        shown = list(range(start, start + n))
        k = rng.choice((1, 1, 2))
        return {"seq": shown, "sep": " "}, fmt_seq(range(start + n, start + n + k))
    if case == "nth_symbol":
        n = len_for(scale, 5, 10, 20, 40)
        seq = seq_digits(rng, n)
        at = rng.randint(1, n)
        return {"seq": seq, "sep": " ", "n": at}, str(seq[at - 1])
    if case == "find_symbol":
        n = len_for(scale, 5, 10, 20, 40)
        seq = seq_digits(rng, n)
        at = rng.randrange(n)
        return {"seq": seq, "sep": " ", "target": seq[at]}, str(seq.index(seq[at]) + 1)
    if case == "count_symbol":
        n = len_for(scale, 5, 10, 20, 40)
        seq = seq_digits(rng, n)
        target = rng.choice(seq)
        return {"seq": seq, "sep": " ", "target": target}, str(seq.count(target))
    if case == "bytes_of_char":
        ch = rng.choice("aAzZ09éüñçßабвгдєжз漢あ")
        return {"char": ch}, fmt_seq(list(ch.encode("utf-8")))
    if case == "copy_bytes":
        n = len_for(scale, 4, 8, 16, 24)
        seq = [rng.randint(0, 255) for _ in range(n)]
        return {"seq": seq, "sep": ", "}, fmt_seq(seq, ", ")
    if case == "add_ones":
        n = rng.randint(2, len_for(scale, 5, 10, 10, 10))
        return {"expr": "+".join(["1"] * n)}, str(n)
    if case == "add_ones_long":
        n = len_for(scale, 12, 24, 48, 96)
        return {"expr": "+".join(["1"] * n)}, str(n)
    if case in ("add_small", "add_100"):
        if case == "add_small":
            def make_small(r):
                while True:
                    terms = [r.randint(0, 10) for _ in range(r.choice((2, 3)))]
                    if sum(terms) <= 10:
                        return {"expr": "+".join(map(str, terms))}
            p = draw(rng, "", split, make_small)
            return p, str(eval(p["expr"]))
        while True:
            terms = [rng.randint(1, 99) for _ in range(rng.choice((2, 2, 3)))]
            if sum(terms) <= 100:
                break
        return {"expr": "+".join(map(str, terms))}, str(sum(terms))
    if case == "sub_small":
        def make_sub(r):
            a = r.randint(1, len_for(scale, 10, 50, 100, 100))
            return {"expr": f"{a}-{r.randint(0, a)}"}
        p = draw(rng, "", split, make_sub)
        return p, str(eval(p["expr"]))
    if case == "mixed_addsub":
        total, terms, ops = rng.randint(1, 20), [], []
        cur = total
        for _ in range(rng.choice((2, 3)) - 1):
            if rng.random() < 0.5:
                d = rng.randint(1, 30)
                ops.append("+"); terms.append(d); cur += d
            else:
                d = rng.randint(0, cur)
                ops.append("-"); terms.append(d); cur -= d
        expr = str(total) + "".join(op + str(d) for op, d in zip(ops, terms))
        return {"expr": expr}, str(cur)
    if case == "compare_vals":
        big = len_for(scale, 10, 100, 1000, 10000)
        a, b = rng.randint(0, big), rng.randint(0, big)
        if a == b:
            b += 1
        return {"expr": f"{a} ? {b}"}, str(max(a, b))
    if case == "paren_eval":
        a, b, c = (rng.randint(1, 20) for _ in range(3))
        op2 = rng.choice("+-")
        expr = f"({a}{rng.choice('+-')}{b}){op2}{c}" if op2 == "+" \
            else f"{a}{rng.choice('+-')}({b}+{c})"
        if eval(expr) < 0:
            expr = f"({a}+{b})+{c}"
        return {"expr": expr}, str(eval(expr))
    if case == "paren_balance":
        depth, seq = 0, []
        for _ in range(rng.randint(3, 10)):
            if depth == 0 or rng.random() < 0.5:
                seq.append("()"); depth += 0
            else:
                seq.append(")(")
        expr = "".join(seq)
        # rebuild a mostly-balanced string by construction instead:
        pairs = [rng.choice(("(", ")")) for _ in range(rng.randint(2, 6))]
        expr = "".join(pairs)
        return {"expr": expr, "balanced": balanced(expr)}, None  # answer localised at render
    if case == "mul_table":
        def make(r):
            a, b = r.randint(2, 10), r.randint(2, 10)
            return {"expr": f"{a}*{b}", "key": f"mul{a}x{b}"}
        p = draw(rng, "", split, make)
        return expr_payload(p["expr"]), str(eval(p["expr"]))
    if case == "mul_as_add":
        def make_muladd(r):
            a, b = r.randint(2, 9), r.randint(2, 9)
            if r.random() < 0.5:
                a, b = b, a
            return {"expr": f"{a}*{b}", "a": a, "b": b}
        p = draw(rng, "", split, make_muladd)
        return {"expr": p["expr"]}, "+".join([str(p["b"])] * p["a"])
    if case == "cyclic_next":
        unit = seq_digits(rng, rng.randint(2, 4))
        shown_n = len_for(scale, 5, 8, 12, 20)
        shown = [unit[i % len(unit)] for i in range(shown_n)]
        return {"seq": shown, "sep": " ", "unit": unit}, str(unit[shown_n % len(unit)])
    if case in ("div_floor", "div_mod"):
        def make_div(r):
            b = r.randint(2, 12)
            q = r.randint(1, 50)
            rem = r.randint(0, b - 1) if case == "div_mod" else 0
            a = b * q + rem
            return {"expr": f"{a}//{b}" if case == "div_floor" else f"{a}%{b}",
                    "key": f"{case}{a}/{b}"}
        p = draw(rng, "", split, make_div)
        return expr_payload(p["expr"]), str(eval(p["expr"]))
    if case in ("binary_enc", "binary_dec"):
        n = rng.randint(2, len_for(scale, 31, 255, 1023, 4095))
        if case == "binary_enc":
            return {"value": n}, fmt_seq([int(c) for c in format(n, "b")])
        bits = [int(c) for c in format(n, "b")]
        return {"seq": bits, "sep": " "}, str(n)
    if case == "hex_enc":
        n = rng.randint(1, len_for(scale, 255, 4095, 65535, 65535))
        return {"value": n}, format(n, "X")
    if case == "oct_enc":
        n = rng.randint(1, len_for(scale, 63, 511, 4095, 4095))
        return {"value": n}, format(n, "o")
    if case == "hex_dec":
        n = rng.randint(1, 4095)
        return {"expr": format(n, "X")}, str(n)
    if case == "mul_tens":
        a = rng.randint(2, 99)
        b = rng.choice((10, 20, 30, 100, 200, 300, 1000))
        return {"expr": f"{a}*{b}"}, str(a * b)
    if case == "powers_two":
        k = rng.randint(1, len_for(scale, 10, 15, 20, 30))
        return {"expr": f"2^{k}"}, str(2 ** k)
    if case == "powers_small":
        def make_pow(r):
            a, b = r.randint(2, 10), r.randint(2, len_for(scale, 4, 5, 6, 6))
            return {"expr": f"{a}^{b}", "a": a, "b": b}
        p = draw(rng, "", split, make_pow)
        return {"expr": p["expr"]}, str(p["a"] ** p["b"])
    if case == "primes_list":
        top = len_for(scale, 20, 50, 100, 100)
        return {"value": top}, fmt_seq([p for p in range(2, top + 1) if is_prime(p)])
    if case == "is_prime":
        n = rng.randint(2, len_for(scale, 50, 200, 1000, 1000))
        return {"value": n, "prime": is_prime(n)}, None
    if case == "partition":
        k = rng.choice((2, 3))
        seq = rng.sample(range(1, 100), rng.randint(5, 10))
        yes = [x for x in seq if x % k == 0]
        no = [x for x in seq if x % k != 0]
        return {"seq": seq, "sep": ", ", "k": k}, f"{fmt_seq(yes, ', ')} | {fmt_seq(no, ', ')}"
    if case == "sort_seq":
        seq = [rng.randint(0, 99) for _ in range(rng.randint(4, 8))]
        return {"seq": seq, "sep": ", ", "desc": False}, fmt_seq(sorted(seq), ", ")
    if case in ("digit_sum", "digit_prod"):
        n = rng.randint(10, 10 ** len_for(scale, 3, 4, 6, 8) - 1)
        digits = [int(c) for c in str(n)]
        val = sum(digits) if case == "digit_sum" else math.prod(digits)
        return {"seq": digits, "sep": " "}, str(val)
    if case == "mul_large":
        a = rng.randint(11, len_for(scale, 99, 999, 999, 9999))
        b = rng.randint(2, len_for(scale, 9, 99, 99, 99))
        return {"expr": f"{a}*{b}"}, str(a * b)
    if case == "mul_large_scratch":
        a, b = rng.randint(12, 99), rng.randint(11, 99)
        parts = [digit * b * 10 ** i for i, digit in enumerate(reversed([int(c) for c in str(a)]))]
        steps = " ; ".join(f"{digit}*{b}={digit*b}" for digit in
                           [int(c) for c in str(a)][::-1]) + \
                f" ; {'+'.join(map(str, parts))}={a*b}"
        return {"expr": f"{a}*{b}"}, steps
    if case == "add_column":
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        steps = f"{a}+{b}={a//10*10}+{b//10*10}={a//10*10+b//10*10} ; " \
                f"{a%10}+{b%10}={a%10+b%10} ; {a}+{b}={a+b}"
        return {"expr": f"{a}+{b}"}, steps
    if case == "precedence_expr":
        a, b, c = (rng.randint(2, 30) for _ in range(3))
        expr = rng.choice((f"{a}*{b}+{c}", f"{a}+{b}*{c}", f"{a}*{b}-{c}"))
        return {"expr": expr}, str(eval(expr))
    if case == "paren_expr":
        a, b, c, d = (rng.randint(1, 20) for _ in range(4))
        expr = rng.choice((f"({a}+{b})*({c}+{d})", f"{a}*({b}-{c})+{d}",
                           f"(({a}+{b})*{c})-{d}"))
        return {"expr": expr}, str(eval(expr))
    if case == "bits_bytes":
        n = rng.randint(1, 255)
        return {"value": n, "bits": len(format(n, "b"))}, str(len(format(n, "b")))
    if case == "shift_byte":
        n = rng.randint(0, 127)
        k = rng.randint(1, 3)
        if rng.random() < 0.5:
            return {"expr": f"{n}<<{k}"}, str((n << k) & 0xFF)
        return {"expr": f"{n}>>{k}"}, str(n >> k)
    if case in ("progressions_next", "progressions_nth"):
        if rng.random() < 0.5:
            a, d = rng.randint(1, 20), rng.randint(1, 9)
            seq = [a + i * d for i in range(5)]
            ans = str(seq[-1] + d) if case.endswith("next") else None
            payload = {"seq": seq, "sep": ", ", "kind": "arith", "d": d}
            if case.endswith("nth"):
                at = rng.randint(6, 12)
                payload["n"] = at
                ans = str(a + (at - 1) * d)
            return payload, ans
        a, r = rng.randint(1, 9), rng.randint(2, 3)
        seq = [a * r ** i for i in range(5)]
        payload = {"seq": seq, "sep": ", ", "kind": "geom", "d": r}
        if case.endswith("nth"):
            at = rng.randint(6, 9)
            payload["n"] = at
            return payload, str(a * r ** (at - 1))
        return payload, str(seq[-1] * r)
    if case == "gcd_small":
        def make_gcd(r):
            a, b = r.randint(2, 200), r.randint(2, 200)
            return {"expr": f"gcd({a},{b})", "a": a, "b": b}
        p = draw(rng, "", split, make_gcd)
        return {"expr": p["expr"]}, str(math.gcd(p["a"], p["b"]))
    if case == "ring_direct":
        size = len_for(scale, 5, 8, 12, 20)
        pos = rng.randrange(size)
        moves = rng.randint(-20, 20)
        return {"seq": [0] * size, "sep": " ", "size": size, "pos": pos, "moves": moves}, \
            str((pos + moves) % size)
    if case == "ring_multiturn":
        size = rng.randint(4, 9)
        pos = rng.randrange(size)
        moves = [rng.choice((-1, 1)) for _ in range(rng.randint(2, 5))]
        return {"size": size, "pos": pos, "moves": moves}, str((pos + sum(moves)) % size)
    if case == "factorial_val":
        n = rng.randint(2, len_for(scale, 7, 9, 12, 12))
        return {"expr": f"{n}!"}, str(math.factorial(n))
    if case == "collatz_steps":
        n = rng.randint(2, len_for(scale, 27, 99, 999, 999))
        steps, x = 0, n
        while x != 1:
            x = x // 2 if x % 2 == 0 else 3 * x + 1
            steps += 1
        return {"value": n}, str(steps)
    # --- primitive sequence operations: insert / delete / replace / swap ---
    if case in ("insert_at", "delete_at", "replace_at", "swap_at",
                "insert_between_all", "insert_after_target",
                "delete_all_target", "duplicate_each"):
        n = len_for(scale, 4, 6, 10, 16)
        seq = seq_digits(rng, n)
        base = {"seq": seq, "sep": " "}
        if case == "insert_at":
            at = rng.randint(1, n + 1)
            ins = rng.randint(0, 9)
            return {**base, "n": at, "ins": ins}, \
                fmt_seq([*seq[:at - 1], ins, *seq[at - 1:]])
        if case == "delete_at":
            at = rng.randint(1, n)
            return {**base, "n": at}, fmt_seq([*seq[:at - 1], *seq[at:]])
        if case == "replace_at":
            at = rng.randint(1, n)
            ins = rng.randint(0, 9)
            out = seq[:]
            out[at - 1] = ins
            return {**base, "n": at, "ins": ins}, fmt_seq(out)
        if case == "swap_at":
            at = rng.randint(1, n - 1)
            out = seq[:]
            out[at - 1], out[at] = out[at], out[at - 1]
            return {**base, "n": at}, fmt_seq(out)
        if case == "duplicate_each":
            return base, fmt_seq([x for x in seq for _ in (0, 1)])
        if case == "insert_between_all":
            ins = rng.randint(0, 9)
            out = [seq[0]]
            for x in seq[1:]:
                out += [ins, x]
            return {**base, "ins": ins}, fmt_seq(out)
        if case == "insert_after_target":
            target = rng.choice(seq)
            ins = rng.randint(0, 9)
            out = [y for x in seq for y in ([x, ins] if x == target else [x])]
            return {**base, "target": target, "ins": ins}, fmt_seq(out)
        # delete_all_target
        target = rng.choice(seq)
        if all(x == target for x in seq):
            seq[-1] = (target + 1) % 10
        return {**base, "seq": seq, "target": target}, \
            fmt_seq([x for x in seq if x != target])
    # --- bracket balancing in simple expressions ---
    if case == "paren_expr_balance":
        expr = balanced_expr(rng)
        if rng.random() < 0.5:
            expr = unbalance(rng, expr)
        return {"expr": expr, "balanced": balanced(expr)}, None
    if case == "paren_depth":
        seq, depth, top = [], 0, 0
        for _ in range(rng.randint(4, len_for(scale, 8, 12, 16, 20))):
            if depth == 0 or rng.random() < 0.5:
                seq.append("(")
                depth += 1
                top = max(top, depth)
            else:
                seq.append(")")
                depth -= 1
        return {"expr": "".join(seq)}, str(top)
    if case == "paren_complete":
        toks = balanced_tokens(rng)
        cuts = []
        depth = 0
        for k, t in enumerate(toks[:-1], 1):
            depth += t == "("
            depth -= t == ")"
            if depth > 0 and (toks[k - 1].isdigit() or toks[k - 1] == ")"):
                cuts.append((k, depth))
        k, depth = rng.choice(cuts)
        prefix = "".join(toks[:k])
        return {"expr": prefix}, prefix + ")" * depth
    if case == "paren_fix_position":
        while True:
            seq = list(dyck(rng, rng.randint(3, 6)))
            at = rng.randrange(len(seq))
            flipped = seq[:]
            flipped[at] = ")" if flipped[at] == "(" else "("
            def flip(s, j):
                return "".join(s[:j] + [")" if s[j] == "(" else "("] + s[j + 1:])
            fixes = [j for j in range(len(seq)) if balanced(flip(flipped, j))]
            if fixes == [at]:
                return {"expr": "".join(flipped)}, str(at + 1)
    # --- P0 fixes: decomposed traces for direct-answer failures ---
    if case == "sub_column":
        while True:
            a, b = rng.randint(21, 99), rng.randint(11, 99)
            if a >= b and a % 10 >= b % 10 and a // 10 >= b // 10:
                break
        steps = (f"{a}-{b}={a // 10 * 10}-{b // 10 * 10}={a // 10 * 10 - b // 10 * 10} ; "
                 f"{a % 10}-{b % 10}={a % 10 - b % 10} ; {a}-{b}={a - b}")
        return {"expr": f"{a}-{b}", "a": a, "b": b}, steps
    if case == "div_steps":
        b = rng.randint(2, 9)
        q = rng.randint(3, 15)
        r = rng.randint(0, b - 1)
        a = b * q + r
        steps = f"{b}*{q}={b * q} ; {a}-{b * q}={r} ; {a}//{b}={q} r{r}"
        return {"expr": f"{a}//{b}", "a": a, "b": b}, steps
    if case == "binary_trace":
        n = rng.randint(2, len_for(scale, 31, 255, 1023, 4095))
        return {"value": n}, binary_trace(n)
    if case == "powers_trace":
        def make_ptrace(r):
            a, b = r.randint(2, 10), r.randint(2, len_for(scale, 4, 5, 6, 6))
            return {"expr": f"{a}^{b}", "a": a, "b": b}
        p = draw(rng, "", split, make_ptrace)
        return {"expr": p["expr"]}, powers_trace(p["a"], p["b"])
    # --- P0 fixes: index-scaffolded positional tasks ---
    if case == "nth_indexed":
        n = len_for(scale, 5, 10, 20, 40)
        seq = seq_digits(rng, n)
        at = rng.randint(1, n)
        return {"seq": seq, "sep": " ", "n": at}, str(seq[at - 1])
    if case == "insert_at_indexed":
        n = len_for(scale, 4, 6, 10, 16)
        seq = seq_digits(rng, n)
        at = rng.randint(1, n + 1)
        ins = rng.randint(0, 9)
        return {"seq": seq, "sep": " ", "n": at, "ins": ins}, \
            fmt_seq([*seq[:at - 1], ins, *seq[at - 1:]])
    if case == "insert_after_marked":
        n = len_for(scale, 5, 8, 12, 20)
        seq = seq_digits(rng, n)
        target = rng.choice(seq)
        ins = rng.randint(0, 9)
        positions = [i + 1 for i, x in enumerate(seq) if x == target]
        edited = [y for x in seq for y in ([x, ins] if x == target else [x])]
        answer = f"at {' '.join(map(str, positions))}; {fmt_seq(edited)}"
        return {"seq": seq, "sep": " ", "target": target, "ins": ins}, answer
    raise KeyError(case)


def expr_payload(expr: str) -> dict:
    return {"expr": expr, "key": expr}


def balanced(expr: str) -> bool:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % p for p in range(2, math.isqrt(n) + 1))


def balanced_tokens(rng: random.Random) -> list[str]:
    """Tokens of a small balanced expression: (a+b)*c, a*(b+c), ((a+b)-c)."""
    a, b, c = (str(rng.randint(1, 20)) for _ in range(3))
    return rng.choice((
        ["(", a, "+", b, ")", "*", c],
        [a, "*", "(", b, "+", c, ")"],
        ["(", "(", a, "+", b, ")", "-", c, ")"],
        [a, "+", "(", b, "-", c, ")"],
    ))


def balanced_expr(rng: random.Random) -> str:
    return "".join(balanced_tokens(rng))


def unbalance(rng: random.Random, expr: str) -> str:
    """An expression made unbalanced by dropping one bracket."""
    spots = [i for i, ch in enumerate(expr) if ch in "()"]
    at = rng.choice(spots)
    return expr[:at] + expr[at + 1:]


def binary_trace(n: int) -> str:
    """Repeated-halving trace ending with the bits: 13 r1 ; ... ; = 1 1 0 1."""
    steps, x = [], n
    while x > 0:
        steps.append(f"{x} r{x % 2}")
        x //= 2
    return " ; ".join(steps) + f" ; = {' '.join(format(n, 'b'))}"


def powers_trace(a: int, b: int) -> str:
    """Repeated-multiplication trace: 3*3=9 ; 9*3=27."""
    steps, v = [], a
    for _ in range(b - 1):
        steps.append(f"{v}*{a}={v * a}")
        v *= a
    return " ; ".join(steps)


def dyck(rng: random.Random, pairs: int) -> str:
    """A random balanced bracket sequence with `pairs` pairs."""
    seq, depth, opened = [], 0, 0
    while len(seq) < 2 * pairs:
        if depth == 0 or (opened < pairs and rng.random() < 0.5):
            seq.append("(")
            depth += 1
            opened += 1
        else:
            seq.append(")")
            depth -= 1
    return "".join(seq)


# --------------------------------------------------------------- rendering

def _templates(lang: str, case: str):
    s = STRINGS[lang]
    intent = CASES[case][1]
    frames = s["intents"][intent] if intent != "chat" else ["{data}"]
    clauses = s["clauses"][case]
    if isinstance(clauses, str):
        clauses = [clauses]
    return frames, clauses


def _clause_fields(case: str, payload: dict, lang: str) -> dict:
    """Canonical slots the clause templates print."""
    f = {}
    if "seq" in payload and case not in ("ring_direct",):
        f["seq"] = fmt_seq(payload["seq"], payload.get("sep", " "))
    if "expr" in payload:
        f["expr"] = payload["expr"]
    if "value" in payload:
        f["value"] = str(payload["value"])
    if "char" in payload:
        f["char"] = payload["char"]
    if "n" in payload:
        f["n"] = str(payload["n"])
    if "target" in payload:
        f["target"] = str(payload["target"])
    if "ins" in payload:
        f["ins"] = str(payload["ins"])
    if "k" in payload:
        f["k"] = str(payload["k"])
    if case == "ring_direct":
        f["ring"] = fmt_seq(range(payload["size"]))
        f["pos"] = str(payload["pos"])
        f["moves"] = str(payload["moves"])
    if case == "ring_multiturn":
        f["size"] = str(payload["size"])
        f["pos"] = str(payload["pos"])
        f["moves"] = " ".join(f"{m:+d}" for m in payload["moves"])
    if case == "count_up":
        f["sep"] = {", ": ",", "\n": "newline"}.get(payload.get("sep"), "space")
    if case == "sort_seq":
        f["seq"] = fmt_seq(payload["seq"], ", ")
    if case in ("nth_indexed", "insert_at_indexed") and "seq" in payload:
        f["seqidx"] = " ".join(f"{i + 1}:{x}" for i, x in enumerate(payload["seq"]))
    return f


def ring_turns(payload: dict) -> list[dict]:
    """Multi-turn chat record: one single step per turn (canonical tokens)."""
    turns = [{"role": "user", "content":
              f"ring {fmt_seq(range(payload['size']))} start {payload['pos']}"}]
    pos = payload["pos"]
    for mv in payload["moves"]:
        turns.append({"role": "user", "content": f"move {mv:+d}"})
        pos = (pos + mv) % payload["size"]
        turns.append({"role": "assistant", "content": str(pos)})
    return turns


def make_record(case: str, lang: str, header: str, seed: int,
                split: str = "train", scale: str | None = None) -> Record:
    if case not in CASES:
        raise KeyError(case)
    rng = random.Random(f"sf:{case}:{seed}:{split}")
    if scale is None:
        scale = scales_for(split, rng)
    payload, answer = build(case, rng, split, scale)
    if answer is None:  # localised yes/no cases
        truth = payload.get("balanced", payload.get("prime"))
        answer = STRINGS[lang]["answers"]["yes" if truth else "no"]
    frames, clauses = _templates(lang, case)
    fields = _clause_fields(case, payload, lang)
    # direction is part of the canonical data for sort_seq: keep ascending
    # in the answer and say so in the clause (the templates are written so)
    clause_tpl = rng.choice(clauses)
    clause = clause_tpl.format(**fields) if fields else clause_tpl
    if case == "ring_multiturn" and header != "chat":
        moves = " ".join(f"{m:+d}" for m in payload["moves"])
        clause = (f"ring {fmt_seq(range(payload['size']))} start {payload['pos']} "
                  f"moves {moves}")
    prompt = rng.choice(frames).format(data=clause)
    if case == "ring_multiturn" and header == "chat":
        prompt = clause  # turns carry the content; header renders them
    return Record(case, lang, header, split, scale, payload, prompt, answer)


def title_of(case: str, lang: str) -> str:
    return STRINGS[lang]["titles"][case]


def header_lines(case: str, lang: str, header: str, clause: str) -> list[str]:
    title = title_of(case, lang)
    if header == "md":
        return [f"# {title}", clause]
    if header == "hash":
        return [f"#{title.replace(' ', '')}", clause]
    if header == "plain":
        return [title, clause]
    if header == "caps":
        return [title.upper(), clause]
    if header == "chat":
        return [clause]          # rendered through chat roles in `render`
    raise KeyError(header)


def split_thinking(case: str, answer: str) -> tuple[str, str] | None:
    """(thinking, final) for a decomposed trace answer, or None where
    the case has no trace. Steps are ` ; `-joined; the final segment
    carries the result after its last '='."""
    if case not in TRACE_CASES:
        return None
    parts = answer.split(" ; ")
    if len(parts) < 2:            # a single-step trace (e.g. 2^2: 2*2=4)
        if "=" not in answer:
            return None
        head, final = answer.rsplit("=", 1)
        return head, final.strip()
    return " ; ".join(parts[:-1]), parts[-1].split("=", 1)[-1].strip()


def assistant_text(rec: Record) -> str:
    """The assistant content as rendered: for `chat_think` trace cases
    the steps go into a <think> block and only the result follows it —
    the chat-messages/task/thinking/answer split, inside the one
    assistant turn the corpus's message shape allows."""
    if rec.header != "chat_think":
        return rec.answer
    split = split_thinking(rec.case, rec.answer)
    if split is None:
        return rec.answer
    return f"<think>{split[0]}</think>\n{split[1]}"


def render(rec: Record) -> str:
    """The record as training text in the corpus's `>`/`<` shape, except
    the chat headers, which keep chat roles (the experiment's own shape)."""
    if rec.header in ("chat", "chat_think"):
        system = STRINGS[rec.lang].get("chat_system", "")
        lines = []
        if system:
            lines.append(f"<|im_start|>system\n{system}<|im_end|>")
        msgs = rec.messages()
        for i, m in enumerate(msgs):
            content = m["content"]
            if (rec.header == "chat_think" and m["role"] == "assistant"
                    and i == len(msgs) - 1 and len(msgs) == 2):
                content = assistant_text(rec)
            lines.append(f"<|im_start|>{m['role']}\n{content}<|im_end|>")
        lines.append("<|im_start|>assistant")
        return "\n".join(lines)
    head = header_lines(rec.case, rec.lang, rec.header, rec.clause)
    return "\n".join([*head, f"< {rec.answer}"])


def prompt_of(rec: Record) -> str:
    """The text a model reads before it must produce the answer."""
    text = render(rec)
    if rec.header in ("chat", "chat_think"):
        body = text[: -len("\n<|im_start|>assistant")] if text.endswith("\n<|im_start|>assistant") else text
        cut = body.rfind("\n<|im_start|>assistant\n")
        return (body[:cut] if cut >= 0 else body) + "\n<|im_start|>assistant\n"
    return text.rsplit("\n< ", 1)[0] + "\n< "


def answer_of(rec: Record) -> str:
    return rec.answer


# --------------------------------------------------------------- validator

class _Eval(ast.NodeVisitor):
    """Safe arithmetic over the canonical expression the text prints."""

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_BinOp(self, node):
        a, b = self.visit(node.left), self.visit(node.right)
        ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
               ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b, ast.Pow: lambda: a ** b}
        return ops[type(node.op)]()

    def visit_UnaryOp(self, node):
        return -self.visit(node.operand) if isinstance(node.op, ast.USub) else self.visit(node.operand)

    def visit_Constant(self, node):
        if not isinstance(node.value, int):
            raise ValueError("non-integer in expression")
        return node.value

    def visit_Call(self, node):        # gcd(a,b)
        if node.func.id != "gcd":
            raise ValueError("call other than gcd")
        return math.gcd(*(self.visit(a) for a in node.args))

    def visit_Factorial(self, node):   # not an ast node; kept for clarity
        raise ValueError("factorial is not an ast node")

    def generic_visit(self, node):
        raise ValueError(f"unsupported expression node {type(node).__name__}")


def eval_expr(expr: str):
    """The value of a canonical expression, as the text prints it."""
    expr = expr.strip()
    if expr.endswith("!"):
        return math.factorial(int(expr[:-1]))
    if "?" in expr and "<<" not in expr and ">>" not in expr:
        a, b = (int(x) for x in expr.split("?"))
        return max(a, b)
    if "<<" in expr:
        a, b = (int(x) for x in expr.split("<<"))
        return (a << b) & 0xFF
    if ">>" in expr:
        a, b = (int(x) for x in expr.split(">>"))
        return a >> b
    if "^" in expr:
        a, b = (int(x) for x in expr.split("^"))
        return a ** b
    tree = ast.parse(expr.replace("!_paren", ""), mode="eval")
    return _Eval().visit(tree)


def _seqs_in(text: str):
    """Spaced/comma symbol sequences in a prompt: runs of number tokens or
    of single symbols — never of words, so the frame around the data
    cannot be mistaken for data."""
    import re
    pat = r"(?<![\w])(?:\d+|[^\W\d_])(?:(?:,\s+)|\s)(?:\d+|[^\W\d_])+"
    # the run above is not repeated correctly by a single group; do it plainly:
    pat = r"(?<![\w])(?:\d+|[^\W\d_])(?:(?:,\s+|\s)(?:\d+|[^\W\d_]))+(?![\w])"
    out = []
    for m in re.finditer(pat, text):
        toks = re.split(r"[,\s]+", m.group(0).strip(" ,\n"))
        if len(toks) >= 2:
            out.append(" ".join(toks) if "," not in m.group(0) else ", ".join(toks))
    return out


def _digit_seqs_in(text: str):
    """Runs of number tokens only (a one-letter word before the data,
    «У», «у», «y», is a symbol to the plain matcher, and «target=1 у 7…»
    would join the target to the sequence)."""
    import re
    pat = r"(?<![\w])\d+(?:(?:,\s+|\s)\d+)+(?![\w])"
    out = []
    for m in re.finditer(pat, text):
        toks = re.split(r"[,\s]+", m.group(0).strip(" ,\n"))
        if len(toks) >= 2:
            out.append(" ".join(toks) if "," not in m.group(0) else ", ".join(toks))
    return out or _seqs_in(text)


def _expr_in(text: str):
    """The longest balanced arithmetic expression printed in a prompt."""
    import re
    best = None
    for cand in re.findall(r"[0-9(][0-9()+\-*/%^!<>=]*", text):
        cand = cand.strip()
        if not cand or cand.count("(") != cand.count(")"):
            continue
        if not any(op in cand for op in "+-*/%^!<>") and len(cand) < 2:
            continue
        if best is None or len(cand) > len(best):
            best = cand
    return best


def solve_from_text(case: str, prompt: str, lang: str) -> str | None:
    """Recompute the canonical answer from the prompt text alone.
    Returns None where the case needs the localised yes/no (handled by
    the caller comparing against the payload's truth value)."""
    import re
    line = prompt
    if case == "ring_multiturn":
        ring = re.search(r"ring\s+([0-9 ]+?)\s+start\s+(\d+)", line)
        if not ring:
            return None
        moves = [int(x) for x in re.findall(r"move\s+([+-]?\d+)", line)]
        if not moves:
            mm = re.search(r"moves\s+([+0-9 \-]+)", line)
            moves = [int(x) for x in mm.group(1).split()] if mm else []
        size = len(ring.group(1).split())
        return str((int(ring.group(2)) + sum(moves)) % size)
    if case == "progressions_nth":
        seq = [int(x) for x in _digit_seqs_in(line)[0].replace(",", " ").split()] \
            if _digit_seqs_in(line) else []
        m = re.search(r"n=(\d+)", line)
        if not seq or not m or len(seq) < 3:
            return None
        at = int(m.group(1))
        diffs = [b - a for a, b in zip(seq, seq[1:])]
        if len(set(diffs)) == 1:
            return str(seq[0] + (at - 1) * diffs[0])
        ratio = seq[1] // seq[0]
        return str(seq[0] * ratio ** (at - 1))
    if case == "binary_trace":
        m = re.search(r"value=(\d+)", line)
        return binary_trace(int(m.group(1))) if m else None
    if case == "powers_trace":
        m = re.search(r"(\d+)\^(\d+)", line)
        return powers_trace(int(m.group(1)), int(m.group(2))) if m else None
    if case in ("nth_indexed", "insert_at_indexed"):
        pairs = sorted((int(i), int(x)) for i, x in re.findall(r"(\d+):(\d)", line))
        m = re.search(r"n=(\d+)", line)
        if not pairs or not m:
            return None
        seq = [x for _i, x in pairs]
        if case == "nth_indexed":
            return str(seq[int(m.group(1)) - 1])
        im = re.search(r"ins=(\d)", line)
        at = int(m.group(1))
        return fmt_seq([*seq[:at - 1], int(im.group(1)), *seq[at - 1:]]) if im else None
    if case == "insert_after_marked":
        seqs = _digit_seqs_in(line)
        tm = re.search(r"target=(\d)", line)
        im = re.search(r"ins=(\d)", line)
        if not seqs or not tm or not im:
            return None
        seq = [int(x) for x in seqs[0].replace(",", " ").split()]
        target, ins = int(tm.group(1)), int(im.group(1))
        positions = [i + 1 for i, x in enumerate(seq) if x == target]
        edited = [y for x in seq for y in ([x, ins] if x == target else [x])]
        return f"at {' '.join(map(str, positions))}; {fmt_seq(edited)}"
    if case in ("add_ones", "add_ones_long", "add_small", "add_100", "sub_small",
                "mixed_addsub", "paren_eval", "mul_table", "mul_as_add", "div_floor",
                "div_mod", "mul_tens", "powers_two", "powers_small", "mul_large",
                "mul_large_scratch", "add_column", "sub_column", "div_steps",
                "precedence_expr", "paren_expr",
                "shift_byte", "gcd_small", "factorial_val",
                "hex_dec", "digit_sum", "digit_prod"):
        if case == "gcd_small":
            m = re.search(r"gcd\((\d+),(\d+)\)", line)
            return str(math.gcd(int(m.group(1)), int(m.group(2)))) if m else None
        if case == "hex_dec":
            m = re.search(r"\b([0-9A-F]{1,5})\b", line)
            return str(int(m.group(1), 16)) if m else None
        if case in ("digit_sum", "digit_prod"):
            seqs = _digit_seqs_in(line)
            if not seqs:
                return None
            toks = [int(x) for x in seqs[0].replace(",", " ").split()]
            return str(sum(toks) if case == "digit_sum" else math.prod(toks))
        expr = _expr_in(line)
        if not expr:
            return None
        if case == "mul_as_add":
            a, b = (int(x) for x in expr.split("*"))
            return "+".join([str(b)] * a)
        if case == "digit_sum":
            return str(sum(int(x) for x in _digit_seqs_in(line)[0].split()))
        if case == "digit_prod":
            return str(math.prod(int(x) for x in _digit_seqs_in(line)[0].split()))
        if case == "hex_dec":
            return str(int(expr, 16))
        if case == "sub_column":
            a, b = (int(x) for x in expr.split("-"))
            return (f"{a}-{b}={a // 10 * 10}-{b // 10 * 10}={a // 10 * 10 - b // 10 * 10} ; "
                    f"{a % 10}-{b % 10}={a % 10 - b % 10} ; {a}-{b}={a - b}")
        if case == "div_steps":
            a, b = (int(x) for x in expr.split("//"))
            q, r = divmod(a, b)
            return f"{b}*{q}={b * q} ; {a}-{b * q}={r} ; {a}//{b}={q} r{r}"
        if case in ("mul_large_scratch", "add_column"):
            return "SCRATCH"      # checked structurally by the caller
        return str(eval_expr(expr))
    if case == "compare_vals":
        m = re.search(r"(\d+) \? (\d+)", line)
        return str(max(int(m.group(1)), int(m.group(2)))) if m else None
    if case in ("copy_newline", "copy_dash", "copy_bullet",
                "copy_arrow", "copy_arrow_tight", "copy_arrow_long"):
        cleaned = (line.replace("\n- ", "\n")
                   .replace(" --> ", " ").replace(" -> ", " ")
                   .replace("-->", " ").replace("->", " ")
                   .replace(" - ", " "))
        seqs = _digit_seqs_in(cleaned)
        if not seqs:
            return None
        toks = seqs[0].replace(",", " ").split()
        return fmt_seq(toks, {"copy_newline": "\n", "copy_dash": " - ",
                              "copy_bullet": "bullet", "copy_arrow": " -> ",
                              "copy_arrow_tight": "->",
                              "copy_arrow_long": "-->"}[case])
    if case in ("copy_spaced", "copy_digits", "copy_letters", "copy_comma",
                "reverse_seq", "mirror_digits", "copy_bytes", "binary_dec"):
        seqs = _seqs_in(line) if case in ("copy_spaced", "copy_letters") \
            else _digit_seqs_in(line)
        if not seqs:
            return None
        seq = seqs[0]
        if case == "reverse_seq":
            toks = seq.replace(",", " ").split()
            return " ".join(reversed(toks))
        if case == "mirror_digits":
            toks = seq.replace(",", " ").split()
            return " ".join([*toks, *reversed(toks)])
        if case == "binary_dec":
            vals = [int(x) for x in seq.replace(",", " ").split()]
            n = 0
            for bit in vals:
                n = 2 * n + bit
            return str(n)
        return seq
    if case == "copy_packed":
        m = re.search(r"\b\d{2,}\b", line)
        return m.group(0) if m else None
    if case == "count_up":
        m = re.search(r"n=(\d+)", line)
        sm = re.search(r"\bsep=(,|space|newline)", line)
        if not m:
            return None
        top = int(m.group(1))
        sep = {",": ", ", "newline": "\n"}.get(sm.group(1) if sm else "", " ")
        return fmt_seq(range(1, top + 1), sep)
    if case == "continue_count":
        toks = _digit_seqs_in(line)[0].split()
        return str(int(toks[-1]) + 1)
    if case in ("nth_symbol",):
        m = re.search(r"n=(\d+)", line)
        seq = _digit_seqs_in(line)[0].replace(",", " ").split()
        return seq[int(m.group(1)) - 1] if m else None
    if case in ("find_symbol", "count_symbol"):
        m = re.search(r"target=([^\s?.,;:)]+)", line)
        seq = _digit_seqs_in(line)[0].replace(",", " ").split()
        if not m:
            return None
        t = m.group(1)
        return str(seq.index(t) + 1) if case == "find_symbol" else str(seq.count(t))
    if case == "bytes_of_char":
        m = re.search(r"char=(\S)", line, re.UNICODE)
        return fmt_seq(list(m.group(1).encode("utf-8"))) if m else None
    if case == "cyclic_next":
        seq = _digit_seqs_in(line)[0].split()
        for p in range(1, len(seq)):
            if all(seq[i] == seq[i % p] for i in range(len(seq))):
                return seq[len(seq) % p]
        return None
    if case in ("binary_enc", "hex_enc", "oct_enc", "primes_list", "is_prime",
                "collatz_steps", "bits_bytes"):
        m = re.search(r"value=(\d+)", line)
        if not m:
            return None
        n = int(m.group(1))
        if case == "binary_enc":
            return fmt_seq(int(c) for c in format(n, "b"))
        if case == "hex_enc":
            return format(n, "X")
        if case == "oct_enc":
            return format(n, "o")
        if case == "primes_list":
            return fmt_seq([p for p in range(2, n + 1) if is_prime(p)])
        if case == "bits_bytes":
            return str(len(format(n, "b")))
        if case == "collatz_steps":
            steps, x = 0, n
            while x != 1:
                x = x // 2 if x % 2 == 0 else 3 * x + 1
                steps += 1
            return str(steps)
        return None     # is_prime: localised
    if case == "partition":
        m = re.search(r"k=(\d+)", line)
        seq = [int(x) for x in _digit_seqs_in(line)[0].replace(",", " ").split()]
        k = int(m.group(1))
        return f"{fmt_seq([x for x in seq if x % k == 0], ', ')} | {fmt_seq([x for x in seq if x % k != 0], ', ')}"
    if case == "sort_seq":
        seq = [int(x) for x in _digit_seqs_in(line)[0].replace(",", " ").split()]
        return fmt_seq(sorted(seq), ", ")
    if case == "progressions_next":
        seq = [int(x) for x in _digit_seqs_in(line)[0].replace(",", " ").split()]
        diffs = [b - a for a, b in zip(seq, seq[1:])]
        if len(set(diffs)) == 1:
            return str(seq[-1] + diffs[0])
        ratio = seq[1] // seq[0]
        return str(seq[-1] * ratio)
    if case == "ring_direct":
        m = re.search(r"pos=(\d+).*?moves=(-?\d+)", line)
        size = len(_digit_seqs_in(line)[0].split())
        return str((int(m.group(1)) + int(m.group(2))) % size) if m else None
    if case == "paren_balance":
        m = re.search(r"[()]+", line)
        return "BAL" if m and balanced(m.group(0)) else "UNBAL"
    if case in ("insert_at", "delete_at", "replace_at", "swap_at",
                "insert_between_all", "insert_after_target",
                "delete_all_target", "duplicate_each"):
        seqs = _digit_seqs_in(line)
        if not seqs:
            return None
        seq = [int(x) for x in seqs[0].replace(",", " ").split()]
        nm = re.search(r"n=(\d+)", line)
        im = re.search(r"ins=(\d)", line)
        tm = re.search(r"target=([^\s?.,;:)]+)", line)
        n = int(nm.group(1)) if nm else 0
        ins = int(im.group(1)) if im else 0
        target = int(tm.group(1)) if tm else None
        if case == "insert_at":
            return fmt_seq([*seq[:n - 1], ins, *seq[n - 1:]])
        if case == "delete_at":
            return fmt_seq([*seq[:n - 1], *seq[n:]])
        if case == "replace_at":
            seq[n - 1] = ins
            return fmt_seq(seq)
        if case == "swap_at":
            seq[n - 1], seq[n] = seq[n], seq[n - 1]
            return fmt_seq(seq)
        if case == "duplicate_each":
            return fmt_seq([x for x in seq for _ in (0, 1)])
        if case == "insert_between_all":
            out = [seq[0]]
            for x in seq[1:]:
                out += [ins, x]
            return fmt_seq(out)
        if case == "insert_after_target":
            return fmt_seq([y for x in seq
                            for y in ([x, ins] if x == target else [x])])
        return fmt_seq([x for x in seq if x != target])
    if case == "paren_depth":
        m = re.search(r"[()]+", line)
        if not m:
            return None
        depth = top = 0
        for ch in m.group(0):
            depth += ch == "("
            depth -= ch == ")"
            top = max(top, depth)
        return str(top)
    if case == "paren_complete":
        expr = _expr_token(line)
        if expr is None:
            return None
        depth = expr.count("(") - expr.count(")")
        return expr + ")" * depth
    if case == "paren_fix_position":
        m = re.search(r"[()]{4,}", line)
        if not m:
            return None
        seq = m.group(0)
        fixes = [j for j in range(len(seq))
                 if balanced(seq[:j] + ("(" if seq[j] == ")" else ")") + seq[j + 1:])]
        return str(fixes[0] + 1) if len(fixes) == 1 else None
    return None


def _expr_token(line: str) -> str | None:
    """The longest arithmetic-expression token in a prompt line."""
    import re
    cands = re.findall(r"[0-9(][0-9()+\-*/]*", line)
    cands = [c for c in cands if any(ch.isdigit() for ch in c)]
    return max(cands, key=len) if cands else None


def verify(rec: Record) -> bool:
    """The answer in the text is the answer the text's own data gives."""
    text = render(rec)
    if rec.header in ("chat", "chat_think"):
        prompt = prompt_of(rec)
        got = _chat_answer(text)
    else:
        prompt = text.split("\n< ")[0]
        got = text.rsplit("\n< ", 1)[1].strip()
    if rec.case in ("paren_balance", "paren_expr_balance", "is_prime"):
        truth = rec.payload.get("balanced", rec.payload.get("prime"))
        want = STRINGS[rec.lang]["answers"]["yes" if truth else "no"]
        return got == want
    expect = solve_from_text(rec.case, prompt, rec.lang)
    if rec.header == "chat_think" and rec.case in TRACE_CASES and expect not in (None, "SCRATCH"):
        parts = split_thinking(rec.case, expect)
        m = re.match(r"<think>(.*?)</think>\s*(.*)", got, re.DOTALL)
        return bool(parts and m and m.group(1).strip() == parts[0]
                    and m.group(2).strip() == parts[1])
    if expect == "SCRATCH":
        final = got.split("</think>")[-1].strip()
        if rec.case == "div_steps":
            a, b = rec.payload["a"], rec.payload["b"]
            return final.split("=")[-1].strip() == f"{a // b} r{a % b}"
        return final.split("=")[-1].strip() == str(eval_expr(rec.payload["expr"]))
    if expect is None:
        return False
    # continue_count may ask for two numbers; accept the first
    got, expect = got.strip(), expect.strip()
    return got == expect or got.startswith(expect + " ")


def _chat_answer(text: str) -> str:
    blocks = [b for b in text.split("<|im_start|>assistant") if b.strip()]
    last = blocks[-1]
    return last.split("<|im_end|>")[0].strip()


def records(case: str, lang: str, header: str, n: int, seed: int = 0,
            split: str = "train") -> list[Record]:
    return [make_record(case, lang, header, seed * 100003 + i, split) for i in range(n)]


def all_records(n_per_case: int, seed: int, langs=LANGS, headers=HEADERS,
                split: str = "train", cases=None) -> list[Record]:
    out = []
    for case in (cases or list(CASES)):
        for sib in range(n_per_case):
            s = make_record(case, langs[sib % len(langs)],
                            headers[(sib // len(langs)) % len(headers)],
                            seed * 100003 + sib, split)
            out.append(s)
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="en", choices=LANGS)
    ap.add_argument("--cases", help="comma list, default all")
    ap.add_argument("--headers", default=",".join(HEADERS))
    ap.add_argument("--n", type=int, default=1, help="records per case")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--verify", action="store_true", help="verify every record printed or made")
    a = ap.parse_args()
    cases = a.cases.split(",") if a.cases else list(CASES)
    headers = a.headers.split(",")
    bad = 0
    for case in cases:
        for i in range(a.n):
            rec = make_record(case, a.lang, headers[i % len(headers)],
                              a.seed * 100003 + i, a.split)
            if not verify(rec):
                bad += 1
                print(f"VERIFY FAIL {case} {rec.header}:\n{rec.text()}\n", file=sys.stderr)
            if a.print:
                print(rec.text())
                print("---")
    print(f"{len(cases) * a.n} records, {bad} failed verification", file=sys.stderr)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
