"""Numbers for the reasoning engine: procedures attached to the math cards,
and rules induced from sequences.

The concept graph says what «add» or «even» MEANS (the cards' explications);
it cannot say that two and three make five: matching patterns does not
count. So, as in classic cognitive architectures, some concepts get a
procedure attached (*procedural attachment*):

    card add       -> a + b          card even  -> n things go into two equal groups
    card subtract  -> a - b          card odd   -> they do not
    card multiply  -> a × b          card less  -> the smaller of two
    card divide    -> a ÷ b          card half  -> a ÷ 2
    prime MORE     -> the greater of two

A statement whose predicate has a procedure, with its numbers known, is
*computed*: the result becomes a new number in the situation, with the
statement it came from, like any inferred statement.

Continuing a sequence is not deduction but induction: which rule made
these numbers? `induce` searches rule shapes built from the same
procedures, from the simplest up (x[i] = x[i-1] + d, x[i] = x[i-1] × k,
the step growing by one, squares, the sum of the two before, two steps in
turn, a repeating group), keeps the first shape whose parameters fit every
given element, and then fires that rule forward (next element, element at a
position) or backward (the one before the first). With one wrong element it
keeps the simplest shape that fits all but one. A sequence no shape fits is
answered with "no rule found", never a guess.

    python graph/compute.py ask "What is seventy-four minus seven?"
    python graph/compute.py ask "These numbers follow one rule: 2, 6, 18, 54. What number comes next?"
    python graph/compute.py eval                    # every arithmetic and sequence record of datasets/en
    python graph/compute.py fib 12                  # Fibonacci by spreading activation on a two-node graph
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

from engine import Engine, Ent, Graphlet, Stmt  # noqa: E402

# --- number words -------------------------------------------------------------

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
       "sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
WORD_VALUE = {w: i for i, w in enumerate(ONES)} | {w: 10 * i for i, w in enumerate(TENS) if w != "_"}
NUMBER_WORD = r"(?:a hundred|one hundred|(?:%s)(?:-(?:%s))?)" % ("|".join(TENS[2:] + ONES), "|".join(ONES[1:10]))


def word_to_number(text: str) -> int:
    text = text.strip().lower()
    if text.isdigit():
        return int(text)
    if text in ("a hundred", "one hundred"):
        return 100
    total = 0
    for part in text.split("-"):
        total += WORD_VALUE[part]
    return total


def number_to_word(n: int) -> str:
    if n == 100:
        return "one hundred"
    if n < 20:
        return ONES[n]
    tens, ones = divmod(n, 10)
    return TENS[tens] + (f"-{ONES[ones]}" if ones else "")


# --- procedures attached to cards ---------------------------------------------

def _even(n):
    """The card: n things can be in two places, as many in one place as in the other."""
    return any(a == n - a for a in range(n + 1))


def _divide(a, b):
    q, r = divmod(a, b)
    return q if r == 0 else a / b


PROCEDURES = {          # predicate -> (number of inputs, procedure); a card id or a prime
    "concept:add": (2, lambda a, b: a + b),
    "concept:subtract": (2, lambda a, b: a - b),
    "concept:multiply": (2, lambda a, b: a * b),
    "concept:divide": (2, _divide),
    "concept:half": (1, lambda a: _divide(a, 2)),
    "concept:less": (2, min),
    "MORE": (2, max),
    "concept:even": (1, _even),
    "concept:odd": (1, lambda n: not _even(n)),
}


class Calculator:
    """Computes the statements of a situation whose predicate has a procedure."""

    def __init__(self, engine: Engine | None):
        self.engine = engine
        if engine:                           # every procedure belongs to a card of the graph
            missing = [p for p in PROCEDURES if p.startswith("concept:") and p[8:] not in engine.cards]
            assert not missing, f"procedures without a card: {missing}"

    @staticmethod
    def number(sg: Graphlet, value, thing: str | None = None) -> str:
        eid = sg.new_id("k")
        sg.ents[eid] = Ent(eid, "concept:number", name=str(value))
        if thing:
            sg.ents[eid].types.add(thing)
        return eid

    @staticmethod
    def value(sg: Graphlet, eid: str):
        name = sg.ents[eid].name
        return float(name) if "." in name else int(name)

    def compute(self, sg: Graphlet) -> list:
        """Fill `obj` (the number one can then say) of every computable statement."""
        made = []
        for st in list(sg.stmts.values()):
            if st.pred not in PROCEDURES or "obj" in st.args:
                continue
            arity, proc = PROCEDURES[st.pred]
            inputs = [st.args.get(r) for r in ("subj", "with")[:arity]]
            if any(i is None or sg.ents[i].head != "concept:number" for i in inputs):
                continue
            result = proc(*(self.value(sg, i) for i in inputs))
            if isinstance(result, bool):
                st.args["obj"] = self.number(sg, int(result))
            elif result in [self.value(sg, i) for i in inputs] and arity == 2 and st.pred in ("MORE", "concept:less"):
                st.args["obj"] = inputs[[self.value(sg, i) for i in inputs].index(result)]
            else:
                st.args["obj"] = self.number(sg, result)
            st.source = f"procedure:{st.pred.removeprefix('concept:')}"
            made.append(st.id)
        return made


# --- the reader: corpus questions -> situations -> answers --------------------

N = NUMBER_WORD
ASK = [  # (pattern, predicate, kind)
    (rf"^(?:what|how much) is ({N}) (?:plus|and) ({N})\?$", "concept:add", "number"),
    (rf"^(?:what|how much) is ({N}) minus ({N})\?$", "concept:subtract", "number"),
    (rf"^(?:what|how much) is ({N}) times ({N})\?$", "concept:multiply", "number"),
    (rf"^(?:what|how much) is ({N}) divided by ({N})\?$", "concept:divide", "number"),
    (rf"^what is half of ({N})\?$", "concept:half", "number"),
    (rf"^what is a quarter of ({N})\?$", "quarter", "number"),
    (rf"^which is greater, ({N}) or ({N})\?$", "MORE", "pick"),
    (rf"^which is smaller, ({N}) or ({N})\?$", "concept:less", "pick"),
    (rf"^is ({N}) an even or an odd number\?$", "concept:even", "parity"),
    (rf"^how many (\w+) do ({N}) \w+ and ({N}) \w+ make\?$", "concept:add", "things"),
]


def read_question(text: str):
    """A question -> (situation, the statement to answer, kind, noun) or None."""
    q = text.strip().lower()
    for pattern, pred, kind in ASK:
        m = re.match(pattern, q)
        if not m:
            continue
        sg = Graphlet()
        groups = list(m.groups())
        noun = groups.pop(0) if kind == "things" else None
        nums = [Calculator.number(sg, word_to_number(g), noun) for g in groups]
        if pred == "quarter":            # a quarter of a: the card divide, by four
            pred, nums = "concept:divide", nums + [Calculator.number(sg, 4)]
        args = {"subj": nums[0]} | ({"with": nums[1]} if len(nums) > 1 else {})
        sg.stmts["q"] = Stmt("q", pred, args, {}, source="question")
        return sg, "q", kind, noun
    return None


def answer_question(calc: Calculator, text: str) -> str | None:
    read = read_question(text)
    if not read:
        return None
    sg, sid, kind, noun = read
    calc.compute(sg)
    result = calc.value(sg, sg.stmts[sid].args["obj"])
    if kind == "parity":
        return "Even." if result else "Odd."
    if not float(result).is_integer():
        return f"{result}."
    word = number_to_word(int(result))
    if kind == "things":
        word += " " + noun
    return word[0].upper() + word[1:] + "."


# --- sequences: rule induction ------------------------------------------------

@dataclass
class Rule:
    shape: str
    params: tuple
    f: object                           # position (0-based, may be negative) -> value

    def at(self, i):
        return self.f(i)


def _int(x) -> bool:
    return abs(x - round(x)) < 1e-9


def candidates(xs: list, skip: int | None = None):
    """Every rule of every shape whose parameters some window of xs gives, simplest shape first.

    A window never contains position `skip` (the element suspected wrong).
    """
    n = len(xs)
    ok = [i for i in range(n) if i != skip]

    def pairs():
        return [(i, i + 1) for i in range(n - 1) if i in ok and i + 1 in ok]

    numeric = all(isinstance(x, (int, float)) for x in xs)
    if numeric:
        # step: x(i) = a + d·i        (card add / subtract)
        for i, j in pairs():
            d = xs[j] - xs[i]
            if d:
                a = xs[i] - d * i
                yield Rule("add" if d > 0 else "sub", (abs(d),), lambda k, a=a, d=d: a + d * k)
        # ratio: x(i) = a·r^i, r a whole number from 2   (card multiply)
        for i, j in pairs():
            if xs[i] and _int(xs[j] / xs[i]) and round(xs[j] / xs[i]) >= 2:
                r = round(xs[j] / xs[i])
                a = xs[i] / r ** i
                yield Rule("times", (r,), lambda k, a=a, r=r: a * r ** k)
        # growing step: differences d0, d0+1, d0+2 …
        for i, j in pairs():
            d0 = xs[j] - xs[i] - i
            a = xs[i] - d0 * i - i * (i - 1) // 2
            yield Rule("growing", (d0, d0 + 1, d0 + 2), lambda k, a=a, d0=d0: a + d0 * k + k * (k - 1) // 2)
        # squares of numbers in a row: x(i) = (b + i)²
        for i in ok:
            if xs[i] >= 0 and _int(math.sqrt(xs[i])):
                b = round(math.sqrt(xs[i])) - i
                yield Rule("squares", (b, b + 1, b + 2), lambda k, b=b: (b + k) ** 2)
        # the sum of the two before: from two neighbours, forwards and backwards
        for i, j in pairs():
            def fib(k, i=i, p=xs[i], q=xs[j]):
                vals = {i: p, i + 1: q}
                lo, hi = i, i + 1
                while k > hi:
                    hi += 1
                    vals[hi] = vals[hi - 1] + vals[hi - 2]
                while k < lo:
                    lo -= 1
                    vals[lo] = vals[lo + 2] - vals[lo + 1]
                return vals[k]
            yield Rule("sum2", (), fib)
        # two steps in turn: differences p, q, p, q …
        for i in range(n - 2):
            if {i, i + 1, i + 2} <= set(ok):
                p, q = xs[i + 1] - xs[i], xs[i + 2] - xs[i + 1]
                if i % 2:
                    p, q = q, p
                a = xs[i] - (i // 2) * (p + q) - (p if i % 2 else 0)
                yield Rule("alternate", (p, q),
                           lambda k, a=a, p=p, q=q: a + (k // 2) * (p + q) + (p if k % 2 else 0))
    else:
        # a repeating group: x(i) = unit[i mod p]
        for p in range(1, n):
            unit = xs[:p]
            if all(xs[i] == unit[i % p] for i in range(n)):
                yield Rule("groups", (p, " ".join(unit)), lambda k, unit=unit, p=p: unit[k % p])
                return


SHAPES = ["add", "sub", "times", "growing", "squares", "sum2", "alternate", "groups"]


def induce(xs: list, wrong: bool = False):
    """The simplest rule that fits every element; with wrong=True, all but exactly one.

    Returns (rule, index of the wrong element or None), or (None, None).
    """
    found = []
    for skip in (range(len(xs)) if wrong else [None]):
        for rule in candidates(xs, skip):
            miss = [i for i, x in enumerate(xs) if not _close(rule.at(i), x)]
            if (not wrong and not miss) or (wrong and miss == [skip]):
                found.append((SHAPES.index(rule.shape), rule, skip))
                break
    if not found:
        return None, None
    _, rule, skip = min(found, key=lambda x: x[0])
    return rule, skip


def _close(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) < 1e-9


def say_rule(rule: Rule, kind: str, templates: dict) -> str:
    if kind == "letters":
        d = rule.params[0]
        side = "after" if rule.shape == "add" else "before"
        return templates["letter_rules"][f"{side}{d}"]
    if rule.shape == "groups":
        return templates["groups"].format(n=rule.params[0], unit=rule.params[1])
    if rule.shape == "times":
        r = rule.params[0]
        if r in (2, 3):
            return templates["rules"]["double" if r == 2 else "triple"]
        return f"Each number is {r} times the one before."
    t = templates["rules"][rule.shape]
    if rule.shape in ("add", "sub"):
        return t.format(d=rule.params[0])
    if rule.shape in ("growing", "squares"):
        a, b, c = rule.params
        return t.format(a=a, b=b, c=c)
    if rule.shape == "alternate":
        return t.format(a=rule.params[0], b=rule.params[1])
    return t


def show(v) -> str:
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


def answer_sequence(text: str, templates: dict) -> list[tuple[str, str]]:
    """A sequence record's text -> [(question, answer)] for each of its questions."""
    intro, *rest = text.split("\n")
    m = re.match(r"These (numbers|letters|symbols) (?:should )?follow one rule(, but one of them is wrong)?: (.*)\.$",
                 intro)
    kind, wrong, items = m.group(1), bool(m.group(2)), m.group(3)
    raw = [s.strip() for s in (items.split(",") if kind != "symbols" else items.split())]
    if kind == "numbers":
        xs = [int(s) for s in raw]
    elif kind == "letters":
        xs = [ord(s) - ord("A") for s in raw]
    else:
        xs = raw
    rule, bad = induce(xs, wrong)

    def say(v):
        if kind == "letters":
            return chr(ord("A") + int(v)) if 0 <= v < 26 else "?"
        return show(v)

    out = []
    for q in [line[2:] for line in rest if line.startswith("> ")]:
        if rule is None:
            out.append((q, "No rule found."))
        elif "comes next" in q:
            out.append((q, say(rule.at(len(xs))) + "."))
        elif "before the first" in q:
            out.append((q, say(rule.at(-1)) + "."))
        elif "at position" in q:
            pos = int(re.search(r"position (\d+)", q).group(1))
            out.append((q, say(rule.at(pos - 1)) + "."))
        elif "does not follow" in q:
            out.append((q, say(xs[bad]) + "."))
        elif "should that number be" in q:
            out.append((q, say(rule.at(bad)) + "."))
        elif "rule" in q:
            out.append((q, say_rule(rule, kind, templates)))
        else:
            out.append((q, "?"))
    return out


def templates() -> dict:
    from nsm.core import yamlio
    g = yamlio.loads((REPO / "nsm/langs/en/grammar.yaml").read_text(encoding="utf-8"))
    return g[0]["sequence"]


# --- Fibonacci by spreading activation -----------------------------------------

def fib_by_activation(steps: int) -> list[int]:
    """Two nodes, A and B; edges A→A, B→A, A→B of weight 1; activation spreads without decay.

    a(t+1) = W·a(t). The activation of A after t steps is F(t+1): the graph's
    structure holds the rule, propagation runs it, the activations hold the state.
    """
    edges = {("A", "A"): 1, ("B", "A"): 1, ("A", "B"): 1}
    act = {"A": 1, "B": 0}
    seen = []
    for _ in range(steps):
        seen.append(act["B"])
        nxt = defaultdict(int)
        for (src, dst), w in edges.items():
            nxt[dst] += w * act[src]
        act = dict(nxt)
    return seen


# --- evaluation on the corpus -------------------------------------------------

def records(kind: str):
    from nsm.core import yamlio
    for r in yamlio.loads((REPO / "datasets/en/records.yaml").read_text(encoding="utf-8")):
        if r["type"] == kind:
            yield r


def qa(text: str):
    return re.findall(r"^> (.*)\n< (.*)$", text, re.M)


def norm(s: str) -> str:
    return s.strip().rstrip(".").lower()


def evaluate(verbose: int = 5) -> dict:
    calc = Calculator(Engine())
    tpl = templates()
    score: dict = defaultdict(Counter)
    fails: dict = defaultdict(list)

    for r in records("arithmetic"):
        for q, want in qa(r["text"]):
            got = answer_question(calc, q)
            key = "arithmetic: " + (_kind(q) if got else "not read")
            score[key]["n"] += 1
            if got is not None and norm(got) == norm(want):
                score[key]["ok"] += 1
            else:
                fails[key].append((q, want, got))

    for r in records("sequence"):
        kind = r["text"].split()[1]
        wrong = "wrong" in r["text"].split("\n")[0]
        got = answer_sequence(r["text"], tpl)
        for (q, want), (_, ans) in zip(qa(r["text"]), got):
            what = "rule" if q.startswith("What rule") else "value"
            key = f"sequence: {kind}{' (one wrong)' if wrong else ''}, {what}"
            score[key]["n"] += 1
            if norm(ans) == norm(want):
                score[key]["ok"] += 1
            else:
                fails[key].append((r["text"].split("\n")[0] + " " + q, want, ans))

    total = Counter()
    for key in sorted(score):
        s = score[key]
        total.update(s)
        print(f"{key:48} {s['ok']:5} / {s['n']:<5} {100 * s['ok'] / s['n']:6.1f} %")
        for f in fails[key][:verbose]:
            print(f"      ✗ {f[0]}  want {f[1]!r}, got {f[2]!r}")
    print(f"{'all':48} {total['ok']:5} / {total['n']:<5} {100 * total['ok'] / total['n']:6.1f} %")
    return {k: dict(v) for k, v in score.items()}


def _kind(q: str) -> str:
    q = q.lower()
    for word, name in (("plus", "add"), (" and ", "add"), ("minus", "subtract"), ("times", "multiply"),
                       ("divided", "divide"), ("half", "half"), ("quarter", "quarter"), ("greater", "greater"),
                       ("smaller", "smaller"), ("even", "even/odd")):
        if word in q:
            return "things" if q.startswith("how many") else name
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("text")
    sub.add_parser("eval")
    f = sub.add_parser("fib")
    f.add_argument("n", type=int)
    args = ap.parse_args()
    if args.cmd == "eval":
        evaluate()
    elif args.cmd == "fib":
        print(fib_by_activation(args.n))
    else:
        text = args.text
        if text.startswith("These "):
            intro, _, qs = text.partition(". ")
            body = intro + ".\n" + "\n".join("> " + q.strip() + ("" if q.strip().endswith("?") else "?")
                                             for q in re.split(r"(?<=\?)\s*", qs) if q.strip())
            for q, ans in answer_sequence(body, templates()):
                print(f"> {q}\n< {ans}")
        else:
            calc = Calculator(Engine())
            print(answer_question(calc, text) or "I cannot read this question.")


if __name__ == "__main__":
    main()
