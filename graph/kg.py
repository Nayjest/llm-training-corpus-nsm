"""A generic rule engine: every capability is data (graph/knowledge/*.kg), none is code.

The engine knows how to do only five things:

* hold facts: tuples like `succ 3 4`, `sym t1 "b"`, `digit n7 0 4`;
* match a rule's conditions against them, with variables (`?x`), negation
  (`not …`, stratified) and identity tests (`same ?a ?b`, `differ ?a ?b`);
* add a rule's conclusions, creating new nodes when a rule says `new ?x`
  (one node per distinct match, so rules can build rows, numbers, answers);
* read a question with a template from the data, turning each placeholder
  into a row of tokens (`first`, `next`, `last`, `sym`);
* say the parts of an answer (`say ?q 1 ?row`) in order.

It has no arithmetic, no alphabet, no notion of mirror images. Addition is
digit facts plus rules (knowledge/numbers.kg); reflecting a word is a table
of mirror glyphs plus rules that walk a row backwards (knowledge/reflect.kg).
A new capability is a new .kg file: this file does not change.

    python graph/kg.py ask "What is seventy-four plus nineteen?"
    python graph/kg.py ask "Reflect bad horizontally."
    python graph/kg.py ask "..." --why            # the facts that made the answer
    python graph/kg.py eval                       # corpus questions the knowledge covers
    python graph/kg.py stats                      # what the knowledge holds

The .kg format:

    # a comment
    fact succ 0 1                       one fact
    facts mirror: b d | d b | p q       several facts of one predicate
    chain succ: 0 1 2 3 4 5 6 7 8 9     succ 0 1, succ 1 2, …
    rule name:                          a rule: conditions, then conclusions
      if   add ?q ?a ?b
           numof ?a ?x
           not haswdig ?n ?p
           differ ?x ?y
      then new ?r
           sumof ?q ?r
    ask "What is {a:words} plus {b:words}?" => add a b
    ask "Reflect {x:chars} horizontally." => reflect x | as-is

Placeholders: {name:chars} one token per character, {name:words} one per word
(split at spaces and hyphens, lower case), {name:word} a single token. The
question becomes a node with a goal tuple (`add q ra rb`); the answer is
whatever the rules `say` about it. `| as-is` keeps the answer's case and
leaves off the final period.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
KNOWLEDGE = HERE / "knowledge"
BUILTINS = {"same", "differ"}


# --- the language -----------------------------------------------------------------

@dataclass(frozen=True)
class Atom:
    pred: str
    args: tuple
    neg: bool = False

    def vars(self) -> set:
        return {a for a in self.args if is_var(a)}


@dataclass
class Rule:
    name: str
    body: list
    head: list
    new: list
    source: str


@dataclass
class Template:
    text: str
    regex: re.Pattern
    slots: list                       # (name, kind)
    goal: tuple                       # (pred, slot names or constants)
    as_is: bool
    source: str


def is_var(x) -> bool:
    return isinstance(x, str) and x.startswith("?")


@dataclass
class Knowledge:
    facts: list = field(default_factory=list)          # (pred, args)
    rules: list = field(default_factory=list)
    templates: list = field(default_factory=list)
    files: list = field(default_factory=list)


def tokens(line: str) -> list:
    return shlex.split(line, posix=True)


def parse(text: str, source: str, kb: Knowledge) -> None:
    lines = text.splitlines()
    i = 0
    anon = 0
    while i < len(lines):
        raw = lines[i].split(" #")[0] if not lines[i].lstrip().startswith("#") else ""
        line = raw.strip()
        i += 1
        if not line:
            continue
        if line.startswith("fact "):
            t = tokens(line[5:])
            kb.facts.append((t[0], tuple(t[1:])))
        elif line.startswith("facts "):
            pred, _, rest = line[6:].partition(":")
            for group in rest.split("|"):
                if group.strip():
                    kb.facts.append((pred.strip(), tuple(tokens(group))))
        elif line.startswith("chain "):
            pred, _, rest = line[6:].partition(":")
            items = tokens(rest)
            for a, b in zip(items, items[1:]):
                kb.facts.append((pred.strip(), (a, b)))
        elif line.startswith("rule "):
            name = line[5:].rstrip(":").strip()
            body, head, new, mode = [], [], [], None
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                part = lines[i].split(" #")[0].strip()
                i += 1
                if not part or part.startswith("#"):
                    continue
                if part.startswith("if "):
                    mode, part = "if", part[3:].strip()
                elif part.startswith("then "):
                    mode, part = "then", part[5:].strip()
                t = tokens(part)
                fixed = []
                for x in t:                                  # ?_ is a fresh variable each time
                    if x == "?_":
                        anon += 1
                        x = f"?_{anon}"
                    fixed.append(x)
                t = fixed
                if mode == "if":
                    neg = t[0] == "not"
                    if neg:
                        t = t[1:]
                    body.append(Atom(t[0], tuple(t[1:]), neg))
                elif mode == "then":
                    if t[0] == "new":
                        new += t[1:]
                    else:
                        head.append(Atom(t[0], tuple(t[1:])))
                else:
                    raise SyntaxError(f"{source}: rule {name}: a line before 'if': {part}")
            kb.rules.append(Rule(name, body, head, new, source))
        elif line.startswith("ask "):
            m = re.match(r'ask\s+"(.*)"\s*=>\s*(.*)$', line)
            if not m:
                raise SyntaxError(f"{source}: cannot read: {line}")
            text, goal = m.groups()
            as_is = False
            if "|" in goal:
                goal, opts = goal.split("|", 1)
                as_is = "as-is" in opts
            slots = re.findall(r"\{(\w+):(\w+)\}", text)
            pattern = ""
            for piece in re.split(r"(\{\w+:\w+\})", text):
                m2 = re.fullmatch(r"\{(\w+):(\w+)\}", piece)
                if m2:
                    pattern += r"(\S+)" if m2.group(2) == "word" else r"(.+?)"
                else:
                    pattern += re.escape(piece)
            g = tokens(goal)
            kb.templates.append(Template(text, re.compile(pattern + r"$", re.I), slots, (g[0], tuple(g[1:])),
                                         as_is, source))
        else:
            raise SyntaxError(f"{source}: cannot read: {line}")


def load(folder: Path = KNOWLEDGE, extra=()) -> Knowledge:
    kb = Knowledge()
    for path in sorted(folder.glob("*.kg")) + [Path(p) for p in extra]:
        parse(path.read_text(encoding="utf-8"), path.name, kb)
        kb.files.append(path.name)
    return kb


# --- facts ------------------------------------------------------------------------

class Store:
    def __init__(self):
        self.by_pred: dict = defaultdict(set)
        self.index: dict = defaultdict(set)
        self.skolem: dict = {}
        self.why: dict = {}                       # fact -> (rule, facts it came from)
        self.count = 0

    def copy(self) -> "Store":
        s = Store()
        s.by_pred = defaultdict(set, {k: set(v) for k, v in self.by_pred.items()})
        s.index = defaultdict(set, {k: set(v) for k, v in self.index.items()})
        s.skolem = dict(self.skolem)
        s.why = dict(self.why)
        s.count = self.count
        return s

    def add(self, pred: str, args: tuple) -> bool:
        if args in self.by_pred[pred]:
            return False
        self.by_pred[pred].add(args)
        for i, a in enumerate(args):
            self.index[(pred, i, a)].add(args)
        return True

    def has(self, pred, args) -> bool:
        return args in self.by_pred.get(pred, ())

    def candidates(self, pred: str, args: tuple, b: dict):
        best = None
        for i, a in enumerate(args):
            v = b.get(a, a) if is_var(a) else a
            if is_var(v):
                continue
            s = self.index.get((pred, i, v), set())
            if best is None or len(s) < len(best):
                best = s
                if not best:
                    return ()
        return self.by_pred.get(pred, ()) if best is None else best

    def fresh(self, prefix: str = "n") -> str:
        self.count += 1
        return f"{prefix}{self.count}"


def unify(args: tuple, values: tuple, b: dict):
    if len(args) != len(values):
        return None
    b2 = None
    for a, v in zip(args, values):
        if is_var(a):
            cur = (b2 or b).get(a)
            if cur is None:
                if b2 is None:
                    b2 = dict(b)
                b2[a] = v
            elif cur != v:
                return None
        elif a != v:
            return None
    return b2 if b2 is not None else b


# --- the engine -------------------------------------------------------------------

class KG:
    def __init__(self, kb: Knowledge | None = None):
        self.kb = kb or load()
        self.strata = self._stratify()
        self.base = Store()
        for pred, args in self.kb.facts:
            self.base.add(pred, args)
        self._run(self.base, {p: set(v) for p, v in self.base.by_pred.items()})

    # stratified negation: a rule that says `not p` runs after every rule concluding p.
    # A rule runs in the stratum its conditions need; what it concludes is ready from then on.
    def _stratify(self) -> list:
        level = defaultdict(int)
        heads = {a.pred for r in self.kb.rules for a in r.head}

        def need(r):
            return max((level[a.pred] + (1 if a.neg and a.pred in heads else 0)
                        for a in r.body if a.pred not in BUILTINS), default=0)

        for _ in range(len(heads) + 2):
            changed = False
            for r in self.kb.rules:
                n = need(r)
                for h in r.head:
                    if level[h.pred] < n:
                        level[h.pred] = n
                        changed = True
            if not changed:
                break
        else:
            raise ValueError("a cycle through negation: the knowledge has no stratified reading")
        strata = defaultdict(list)
        for r in self.kb.rules:
            strata[need(r)].append(r)
        return [strata[k] for k in sorted(strata)]

    def _solve(self, store: Store, atoms: list, b: dict, delta_atom=None, delta=None):
        """All bindings that satisfy atoms; delta_atom, if given, must match a tuple of delta."""
        if delta_atom is not None:
            for values in delta.get(delta_atom.pred, ()):
                b2 = unify(delta_atom.args, values, b)
                if b2 is not None:
                    yield from self._solve(store, [a for a in atoms if a is not delta_atom], b2)
            return
        if not atoms:
            yield b
            return
        # the positive atom with the fewest candidates next; tests once their variables are bound
        ready = [a for a in atoms if (a.neg or a.pred in BUILTINS) and all(not is_var(x) or x in b for x in a.args)]
        if ready:
            a = ready[0]
            rest = [x for x in atoms if x is not a]
            vals = tuple(b.get(x, x) if is_var(x) else x for x in a.args)
            if a.pred == "same":
                ok = vals[0] == vals[1]
            elif a.pred == "differ":
                ok = vals[0] != vals[1]
            else:
                ok = not store.has(a.pred, vals)
            if ok:
                yield from self._solve(store, rest, b)
            return
        positive = [a for a in atoms if not a.neg and a.pred not in BUILTINS]
        if not positive:
            raise ValueError(f"unbound variables in {atoms}")
        a = min(positive, key=lambda x: len(store.candidates(x.pred, x.args, b)))
        rest = [x for x in atoms if x is not a]
        for values in list(store.candidates(a.pred, a.args, b)):
            b2 = unify(a.args, values, b)
            if b2 is not None:
                yield from self._solve(store, rest, b2)

    def _fire(self, store: Store, rule: Rule, b: dict, out: dict) -> None:
        if rule.new:
            key = (rule.name, tuple(sorted((k, v) for k, v in b.items() if not k.startswith("?_"))))
            made = store.skolem.get(key)
            if made is None:
                made = {v: store.fresh() for v in rule.new}
                store.skolem[key] = made
            b = {**b, **made}
        used = tuple((a.pred, tuple(b.get(x, x) for x in a.args)) for a in rule.body
                     if not a.neg and a.pred not in BUILTINS)
        for h in rule.head:
            args = tuple(b.get(x, x) for x in h.args)
            if any(is_var(x) for x in args):
                raise ValueError(f"rule {rule.name} ({rule.source}): {h.pred} has an unbound variable")
            if store.add(h.pred, args):
                out[h.pred].add(args)
                store.why[(h.pred, args)] = (rule.name, used)

    def _run(self, store: Store, delta: dict) -> None:
        """Semi-naive evaluation, stratum by stratum; `delta` holds the facts new to this run."""
        fresh_all = defaultdict(set, {p: set(v) for p, v in delta.items()})
        for rules in self.strata:
            d = {p: set(v) for p, v in fresh_all.items()}
            while d:
                out = defaultdict(set)
                for r in rules:
                    for a in r.body:
                        if a.neg or a.pred in BUILTINS or a.pred not in d:
                            continue
                        for b in list(self._solve(store, r.body, {}, a, d)):
                            self._fire(store, r, b, out)
                d = {p: v for p, v in out.items() if v}
                for p, v in d.items():
                    fresh_all[p] |= v

    # --- questions ---------------------------------------------------------------

    def read(self, text: str):
        """(store, question node, template, new facts) for each template that reads text, in file order."""
        text = " ".join(text.split())
        for t in self.kb.templates:
            m = t.regex.match(text)
            if not m:
                continue
            store = self.base.copy()
            new = defaultdict(set)

            def add(pred, *args):
                if store.add(pred, args):
                    new[pred].add(args)

            q = store.fresh("q")
            add("question", q)
            slots = {}
            for (name, kind), value in zip(t.slots, m.groups()):
                if kind == "chars":
                    toks = list(value)
                elif kind == "words":
                    toks = [w for w in re.split(r"[ \-]", value.lower()) if w]
                else:
                    toks = [value.lower()]
                row = store.fresh("r")
                add("row", row)
                prev = None
                for k, tok in enumerate(toks):
                    node = store.fresh("t")
                    add("sym", node, tok)
                    if prev is None:
                        add("first", row, node)
                    else:
                        add("next", prev, node)
                    prev = node
                add("last", row, prev)
                slots[name] = row
            pred, args = t.goal
            add(pred, q, *(slots.get(a, a) for a in args))
            yield store, q, t, new

    def ask(self, text: str):
        """The answer, or None when no template reads the question or no rule says anything."""
        for store, q, t, new in self.read(text):
            self._run(store, new)
            answer = self._answer(store, q, t)
            if answer is not None:
                self.last = store, q
                return answer
        self.last = None
        return None

    def _answer(self, store: Store, q: str, t: Template):
        parts = sorted((int(i), x) for i, x in [(a[1], a[2]) for a in store.by_pred.get("say", ()) if a[0] == q])
        if not parts or len({i for i, _ in parts}) < len(parts):
            return None                          # nothing said, or two different things in one place
        out = []
        for _, x in parts:
            text = self.say_row(store, x)
            if text is None:
                return None
            out.append(text)
        answer = "".join(out)
        if t.as_is:
            return answer
        return answer[:1].upper() + answer[1:] + "."

    @staticmethod
    def say_row(store: Store, x: str):
        if not store.has("row", (x,)):
            return x
        first = [a[1] for a in store.index.get(("first", 0, x), ())]
        last = [a[1] for a in store.index.get(("last", 0, x), ())]
        if not first or not last:
            return None                          # an unfinished row: no answer
        node, toks = first[0], []
        for _ in range(10_000):
            toks += [a[1] for a in store.index.get(("sym", 0, node), ())][:1]
            if node == last[0]:
                return "".join(toks)
            nxt = [a[1] for a in store.index.get(("next", 0, node), ())]
            if not nxt:
                return None
            node = nxt[0]
        return None

    def why(self, text: str) -> list[str]:
        """The rules that led to the answer, the answer first."""
        if self.ask(text) is None:
            return []
        store, q = self.last
        lines, seen = [], set()
        todo = [("say", a) for a in store.by_pred.get("say", ()) if a[0] == q]
        while todo and len(lines) < 40:
            fact = todo.pop(0)
            if fact in seen or fact not in store.why:
                continue
            seen.add(fact)
            rule, used = store.why[fact]
            lines.append(f"{fact[0]} {' '.join(fact[1])}   <- rule {rule}")
            todo += [u for u in used if u[0] not in ("first", "next", "last", "sym", "row", "question")]
        return lines


# --- the corpus -------------------------------------------------------------------

def evaluate(kg: KG, verbose: int = 3) -> dict:
    sys.path.insert(0, str(HERE.parent))
    from nsm.core import yamlio
    recs = yamlio.loads((HERE.parent / "datasets/en/records.yaml").read_text(encoding="utf-8"))
    score: dict = defaultdict(lambda: [0, 0, 0])          # read, right, total
    fails = defaultdict(list)
    t0 = time.perf_counter()
    for r in recs:
        if r["type"] != "arithmetic":
            continue
        for q, want in re.findall(r"^> (.*)\n< (.*)$", r["text"], re.M):
            kind = _kind(q)
            got = kg.ask(q)
            s = score[kind]
            s[2] += 1
            if got is not None:
                s[0] += 1
                if got.rstrip(".").lower() == want.rstrip(".").lower():
                    s[1] += 1
                else:
                    fails[kind].append((q, want, got))
    ms = (time.perf_counter() - t0) * 1000
    tot = [0, 0, 0]
    for k in sorted(score):
        s = score[k]
        tot = [x + y for x, y in zip(tot, s)]
        print(f"  {k:10} answered {s[0]:4} / {s[2]:<4} right {s[1]:4} / {s[0]:<4}")
        for f in fails[k][:verbose]:
            print(f"      ✗ {f[0]}  want {f[1]!r}, got {f[2]!r}")
    print(f"  {'all':10} answered {tot[0]:4} / {tot[2]:<4} right {tot[1]:4} / {tot[0]:<4}   "
          f"({ms / max(tot[2], 1):.1f} ms per question)")
    return {k: tuple(v) for k, v in score.items()}


def _kind(q: str) -> str:
    q = q.lower()
    for word, name in (("how many", "things"), ("plus", "add"), (" and ", "add"), ("minus", "subtract"),
                       ("times", "multiply"), ("divided", "divide"), ("half", "half"), ("quarter", "quarter"),
                       ("greater", "greater"), ("smaller", "smaller"), ("even", "even/odd")):
        if word in q:
            return name
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("text")
    a.add_argument("--why", action="store_true")
    a.add_argument("--with", dest="extra", action="append", default=[], help="another .kg file to load")
    e = sub.add_parser("eval")
    e.add_argument("--with", dest="extra", action="append", default=[])
    s = sub.add_parser("stats")
    s.add_argument("--with", dest="extra", action="append", default=[])
    args = ap.parse_args()
    kg = KG(load(extra=args.extra))
    if args.cmd == "ask":
        ans = kg.ask(args.text)
        print(ans if ans is not None else "(no answer: no template reads it, or the knowledge says nothing)")
        if args.why:
            for line in kg.why(args.text):
                print("   ", line)
    elif args.cmd == "eval":
        evaluate(kg)
    else:
        facts = defaultdict(int)
        for p, _ in kg.kb.facts:
            facts[p] += 1
        print(f"files: {', '.join(kg.kb.files)}")
        print(f"{len(kg.kb.facts)} facts, {len(kg.kb.rules)} rules, {len(kg.kb.templates)} question templates, "
              f"{len(kg.strata)} strata; {sum(len(v) for v in kg.base.by_pred.values())} facts after saturation")


if __name__ == "__main__":
    main()
