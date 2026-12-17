"""A generic rule engine: every capability is data (graph/knowledge/*.kg), none is code.

The kernel knows how to:

* hold facts, each with a weight in (0, 1] (how far it is believed) and a
  context (the world, or a supposed world that inherits from another);
* match a rule's conditions, with variables (`?x`), negation (`not …`,
  stratified) and identity tests (`same ?a ?b`, `differ ?a ?b`);
* match a *soft* rule's conditions in part: parts of different weight, each
  matched or missing, the best binding scored by the weight it covers;
* add a rule's conclusions with the weight of what it used, creating new
  nodes when a rule says `new ?x` (one node per distinct match);
* read a question with a template from the data, turning each placeholder
  into a row of tokens (`first`, `next`, `last`, `sym`), a node, or a phrase
  read by a small grammar of `phrase` templates;
* turn rules described by facts (a theory told in sentences) into rules (laws);
* try a supposition apart, in a copy, and say whether a fact follows (trials);
* search for the steps that reach a goal, given actions described by facts (plans);
* learn facts and laws from examples: rules propose them, the examples decide (induction);
* say the parts of an answer (`say ?q 1 ?row`) in order.

It has no arithmetic, no alphabet, no notion of mirror images or of anger:
those are rules in knowledge/*.kg. A new capability is a new .kg file.

    python graph/kg.py ask "What is seventy-four plus nineteen?"
    python graph/kg.py ask "Reflect box horizontally."
    python graph/kg.py ask "..." --why            # the facts that made the answer
    python graph/kg.py story "Mary went to the kitchen. Where is Mary?"
    python graph/kg.py story "Red things are nice. Bob is red." "Bob is nice." --fact "assume open"
    python graph/kg.py learn examples.txt --forget compose   # facts or laws, learnt from examples
    python graph/kg.py eval                       # corpus questions the knowledge covers
    python graph/kg.py stats                      # what the knowledge holds

The .kg format:

    # a comment
    fact succ 0 1                       one fact (weight 1, in the world)
    fact likes tom tea @0.7             a fact believed at 0.7
    fact in dream flies tom             a fact in another context
    facts mirror: b d | d b | p q       several facts of one predicate
    chain succ: 0 1 2 3 4 5 6 7 8 9     succ 0 1, succ 1 2, …
    rule name (0.9):                    a rule; its conclusions get 0.9 × the weights it used
      if   add ?q ?a ?b
           numof ?a ?x
           not haswdig ?n ?p
           differ ?x ?y
      then new ?r
           sumof ?q ?r
           liked ?x @0.5                a conclusion at half the weight
           in ?c seen ?x                a conclusion in context ?c
      make sym ?r ok                    what a new node is: weight 1, skipped for a node that existed
    ask "What is {a:words} plus {b:words}?" => add a b
    ask "Reflect {x:chars} horizontally." => reflect x | as-is

A soft rule says `min` and matches parts (graded pattern matching):

    rule angry (0.9) min 0.75:
      if   differ ?X ?Y                 checked whenever both are bound
      prefer                            bind these if they are there; no score
           plays ?f Y ?Y
      part 1.0                          a part: matched whole, or missing
           pred ?s FEEL
           isa ?X SOMEONE               a fact's weight lowers the part's score
      maybe 0.8                         inside the part: missing costs ×0.8, but if the
           role ?s obj ?o               first condition holds for ?s (whatever ?o) the rest must too
           isa ?o SOMETHING
      part 0.5
           link ?s BECAUSE ?t
      need ?X                           no conclusion unless ?X is bound
      reuse                             before making ?s2 new: an existing node that fits
           pred ?s2 FEEL
           role ?s2 subj ?X
      then asserted ?s2                 unbound ?s2: a new node per match
      make pred ?s2 FEEL

The score is the weight of the matched parts over the weight of all parts;
the rule concludes with (its weight × score) when the score reaches `min`.

Contexts: every condition and conclusion is about the rule's context unless it
says `in ?c`. Rules hold in every context. `context ?c ?parent` makes ?c see
everything ?parent holds, now and later (a supposition, a dream, a plan), and
nothing ?c adds goes back to ?parent.

Placeholders: {name:chars} one token per character, {name:words} one per word
(split at spaces and hyphens, lower case), {name:word} a single token. The
question becomes a node with a goal tuple (`add q ra rb`); the answer is
whatever the rules `say` about it. `| as-is` keeps the answer's case and
leaves off the final period; `| set` says everything said at one place.
{name:id} and {name:name} are nodes ("bald eagle" -> bald-eagle); {v:lemma},
where `lemma` is a predicate of the knowledge, reads only a word it has facts
about. {c:clause}, where `clause` is the category of `phrase` templates, is a
phrase: a new node, with what its template says of it ($ is the node):

    phrase quals "{i:qual} and {r:quals}" => item $ i ; rest $ r
    read "If {c:clauses} then {d:clauses}." => law-said $t ; law-when $t c ; law-so $t d
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
import time
from collections import ChainMap, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
KNOWLEDGE = HERE / "knowledge"
BUILTINS = {"same", "differ"}
WORLD = "world"
CTX = "?@"                      # the context a rule is applied in
MIN_WEIGHT = 0.01               # weaker conclusions are dropped
CAP = 64                        # most ways one soft part is matched before the search moves on


# --- the language -----------------------------------------------------------------

@dataclass(frozen=True)
class Atom:
    pred: str
    args: tuple                 # the context first, except for same/differ
    neg: bool = False
    w: str | None = None        # a conclusion's own factor: "0.5" or "?w"

    def vars(self) -> set:
        return {a for a in self.args if is_var(a)}


@dataclass
class Part:
    weight: float
    atoms: list
    maybes: list = field(default_factory=list)      # (penalty, atoms)
    prefer: bool = False
    bound: bool = False                              # counts only if its variables are already bound


@dataclass
class Rule:
    name: str
    body: list
    head: list
    new: list
    source: str
    weight: float = 1.0
    make: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    checks: list = field(default_factory=list)      # soft rules: same/differ, tested once bound
    need: list = field(default_factory=list)
    reuse: list = field(default_factory=list)       # soft: atom lists that bind a conclusion to what exists
    min: float | None = None                         # None: a hard rule
    gate: bool = False                               # soft: the score only decides whether it concludes
    line: int = 0                                    # where it starts in its source (1-based; 0: not from a file)

    def atoms(self):
        yield from self.body
        yield from self.checks
        for p in self.parts:
            yield from p.atoms
            for _, m in p.maybes:
                yield from m

    def preds(self) -> set:
        return {a.pred for a in self.atoms()}

    def head_vars(self) -> set:
        if not hasattr(self, "_head_vars"):
            self._head_vars = {v for a in self.head + self.make for v in a.vars()}
        return self._head_vars


@dataclass
class Template:
    text: str
    regex: re.Pattern
    slots: list                       # (name, kind)
    goals: list                       # [(pred, slot names or constants)]; $t is the time of the sentence
    as_is: bool
    source: str
    kind: str = "ask"                 # ask: a question; read: a sentence of a story; phrase: a part of one
    pieces: list = field(default_factory=list)  # ("lit", text) | ("alt", options) | ("slot", name, kind)
    cat: str | None = None            # a phrase's category: what a slot of that kind is read with
    as_set: bool = False              # the answer is a set: what is said at one place, in sorted order
    line: int = 0                     # its line in its source (1-based)


def is_var(x) -> bool:
    return x[:1] == "?" if x.__class__ is str else False


@dataclass
class Knowledge:
    facts: list = field(default_factory=list)          # (pred, args with context, weight)
    rules: list = field(default_factory=list)
    templates: list = field(default_factory=list)
    files: list = field(default_factory=list)


_ODD_SPACE = re.compile(r"[^\S \t\r\n]")


def tokens(line: str) -> list:
    if "'" in line or '"' in line or "\\" in line or _ODD_SPACE.search(line):
        return shlex.split(line, posix=True)
    return line.split()


def _weight(t: list):
    """Split a trailing @w off a token list."""
    if t and t[-1].startswith("@") and len(t[-1]) > 1:
        return t[:-1], t[-1][1:]
    return t, None


def _fact(t: list, pred: str | None = None):
    t, w = _weight(t)
    ctx = WORLD
    if t and t[0] == "in":
        ctx, t = t[1], t[2:]
    if pred is None:
        pred, t = t[0], t[1:]
    return pred, (ctx, *t), float(w) if w else 1.0


def _atom(t: list, default_ctx: str = CTX) -> Atom:
    t, w = _weight(t)
    neg = t[0] == "not"
    if neg:
        t = t[1:]
    ctx = default_ctx
    if t[0] == "in":
        ctx, t = t[1], t[2:]
    if t[0] in BUILTINS:
        return Atom(t[0], tuple(t[1:]), neg)
    return Atom(t[0], (ctx, *t[1:]), neg, w)


SLOT = {"word": r"(\S+)", "id": r"([\w'-]+)", "name": r"([\w' -]+?)"}
HEADER = re.compile(r"rule\s+(\S+?)\s*(?:\(([\d.]+)\))?\s*(?:min\s+([\d.]+))?\s*(gate)?\s*:$")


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
            kb.facts.append(_fact(tokens(line[5:])))
        elif line.startswith("facts "):
            pred, _, rest = line[6:].partition(":")
            for group in rest.split("|"):
                if group.strip():
                    kb.facts.append(_fact(tokens(group), pred.strip()))
        elif line.startswith("chain "):
            pred, _, rest = line[6:].partition(":")
            items = tokens(rest)
            for a, b in zip(items, items[1:]):
                kb.facts.append((pred.strip(), (WORLD, a, b), 1.0))
        elif line.startswith("rule "):
            m = HEADER.match(line)
            if not m:
                raise SyntaxError(f"{source}: cannot read the rule header: {line}")
            rule = Rule(m.group(1), [], [], [], source, float(m.group(2) or 1.0),
                        min=float(m.group(3)) if m.group(3) else None, gate=bool(m.group(4)), line=i)
            mode, part = None, None
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                text_ = lines[i].split(" #")[0].strip()
                i += 1
                if not text_ or text_.startswith("#"):
                    continue
                t = tokens(text_)
                fixed = []
                for x in t:                                  # ?_ is a fresh variable each time
                    if x == "?_":
                        anon += 1
                        x = f"?_{anon}"
                    fixed.append(x)
                t = fixed
                key = t[0]
                if key in ("if", "then", "make"):
                    mode, t = key, t[1:]
                elif key == "part":
                    part = Part(float(t[1]), [])
                    t = t[2:]
                    if t[:1] == ["bound"]:
                        part.bound, t = True, t[1:]
                    rule.parts.append(part)
                    mode = "part"
                elif key == "maybe":
                    if part is None or part.prefer:
                        raise SyntaxError(f"{source}: rule {rule.name}: 'maybe' outside a part")
                    part.maybes.append((float(t[1]), []))
                    mode, t = "maybe", t[2:]
                elif key == "prefer":
                    part = Part(0.0, [], prefer=True)
                    rule.parts.append(part)
                    mode, t = "part", t[1:]
                elif key == "reuse":
                    rule.reuse.append([])
                    mode, t = "reuse", t[1:]
                elif key in ("need", "new"):
                    getattr(rule, key).extend(t[1:])
                    continue
                if not t:
                    continue
                if t[0] == "new" and mode == "then":
                    rule.new += t[1:]
                    continue
                atom = _atom(t)
                if mode == "if":
                    (rule.checks if rule.min is not None and atom.pred in BUILTINS else rule.body).append(atom)
                elif mode == "then":
                    rule.head.append(atom)
                elif mode == "make":
                    rule.make.append(atom)
                elif mode == "part":
                    part.atoms.append(atom)
                elif mode == "maybe":
                    part.maybes[-1][1].append(atom)
                elif mode == "reuse":
                    rule.reuse[-1].append(atom)
                else:
                    raise SyntaxError(f"{source}: rule {rule.name}: a line before 'if': {text_}")
            if rule.parts and rule.min is None:
                rule.min = 0.0
            if rule.min is not None:
                rule.parts.sort(key=lambda p: not p.prefer)          # preferred bindings first
            kb.rules.append(rule)
        elif line.startswith(("ask ", "read ", "phrase ")):
            m = re.match(r'(ask|read|phrase(?:\s+[\w-]+)?)\s+"(.*)"\s*=>\s*(.*)$', line)
            if not m:
                raise SyntaxError(f"{source}: cannot read: {line}")
            head, text_, goal = m.groups()
            kind, *cat = head.split()
            if (kind == "phrase") != bool(cat):
                raise SyntaxError(f"{source}: `phrase <category>`, `ask` or `read`: {line}")
            cat = cat[0] if cat else None
            as_is = as_set = False
            if "|" in goal:
                goal, opts = goal.split("|", 1)
                as_is = "as-is" in opts
                as_set = "set" in opts.split()
            slots = re.findall(r"\{(\w+):([\w-]+)\}", text_)
            pattern, pieces = "", []
            for piece in re.split(r"(\{\w+:[\w-]+\}|\[[^\]]*\])", text_):
                m2 = re.fullmatch(r"\{(\w+):([\w-]+)\}", piece)
                if m2:
                    pattern += SLOT.get(m2.group(2), r"(.+?)")
                    pieces.append(("slot", m2.group(1), m2.group(2)))
                elif piece[:1] == "[":                           # [a|b|] one of these words, or none
                    pattern += "(?:" + "|".join(map(re.escape, piece[1:-1].split("|"))) + ")"
                    pieces.append(("alt", piece[1:-1].split("|")))
                elif piece:
                    pattern += re.escape(piece)
                    pieces.append(("lit", piece))
            goals = [(g[0], tuple(g[1:])) for g in (tokens(x) for x in goal.split(";")) if g]
            kb.templates.append(Template(text_, re.compile(pattern + r"$", re.I), slots, goals,
                                         as_is, source, kind, pieces, cat, as_set, line=i))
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
    """Facts with weights, in contexts. A fact is (pred, (context, *args)).

    A copy is an overlay: it reads through to the store it was copied from (which
    must not change after that) and keeps only what is added to it.
    """

    def __init__(self, under: "Store | None" = None):
        self.under = under
        self.by_pred: dict = defaultdict(set)
        self.index: dict = defaultdict(set)
        self.w = ChainMap({}, under.w) if under else {}
        self.skolem = ChainMap({}, under.skolem) if under else {}
        self.why = ChainMap({}, under.why) if under else {}   # fact -> (rule, facts it came from)
        self.count = under.count if under else 0
        self.children: dict = defaultdict(set, {k: set(v) for k, v in under.children.items()}) if under \
            else defaultdict(set)
        self.contexts: set = set(under.contexts) if under else {WORLD}
        self.log: list = []                       # facts new or stronger since the last look
        self.probes: set = set()                  # facts a `not` found absent: conclusions rest on that
        self.history: list = []                   # what was told and supposed, to think it over again
        self.trace: list | None = None
        self.now: str | None = None               # the time of the last sentence of a story
        self.revised: list = []                   # what the last revision withdrew: [(fact, why it was held)]
        self.outward: list = []                   # facts for other contexts, held to the end of the round
        self.laws: dict = dict(under.laws) if under else {}   # rules told as facts: law node -> Rule
        self.plan = under.plan if under else None             # the strata with those laws (None: the knowledge's)
        self.bad_laws: list = []                              # law nodes that could not be learnt
        self.tried: set = set()                               # trials tried (KG._trials)
        self.said: dict = dict(under.said) if under else {}   # a sentence's moment -> its text
        self.looked: set = set()                              # laws that have looked at all the facts

    def copy(self) -> "Store":
        if self.under is None:
            return Store(self)
        s = Store(self.under)
        s.by_pred = defaultdict(set, {k: set(v) for k, v in self.by_pred.items()})
        s.index = defaultdict(set, {k: set(v) for k, v in self.index.items()})
        for mine, theirs in ((s.w, self.w), (s.skolem, self.skolem), (s.why, self.why)):
            mine.maps[0].update(theirs.maps[0])
        s.count = self.count
        s.children = defaultdict(set, {k: set(v) for k, v in self.children.items()})
        s.contexts = set(self.contexts)
        s.probes, s.history, s.now = set(self.probes), list(self.history), self.now
        s.laws, s.plan, s.tried, s.said = dict(self.laws), self.plan, set(self.tried), dict(self.said)
        s.looked = set(self.looked)
        return s

    def add(self, pred: str, args: tuple, w: float = 1.0, why=None) -> bool:
        key = (pred, args)
        old = self.w.get(key)
        if w < MIN_WEIGHT or (old is not None and w <= old + 1e-9):
            return False
        self.w[key] = w
        if old is None:
            self.by_pred[pred].add(args)
            for i, a in enumerate(args):
                self.index[(pred, i, a)].add(args)
        if why is not None:
            self.why[key] = why
        self.log.append(key)
        if self.trace is not None:
            self.trace.append(key)
        if pred == "context" and len(args) == 3:
            self._context(args[1], args[2])
        for child in list(self.children.get(args[0], ())):        # what a context holds, its children hold
            self.add(pred, (child, *args[1:]), w, why)
        return True

    def _context(self, child: str, parent: str) -> None:
        if child in self.children[parent] or child == parent:
            return
        self.children[parent].add(child)
        self.contexts.add(child)
        preds = set(self.by_pred) | (set(self.under.by_pred) if self.under else set())
        for pred in preds:
            for args in list(self._get((pred, 0, parent))):
                self.add(pred, (child, *args[1:]), self.w[(pred, args)], self.why.get((pred, args)))

    def _get(self, key):
        """The facts of an index entry, here and underneath."""
        mine = self.index.get(key)
        theirs = self.under.index.get(key) if self.under else None
        if mine and theirs:
            return mine | theirs
        return mine or theirs or ()

    def facts_of(self, pred: str):
        mine = self.by_pred.get(pred)
        theirs = self.under.by_pred.get(pred) if self.under else None
        if mine and theirs:
            return mine | theirs
        return mine or theirs or ()

    def has(self, pred, args) -> bool:
        return (pred, args) in self.w

    def weight(self, pred, args) -> float:
        return self.w.get((pred, args), 0.0)

    def candidates(self, pred: str, args: tuple, b: dict):
        best, size = None, 0
        index = self.index
        under = self.under.index if self.under else {}
        for i, a in enumerate(args):
            if a[:1] == "?":
                a = b.get(a)
                if a is None:
                    continue
            key = (pred, i, a)
            n = len(index.get(key, ())) + len(under.get(key, ()))
            if not n:
                return ()
            if best is None or n < size:
                best, size = key, n
        return self.facts_of(pred) if best is None else self._get(best)

    def fresh(self, prefix: str = "n") -> str:
        self.count += 1
        return f"{prefix}{self.count}"

    def query(self, pred: str, *args, ctx: str = WORLD):
        """[(args, weight)] of facts that match; None in args matches anything."""
        pattern = tuple(f"?{i}" if a is None else a for i, a in enumerate((ctx, *args)))
        out = []
        for values in self.candidates(pred, pattern, {}):
            if unify(pattern, values, {}) is not None:
                out.append((values[1:], self.w[(pred, values)]))
        return out


def unify(args: tuple, values: tuple, b: dict):
    if len(args) != len(values):
        return None
    b2 = None
    for a, v in zip(args, values):
        if a[:1] == "?":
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


def ground(a: Atom, b: dict) -> tuple:
    return tuple(b.get(x, x) if is_var(x) else x for x in a.args)


# --- the engine -------------------------------------------------------------------

class KG:
    def __init__(self, kb: Knowledge | None = None):
        self.kb = kb or load()
        self.cats = defaultdict(list)              # a phrase category -> its templates, in file order
        for t in self.kb.templates:
            if t.kind == "phrase":
                self.cats[t.cat].append(t)
        self.strata = self._stratify(self.kb.rules)
        self._by_pred = self._index(self.strata)
        self.last = self.last_template = None     # the store, question node and template of the last answer
        self.base = Store()
        for pred, args, w in self.kb.facts:
            self.base.add(pred, args, w)
        self._run(self.base)

    @staticmethod
    def _index(strata) -> list:
        """Per stratum: pred -> the hard rules a new fact of it wakes; the soft rules; the
        rules with no positive condition (only `not`s), which nothing wakes: they are
        looked at whenever the stratum runs; and the laws (rules told as facts, KG.laws),
        which look once at everything already there, since they came after it."""
        out = []
        for rules in strata:
            hard, soft, always = defaultdict(list), defaultdict(list), []
            told = [r for r in rules if r.source == "told"]
            for r in rules:
                if r.min is None:
                    woken = False
                    for a in r.body:
                        if not a.neg and a.pred not in BUILTINS:
                            hard[a.pred].append((r, a))
                            woken = True
                    if not woken:
                        always.append(r)
                else:
                    for p in r.preds():
                        soft[p].append(r)
            out.append((hard, soft, always, told))
        return out

    # stratified negation: a rule that says `not p ...` runs after every rule whose conclusion
    # could be that p. "Could be" is decided by the pattern, not by the predicate name alone:
    # `not so ?x is blue` waits for rules concluding `so ?y is blue` or `so ?y is ?c`, not
    # for those concluding `so ?y is green`. So one predicate can carry a theory whose rules
    # negate each other's conclusions, as long as no conclusion rests on its own absence.
    # A rule runs in the stratum its conditions need; what it concludes is ready from then on.
    #
    # A conclusion put into another context (`then in ?m p ...`) is a step outward, into a
    # mind or a supposition: it is not a dependency here. That context thinks it over in the
    # next round of the strata (KG._run), so a context nested d deep is complete after d+1
    # rounds. Knowledge must not let it flow back, through a `not`, into what put it there.
    @staticmethod
    def _stratify(rules: list) -> list:
        heads = defaultdict(lambda: defaultdict(set))   # pred -> head pattern -> rule indexes
        for i, r in enumerate(rules):
            for h in r.head + r.make:
                if h.args[:1] == (CTX,):
                    heads[h.pred][tuple(None if is_var(x) else x for x in h.args[1:])].add(i)
        matching = {}                              # (pred, pattern) -> rule indexes whose head fits

        def fits(pred, pat):
            key = (pred, pat)
            if key not in matching:
                found = set()
                for args, js in heads.get(pred, {}).items():
                    if len(args) == len(pat) and all(x is None or y is None or x == y
                                                     for x, y in zip(pat, args)):
                        found |= js
                matching[key] = found
            return matching[key]

        deps = []                                  # per rule: {(pred, pattern) it waits for: 1 if through a `not`}
        for r in rules:
            d = {}
            for a in r.atoms():
                if a.pred not in BUILTINS:
                    key = (a.pred, tuple(None if is_var(x) else x for x in a.args[1:]))
                    fits(*key)
                    d[key] = max(d.get(key, 0), int(a.neg))
            deps.append(list(d.items()))
        level = [0] * len(rules)
        for _ in range(len(rules) + 2):
            top = {k: max((level[j] for j in js), default=0) for k, js in matching.items()}
            changed = False
            for i, d in enumerate(deps):
                n = max((top[k] + neg for k, neg in d if matching[k]), default=0)
                if n > level[i]:
                    level[i], changed = n, True
            if not changed:
                break
            if max(level) > len(rules):            # a `not` that waits for itself
                raise ValueError("a cycle through negation: the knowledge has no stratified reading")
        else:
            raise ValueError("a cycle through negation: the knowledge has no stratified reading")
        strata = defaultdict(list)
        for r, n in zip(rules, level):
            strata[n].append(r)
        return [strata[k] for k in sorted(strata)]

    # --- matching ------------------------------------------------------------------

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
        best, found = None, None
        for x in atoms:
            if x.neg or x.pred in BUILTINS:
                if all(y[:1] != "?" or y in b for y in x.args):
                    if self._test(store, x, b):
                        yield from self._solve(store, [y for y in atoms if y is not x], b)
                    return
                continue
            c = store.candidates(x.pred, x.args, b)
            if best is None or len(c) < len(found):
                best, found = x, c
                if not c:
                    return
        if best is None:
            raise ValueError(f"unbound variables in {atoms}")
        a = best
        rest = [x for x in atoms if x is not a]
        for values in list(found):
            b2 = unify(a.args, values, b)
            if b2 is not None:
                yield from self._solve(store, rest, b2)

    @staticmethod
    def _test(store: Store, a: Atom, b: dict) -> bool:
        vals = ground(a, b)
        if a.pred == "same":
            return vals[0] == vals[1]
        if a.pred == "differ":
            return vals[0] != vals[1]
        if store.has(a.pred, vals):
            return False
        store.probes.add((a.pred, vals))
        return True

    @staticmethod
    def _used(store: Store, atoms, b: dict):
        """The facts the positive atoms matched, and the product of their weights."""
        used, w = [], 1.0
        for a in atoms:
            if a.neg or a.pred in BUILTINS:
                continue
            f = (a.pred, ground(a, b))
            used.append(f)
            w *= store.w.get(f, 1.0)
        return used, w

    # --- concluding ----------------------------------------------------------------

    def _fire(self, store: Store, rule: Rule, b: dict, w: float, used: list, soft: bool = False) -> None:
        if w < MIN_WEIGHT:
            return
        bound = set(b)
        new = [v for v in rule.new if v not in b]      # soft rules: `new` is what the match left unbound
        if new:                                        # one node per value of what the conclusions mention
            key = (rule.name, tuple(sorted((k, b[k]) for k in rule.head_vars() if k in b and k != CTX)))
            made = store.skolem.get(key)
            if made is None:
                made = {v: store.fresh() for v in new}
                store.skolem[key] = made
            b = {**b, **made}
        why = (rule.name, tuple(used))
        for h in rule.make:
            first = h.args[1] if len(h.args) > 1 else None
            if is_var(first) and first in bound:
                continue                               # the node existed: it is already what it is
            if soft and any(is_var(x) and x not in b for x in h.args):
                continue                               # about something the match did not find
            args = self._head(rule, h, b)
            if h.args[0] != CTX:
                store.outward.append((h.pred, args, 1.0, why))
            else:
                store.add(h.pred, args, 1.0, why)
        for h in rule.head:
            if soft and any(is_var(x) and x not in b for x in h.args):
                continue
            factor = 1.0
            if h.w is not None:
                factor = float(b[h.w]) if is_var(h.w) else float(h.w)
            args = self._head(rule, h, b)
            if h.args[0] != CTX:                       # into another context: at the end of the round
                store.outward.append((h.pred, args, w * factor, why))
            else:
                store.add(h.pred, args, w * factor, why)

    @staticmethod
    def _head(rule: Rule, h: Atom, b: dict) -> tuple:
        args = ground(h, b)
        if any(is_var(x) for x in args):
            raise ValueError(f"rule {rule.name} ({rule.source}): {h.pred} has an unbound variable")
        return args

    # --- soft rules: the best partial match ---------------------------------------

    def _part(self, store: Store, part: Part, b: dict) -> list:
        """Ways to match one part: [(binding, quality, facts used)]."""
        if part.bound and any(v not in b for a in part.atoms for v in a.vars() if v != CTX):
            return []                                  # it counts only between what is already matched
        out = []
        for b2 in self._solve(store, part.atoms, b):
            used, q = self._used(store, part.atoms, b2)
            states = [(b2, q, used)]
            for penalty, atoms in part.maybes:
                nxt = []
                for bb, qq, uu in states:
                    subject = atoms[0].args[1] if atoms and len(atoms[0].args) > 1 else None
                    if is_var(subject) and subject not in bb:
                        nxt.append((bb, qq, uu))       # about something that is not there: moot
                        continue
                    found = False
                    for b3 in self._solve(store, atoms, bb):
                        found = True
                        u3, q3 = self._used(store, atoms, b3)
                        nxt.append((b3, qq * q3, uu + u3))
                        if len(nxt) >= CAP:
                            break
                    if found:
                        continue
                    loose = {k: v for k, v in bb.items() if k in (CTX, subject)}
                    if atoms and next(self._solve(store, atoms[:1], loose), None) is not None:
                        continue                       # it is there, and does not fit: the part fails
                    nxt.append((bb, qq * penalty, uu))
                states = nxt
            out += states
            if len(out) >= CAP:
                break
        return out

    def _checks_ok(self, rule: Rule, b: dict) -> bool:
        for a in rule.checks:
            if all(not is_var(x) or x in b for x in a.args):
                vals = ground(a, b)
                if (a.pred == "same") != (vals[0] == vals[1]):
                    return False
        return True

    def best_match(self, store: Store, rule: Rule, b0: dict):
        """(score, binding, facts used) of the best binding of the rule's parts."""
        parts = rule.parts
        total = sum(p.weight for p in parts)
        if not total:                                  # only preferences: a full match
            total, bonus = 1.0, 1.0
        else:
            bonus = 0.0
        rest = [0.0] * (len(parts) + 1)
        for i in range(len(parts) - 1, -1, -1):
            rest[i] = rest[i + 1] + parts[i].weight
        best = [-1.0, None, None]

        def walk(i, b, acc, used):
            if (acc + rest[i]) / total + bonus <= best[0] + 1e-9:
                return
            if i == len(parts):
                best[:] = [acc / total + bonus, b, used]
                return
            p = parts[i]
            for b2, q, u in self._part(store, p, b):
                if self._checks_ok(rule, b2):
                    walk(i + 1, b2, acc + p.weight * q, used + u)
            walk(i + 1, b, acc, used)

        walk(0, b0, 0.0, [])
        return best

    @staticmethod
    def _possible(store: Store, rule: Rule, ctx: str) -> float:
        """The most a soft rule can score: the parts whose every condition has some fact to match."""
        total = sum(p.weight for p in rule.parts)
        if not total:
            return 1.0
        b = {CTX: ctx}
        can = sum(p.weight for p in rule.parts
                  if all(a.neg or a.pred in BUILTINS or store.candidates(a.pred, a.args, b) for a in p.atoms))
        return can / total

    def _soft(self, store: Store, rule: Rule) -> None:
        for ctx in list(store.contexts):
            if self._possible(store, rule, ctx) < rule.min - 1e-9:
                continue
            for b0 in list(self._solve(store, rule.body, {CTX: ctx})):
                if not self._checks_ok(rule, b0):
                    continue
                used0, w0 = self._used(store, rule.body, b0)
                score, b, used = self.best_match(store, rule, b0)
                if b is None or score < rule.min - 1e-9 or any(v not in b for v in rule.need):
                    continue
                for atoms in rule.reuse:               # a conclusion that is already there is that one
                    found = next(self._solve(store, atoms, b), None)
                    if found is not None:
                        b = found
                w = rule.weight * w0 * (1.0 if rule.gate else score)
                self._fire(store, rule, b, w, used0 + used, soft=True)

    # --- running ---------------------------------------------------------------------

    def _run(self, store: Store) -> None:
        """Semi-naive evaluation, stratum by stratum, of what is new or stronger in the store."""
        def drain():
            d = defaultdict(set)
            for pred, args in store.log:
                d[pred].add(args)
            store.log = []
            return d

        seen = drain()
        while True:
            store.outward = []
            self._round(store, seen, drain)
            for f in store.outward:                    # what was put into other contexts arrives
                store.add(*f)                          # all at once, before they think it over
            seen = drain()
            if not seen:
                return

    def _round(self, store: Store, seen: dict, drain) -> None:
        """Each stratum once, from what is new."""
        for hard, soft, always, told in store.plan or self._by_pred:
            first = [r for r in told if r.name not in store.looked and r not in always]
            for r in always + first:
                for ctx in list(store.contexts):
                    for b in list(self._solve(store, r.body, {CTX: ctx})):
                        used, w = self._used(store, r.body, b)
                        self._fire(store, r, b, r.weight * w, used)
            store.looked.update(r.name for r in first)
            for p, v in drain().items():
                seen.setdefault(p, set()).update(v)
            d = {p: set(v) for p, v in seen.items()}
            waiting: set = set()                       # what soft rules have not looked at yet
            while d:
                for r, a in [x for p in d for x in hard.get(p, ())]:
                    for b in list(self._solve(store, r.body, {}, a, d)):
                        used, w = self._used(store, r.body, b)
                        self._fire(store, r, b, r.weight * w, used)
                waiting |= d.keys()
                d = drain()
                if not d:                              # the exact rules are done: now the soft ones,
                    woken = {id(r): r for p in waiting for r in soft.get(p, ())}   # once for all of it
                    waiting = set()
                    for r in woken.values():
                        if all(store.facts_of(a.pred) for a in r.body if not a.neg):
                            self._soft(store, r)
                    d = drain()
                for p, v in d.items():
                    seen.setdefault(p, set()).update(v)

    # --- sessions: a store of one's own, for situations and suppositions ------------

    def session(self, text: str = "") -> Store:
        """A copy of the knowledge with the facts of a .kg text added, thought through."""
        store = self.base.copy()
        self.tell(store, text)
        return store

    def tell(self, store: Store, text: str = "", facts=()) -> Store:
        """Add facts (a .kg text, or (pred, args, weight, context) tuples) and think them through.

        If a new fact is one whose absence an earlier conclusion rested on (a default,
        "nothing moved it"), everything is thought over again and what no longer
        follows is withdrawn (store.revised says what, and why it had been held).
        """
        told = []
        if text:
            kb = Knowledge()
            parse(text, "told", kb)
            told += kb.facts
        told += [(pred, (ctx, *args), w) for pred, args, w, ctx in facts]
        store.history.append(("tell", told))
        return self._think(store, lambda: [store.add(*f) for f in told])

    def suppose(self, store: Store, name: str, text: str = "", parent: str = WORLD) -> Store:
        """A context `name` that sees everything `parent` holds, with the facts of text added there."""
        kb = Knowledge()
        parse(text, "supposed", kb)
        told = [(pred, (name if ctx == WORLD else ctx, *args), w) for pred, (ctx, *args), w in kb.facts]
        store.history.append(("suppose", name, parent, told))

        def apply():
            store.add("context", (WORLD, name, parent))
            for f in told:
                store.add(*f)
        return self._think(store, apply)

    def _think(self, store: Store, apply) -> Store:
        earlier = set(store.probes)
        store.trace = []
        apply()
        self._run(store)
        new, store.trace = store.trace, None
        store.revised = []
        if earlier and any(k in earlier for k in new):
            self._rebuild(store)
        return store

    def withdraw(self, store: Store, pred: str, *args, ctx: str = WORLD) -> list:
        """Take back a told fact and think everything over again; returns store.revised."""
        key = (pred, (ctx, *args))
        for op in store.history:
            facts = op[1] if op[0] == "tell" else op[3]
            facts[:] = [f for f in facts if (f[0], f[1]) != key]
        self._rebuild(store)
        return store.revised

    def _rebuild(self, store: Store) -> None:
        """Think over what was told, from the knowledge alone; note what is no longer held.
        Laws told as facts (KG.laws) are learnt as they are found, and everything is
        thought over again with them until the laws found are the laws used."""
        laws = self.laws(store)
        for _ in range(64):
            fresh = self.base.copy()
            fresh.count, fresh.now, fresh.history, fresh.said = store.count, store.now, store.history, store.said
            fresh.laws = laws
            fresh.plan = self._index(self._stratify(self.kb.rules + list(laws.values()))) if laws else None
            for op in store.history:
                if op[0] == "suppose":
                    fresh.add("context", (WORLD, op[1], op[2]))
                for f in (op[1] if op[0] == "tell" else op[3]):
                    fresh.add(*f)
            self._run(fresh)
            found = self.laws(fresh)
            if self._same_laws(found, laws):
                break
            laws = found
        else:
            raise ValueError("the laws told keep changing what they say")
        before = dict(store.w.maps[0]) if isinstance(store.w, ChainMap) else dict(store.w)
        why = dict(store.why)
        store.__dict__.update(fresh.__dict__)
        gone = [k for k in before if k not in store.w and not k[0] in ("context",)]
        store.revised = [(k, why.get(k)) for k in gone]

    # --- laws: rules that are facts ------------------------------------------------
    #
    # A rule can be told, like any fact, as a node with the atoms of its conditions and
    # conclusions (the world context):
    #
    #   law ?l                  ?l is a rule, complete: learn it
    #   law-if ?l ?a            ?a is one of its conditions      no ?a   ...that must not hold
    #   law-then ?l ?a          ?a is one of its conclusions
    #   atom ?a ?pred           what ?a says: ?pred with arguments
    #   arg ?a ?i ?x            ?x at place ?i (1, 2, ...)
    #   var ?x                  ?x stands for anything (one value throughout its rule)
    #
    # Sentences such as "If someone is red then they are big." are read into such
    # facts by the knowledge; the kernel only turns them into rules. A law whose
    # conclusion or `not` mentions a variable that no positive condition binds is
    # not learnt (store.bad_laws says which).

    def laws(self, store: Store) -> dict:
        """The laws the store's facts describe: {law node: Rule}."""
        out, bad = {}, []
        for (l,), _ in store.query("law", None):
            rule = self._law(store, l)
            if rule is None:
                bad.append(l)
            else:
                out[l] = rule
        store.bad_laws = bad
        return out

    @staticmethod
    def described(store: Store, a: str):
        """The atom a node describes (`atom`, `arg`, `no`; `var` nodes become variables), or None."""
        preds = store.query("atom", a, None)
        args = sorted((int(i), x) for (_, i, x), _ in store.query("arg", a, None, None) if i.isdigit())
        if len(preds) != 1 or [i for i, _ in args] != list(range(1, len(args) + 1)):
            return None
        vals = tuple("?" + x if store.has("var", (WORLD, x)) else x for _, x in args)
        return Atom(preds[0][0][1], (CTX, *vals), store.has("no", (WORLD, a)))

    @classmethod
    def _law(cls, store: Store, l: str):
        """The rule law node l describes, or None if it is incomplete or unsafe."""
        body = [cls.described(store, a) for (_, a), _ in store.query("law-if", l, None)]
        head = [cls.described(store, a) for (_, a), _ in store.query("law-then", l, None)]
        if not head or None in body or None in head or any(h.neg for h in head):
            return None
        bound = {v for a in body if not a.neg for v in a.vars()}
        if any(v not in bound for a in head + [a for a in body if a.neg] for v in a.vars() if v != CTX):
            return None

        def shape(a):
            return a.neg, a.pred, tuple("?" if is_var(x) else x for x in a.args[1:])
        body.sort(key=shape)
        head.sort(key=shape)
        names = {}                                 # variables named in order, as a reading may name nodes afresh
        for a in body + head:
            for v in a.args[1:]:
                if is_var(v) and v not in names:
                    names[v] = f"?v{len(names) + 1}"
        body, head = ([Atom(a.pred, tuple(names.get(x, x) for x in a.args), a.neg) for a in atoms]
                      for atoms in (body, head))
        return Rule(f"law:{l}", body, head, [], "told")

    @staticmethod
    def _same_laws(a: dict, b: dict) -> bool:
        return a.keys() == b.keys() and all((a[k].body, a[k].head) == (b[k].body, b[k].head) for k in a)

    def settle(self, store: Store) -> Store:
        """Learn the laws the story has told since it last settled, and run its trials,
        thinking it over until neither brings anything new."""
        for _ in range(64):
            if not self._same_laws(self.laws(store), store.laws):
                self._rebuild(store)
            if not self._trials(store) and not self._plans(store):
                return store
        raise ValueError("the trials and plans keep asking for more")

    # --- trials: a supposition tried apart, and what follows from it -----------------
    #
    #   trial ?h                        ?h is a supposition to try
    #   trial-adds ?h ?pred ?x ...      what it supposes: the fact ?pred ?x ... (one or more)
    #   trial-asks ?h ?pred ?x ...      what it asks: does the fact ?pred ?x ... follow?
    #   trial-forbids ?h ?pred ?x ...   ...and this one not (a contradiction, say)?
    #
    # The kernel thinks the supposition through in a copy of the store, and if the asked
    # fact follows there and no forbidden one does, says `trial-holds ?h` here. Nothing else comes back: the copy is
    # dropped. So knowledge can ask "what if" (which missing fact would make a statement
    # true) without the supposition touching what it believes. Said as an answer, a
    # trial is what it supposes. Trials are tried once the store is thought through
    # (KG.settle), so their verdicts come last: no `not` may rest on one.

    def _trials(self, store: Store) -> bool:
        """Try the trials not tried yet; True if any held."""
        held = []
        for (h,), _ in store.query("trial", None):
            if h in store.tried:
                continue
            store.tried.add(h)
            adds = self._supposed(store, h)
            asks = [args[2:] for args in store._get(("trial-asks", 1, h)) if args[0] == WORLD]
            if not adds or len(asks) != 1:
                continue
            sandbox = store.copy()
            for pred, *args in adds:
                sandbox.add(pred, (WORLD, *args))
            self._run(sandbox)
            pred, *args = asks[0]
            forbids = [args[2:] for args in store._get(("trial-forbids", 1, h)) if args[0] == WORLD]
            if sandbox.has(pred, (WORLD, *args)) and not any(sandbox.has(p, (WORLD, *a)) for p, *a in forbids):
                held.append(("trial-holds", (WORLD, h)))
        if held:
            earlier = set(store.probes)
            store.trace = []
            for f in held:
                store.add(*f)
            self._run(store)
            new, store.trace = store.trace, None
            if any(k in earlier for k in new):
                raise ValueError("a `not` rests on a trial's verdict, which comes after it")
        return bool(held)

    @staticmethod
    def _supposed(store: Store, h: str) -> list:
        return sorted(args[2:] for args in store._get(("trial-adds", 1, h)) if args[0] == WORLD)

    # --- plans: actions as data, and a search for the steps that reach a goal ----------
    #
    #   act ?a                  ?a is an action; its name is said in a plan
    #   act-param ?a ?i ?x      what it acts on: ?x (a `var` node) at place ?i
    #   act-needs ?a ?atom      what must hold before it (`no ?atom`: what must not)
    #   act-adds ?a ?atom       what holds after it
    #   act-drops ?a ?atom      what holds no more
    #   plan ?p                 ?p asks for a plan
    #   plan-goal ?p ?atom      what must hold at the end (`no ?atom`: what must not)
    #
    # Atoms are described as for laws (`atom`, `arg`, `var`, `no`). The state is the facts
    # of the predicates some action adds or drops; any other fact an action needs is
    # looked up in the store and does not change. The kernel searches breadth-first from
    # the store's state, never twice from the same state, so a plan it finds is a
    # shortest one. It says `plan-found ?p` and describes each step as an atom (the
    # action's name and what it acts on), `plan-step ?p ?i ?s`; said as an answer, ?p is
    # its steps. If every reachable state was tried and none reaches the goal, it says
    # `plan-none ?p`; if there are more than PLAN_LIMIT states, nothing. Like trials, plans
    # come once the store is thought through: no `not` may rest on one.

    PLAN_LIMIT = 200_000

    def _acts(self, store: Store) -> list:
        """The actions the store describes, as (name, params, needs, adds, drops) with
        atoms (pred, args, neg); actions with an unbound parameter or effect are left out."""
        out = []
        for (a,), _ in store.query("act", None):
            parts = {}
            for kind in ("act-needs", "act-adds", "act-drops"):
                atoms = [self.described(store, x) for (_, x), _ in store.query(kind, a, None)]
                if None in atoms:
                    break
                parts[kind] = [(x.pred, x.args[1:], x.neg) for x in atoms]
            else:
                params = [("?" + x) for _, x in sorted((int(i), x) for (_, i, x), _ in
                                                       store.query("act-param", a, None, None) if i.isdigit())]
                bound = {v for _, args, neg in parts["act-needs"] if not neg for v in args if is_var(v)}
                used = {v for kind in parts for _, args, _ in parts[kind] for v in args if is_var(v)}
                if not (set(params) | used) - bound:
                    out.append((a, params, parts["act-needs"], parts["act-adds"], parts["act-drops"]))
        return out

    def _plans(self, store: Store) -> bool:
        """Search for the plans asked for and not searched yet; True if any was found or
        shown impossible."""
        news = []
        for (p,), _ in store.query("plan", None):
            if p in store.tried:
                continue
            store.tried.add(p)
            acts = self._acts(store)
            goal = [self.described(store, x) for (_, x), _ in store.query("plan-goal", p, None)]
            if not acts or not goal or None in goal or any(is_var(v) for g in goal for v in g.args[1:]):
                continue
            goal = [(g.pred, g.args[1:], g.neg) for g in goal]
            steps = self._search(store, acts, goal)
            if steps is None:
                continue
            if steps is False:
                news.append(("plan-none", (WORLD, p)))
                continue
            news.append(("plan-found", (WORLD, p)))
            for i, (name, values) in enumerate(steps, 1):
                s = store.fresh("step")
                news += [("plan-step", (WORLD, p, str(i), s)), ("atom", (WORLD, s, name))]
                news += [("arg", (WORLD, s, str(j), x)) for j, x in enumerate(values, 1)]
        if news:
            earlier = set(store.probes)
            store.trace = []
            for f in news:
                store.add(*f)
            self._run(store)
            new, store.trace = store.trace, None
            if any(k in earlier for k in new):
                raise ValueError("a `not` rests on a plan, which comes after it")
        return bool(news)

    def _search(self, store: Store, acts: list, goal: list):
        """The shortest list of steps [(action, values)] from the store's state to the goal;
        False if no state reachable reaches it; None if there are too many states."""
        fluent = {pred for _, _, _, adds, drops in acts for pred, _, _ in adds + drops}
        start = frozenset((pred, args[1:]) for pred in fluent for args in store.facts_of(pred) if args[0] == WORLD)

        def holds(state, pred, args):
            return (pred, args) in state if pred in fluent else store.has(pred, (WORLD, *args))

        def ground(args, b):
            return tuple(b.get(x, x) for x in args)

        def bindings(state, needs, b):
            if not needs:
                yield b
                return
            (pred, args, neg), rest = needs[0], needs[1:]
            if neg:                                       # checked once the rest has bound its variables
                if rest and any(not n for _, _, n in rest):
                    yield from bindings(state, rest + [needs[0]], b)
                elif not holds(state, pred, ground(args, b)):
                    yield from bindings(state, rest, b)
                return
            facts = [f for p, f in state if p == pred] if pred in fluent else \
                [f[1:] for f in store.facts_of(pred) if f[0] == WORLD]
            for f in facts:
                if len(f) != len(args):
                    continue
                b2 = dict(b)
                for x, v in zip(args, f):
                    if is_var(x):
                        if b2.setdefault(x, v) != v:
                            break
                    elif x != v:
                        break
                else:
                    yield from bindings(state, rest, b2)

        def done(state):
            return all(holds(state, pred, args) != neg for pred, args, neg in goal)

        if done(start):
            return []
        parent = {start: None}
        frontier = [start]
        while frontier:
            nxt = []
            for state in frontier:
                for name, params, needs, adds, drops in acts:
                    for b in bindings(state, needs, {}):
                        after = (state - {(p, ground(a, b)) for p, a, _ in drops}) | {(p, ground(a, b)) for p, a, _ in adds}
                        if after in parent:
                            continue
                        parent[after] = (state, (name, tuple(b[x] for x in params)))
                        if done(after):
                            steps = []
                            while parent[after] is not None:
                                after, step = parent[after]
                                steps.append(step)
                            return steps[::-1]
                        if len(parent) > self.PLAN_LIMIT:
                            return None
                        nxt.append(after)
            frontier = nxt
        return False

    # --- induction: hypotheses proposed by rules, kept by the examples ---------------
    #
    #   expect ?q ?x      the answer question ?q should get, told only while learning
    #   hyp ?h            a hypothesis: ?h is described as an atom (`atom`, `arg`): a fact
    #                     to add; or as a law (`law-if`, `law-then`, without `law ?h`)
    #
    # Rules that write `hyp` are metarules: they look at an example whose question is not
    # answered yet, with the expected answer in view, and propose what would answer it.
    # KG.learn counts how many unanswered examples propose each hypothesis and tries the
    # best supported one on every example. It keeps it when more examples are answered
    # with it than without, and refuses it otherwise; then it proposes again. Answers are
    # always checked without `expect`, so no rule can answer from the expectation.

    def learn(self, examples, min_support: int = 2, log=None) -> list:
        """What makes the examples' questions get their answers: one entry per hypothesis
        tried, (kind, hypothesis, support, gained, lost, kept), in the order tried. kind is
        'fact', with (pred, *args), or 'law', with (body, head) atoms.

        examples: (sentences, question, answer) triples; answer is the expected text, or
        None for a question that should get no answer (an example a hypothesis may break)."""
        tried, told, refused = [], [], set()
        ok = [self._attempt(told, ex)[0] for ex in examples]
        proposed = {}
        while True:
            support = defaultdict(int)
            for i, ex in enumerate(examples):
                if not ok[i]:
                    if i not in proposed:
                        proposed[i] = self._attempt(told, ex, expect=True)[1]
                    for h in proposed[i]:
                        support[h] += 1
            ranked = sorted(((-n, repr(h), h) for h, n in support.items()
                             if n >= min_support and h not in refused))
            if not ranked:
                return tried
            n, h = -ranked[0][0], ranked[0][2]
            more = self._told(h, len(tried))
            now = [self._attempt(told + more, ex)[0] for ex in examples]
            gained = sum(a and not b for a, b in zip(now, ok))
            lost = sum(b and not a for a, b in zip(now, ok))
            keep = gained > lost
            tried.append((*h, n, gained, lost, keep))
            if log:
                log(tried[-1])
            if keep:
                told, ok, proposed = told + more, now, {}
            else:
                refused.add(h)

    def _attempt(self, told: list, example, expect: bool = False):
        """(answered as expected, hypotheses proposed) for one example, with facts told first.
        The hypotheses are looked for only with expect, which adds `expect ?q answer`."""
        sentences, question, answer = example
        s = self.story()
        if told:
            self.tell(s, facts=[(p, tuple(a), 1.0, WORLD) for p, *a in told])
        for x in sentences:
            self.hear(s, x)
        self.settle(s)
        got, hyps = None, set()
        for qs, q, t in self.read(question, s):
            if expect and answer is not None:
                qs.add("expect", (WORLD, q, answer))
            self._run(qs)
            self.settle(qs)
            got = self._answer(qs, q, t)
            if expect:
                hyps |= self._hyps(qs)
            if got is not None:
                break
        return got == answer and not expect, hyps

    def _hyps(self, store: Store) -> set:
        """The hypotheses a store proposes: ('fact', (pred, *args)) or ('law', (body, head))."""
        out = set()
        for (h,), _ in store.query("hyp", None):
            if store.query("law-then", h, None):
                rule = self._law(store, h)
                if rule is not None:
                    out.add(("law", (tuple(rule.body), tuple(rule.head))))
            else:
                a = self.described(store, h)
                if a is not None and not a.neg and a.vars() <= {CTX}:
                    out.add(("fact", (a.pred, *a.args[1:])))
        return out

    @staticmethod
    def _told(h, i: int) -> list:
        """The facts that tell hypothesis h: the fact itself, or the description of the law."""
        kind, what = h
        if kind == "fact":
            return [what]
        name = f"learnt{i}"
        out = [("law", name)]
        body, head = what
        for rel, atoms in (("law-if", body), ("law-then", head)):
            for j, a in enumerate(atoms):
                n = f"{name}-{rel}{j}"
                out += [(rel, name, n), ("atom", n, a.pred)]
                out += [("arg", n, str(k), f"{name}-{x[1:]}" if is_var(x) else x) for k, x in enumerate(a.args[1:], 1)]
                out += [("var", f"{name}-{x[1:]}") for x in a.args[1:] if is_var(x)]
                if a.neg:
                    out.append(("no", n))
        return out

    @staticmethod
    def kg_text(tried) -> str:
        """What was tried, as a .kg text: the kept hypotheses as facts and rules, each with
        its count; the refused ones as comments."""
        def atom(a):
            return ("not " if a.neg else "") + " ".join([a.pred, *a.args[1:]])
        lines = []
        for i, (kind, what, n, gained, lost, keep) in enumerate(tried):
            note = f"   # proposed by {n}, answers {gained} more, {lost} fewer"
            if kind == "fact":
                text = ["fact " + " ".join(what) + note]
            else:
                body, head = what
                text = [f"rule learnt-{i}:{note}"]
                text += [("  if   " if j == 0 else "       ") + atom(a) for j, a in enumerate(body)]
                text += [("  then " if j == 0 else "       ") + atom(a) for j, a in enumerate(head)]
            lines += text if keep else ["# refused: " + x.strip() for x in text]
        return "\n".join(lines) + "\n"

    # --- stories: sentences in order, each at its own time -------------------------

    def story(self) -> Store:
        return self.base.copy()

    def hear(self, store: Store, sentence: str):
        """A sentence of a story. A statement is told at a new time; a question is answered
        as of now. Returns the answer to a question, "" for a statement understood, None
        for a sentence no template reads."""
        sentence = " ".join(sentence.split())
        if sentence.endswith("?"):
            return self.ask(sentence, store)
        t, m = self.reader(sentence)
        if t is not None:
            time = store.fresh("time")
            facts = [("time", (time,))] + ([("step", (store.now, time))] if store.now else [])
            slots, more = self._slots(store, t, m)
            facts += more
            facts += [(pred, tuple(time if a == "$t" else slots.get(a, a) for a in args)) for pred, args in t.goals]
            store.now = time
            store.said[time] = sentence
            self.tell(store, facts=[(p, a, 1.0, WORLD) for p, a in facts])
            return ""
        return None

    def reader(self, sentence: str):
        """(template, slot values) of the first `read` template that reads a story sentence,
        or (None, None)."""
        sentence = " ".join(sentence.split())
        for t in self.kb.templates:
            m = self._match(t, sentence) if t.kind == "read" else None
            if m is not None:
                return t, m
        return None, None

    def _slots(self, store: Store, t: Template, values) -> tuple[dict, list]:
        """The values of a template's placeholders, and the facts of the rows and phrases they make."""
        slots, facts = {}, []
        for (name, kind), value in zip(t.slots, values):
            if kind in self.cats:                      # a phrase: a node, and what its template says of it
                slots[name] = self._phrase(store, value, facts)
                continue
            if kind in ("id", "name") or self._lexical(kind):   # a node: "box of chocolates" -> box-of-chocolates
                slots[name] = "-".join(value.lower().split())
                continue
            if kind == "chars":
                toks = list(value)
            elif kind == "words":
                toks = [w for w in re.split(r"[ \-]", value.lower()) if w]
            else:
                toks = [value.lower()]
            slots[name] = self.row(store, toks, facts)
        return slots, facts

    @staticmethod
    def row(store: Store, toks, facts: list) -> str:
        """A new row of tokens (`row`, `first`, `next`, `last`, `sym`); its facts are added to facts."""
        row = store.fresh("r")
        facts.append(("row", (row,)))
        prev = None
        for tok in toks:
            node = store.fresh("t")
            facts.append(("sym", (node, tok)))
            facts.append(("first", (row, node)) if prev is None else ("next", (prev, node)))
            prev = node
        facts.append(("last", (row, prev)))
        return row

    def _phrase(self, store: Store, tree, facts: list) -> str:
        """A node for a phrase that was read; `$` in its template's goals is that node."""
        t, values = tree
        node = store.fresh("p")
        slots, more = self._slots(store, t, values)
        facts += more
        facts += [(pred, tuple(node if a == "$" else slots.get(a, a) for a in args)) for pred, args in t.goals]
        return node

    # --- reading: a template's text against a sentence ------------------------------
    #
    # A template without phrase slots is a regular expression. One with a phrase slot
    # ({c:clause}, where `clause` is the category of some `phrase` templates) is matched
    # piece by piece: the first way to cut the text whose parts read as what the slots
    # ask. A phrase slot tries the templates of its category in file order, each at
    # every cut, shortest first: particular templates go before general ones ("the
    # {e:name}" before "{e:id}"), and a list ("{x:item} and {r:list}") before an item.

    def _match(self, t: Template, text: str):
        """The slot values of the first reading of text by t (a phrase is (template, values)), or None."""
        if not any(k in self.cats or self._lexical(k) for _, k in t.slots):
            m = t.regex.match(text)
            return m.groups() if m else None
        return next(self._cut(t.pieces, 0, text, 0, {}), None)

    def _cut(self, pieces, i, text, pos, memo):
        if i == len(pieces):
            if pos == len(text):
                yield []
            return
        p = pieces[i]
        if p[0] in ("lit", "alt"):
            for option in ([p[1]] if p[0] == "lit" else p[1]):
                if text[pos:pos + len(option)].lower() == option.lower():
                    yield from self._cut(pieces, i + 1, text, pos + len(option), memo)
            return
        _, name, kind = p
        nxt = pieces[i + 1] if i + 1 < len(pieces) else None
        if nxt is None:
            ends = [len(text)]
        elif nxt[0] == "lit":                          # where the literal after the slot can start
            low, lit = text.lower(), nxt[1].lower()
            ends, k = [], low.find(lit, pos + 1)
            while k != -1:
                ends.append(k)
                k = low.find(lit, k + 1)
        else:
            ends = range(pos + 1, len(text) + 1)
        if kind in self.cats:                          # a phrase: its templates in order, each at every cut
            for t in self.cats[kind]:
                for end in ends:
                    values = self._read_with(t, text[pos:end], memo)
                    if values is None:
                        continue
                    for rest in self._cut(pieces, i + 1, text, end, memo):
                        yield [(t, values)] + rest
            return
        lexical = self._lexical(kind)
        for end in ends:
            m = re.fullmatch(SLOT.get(kind, r"([\w' -]+?)" if lexical else r"(.+?)"), text[pos:end], re.I)
            if m and lexical and not self.base._get((kind, 1, "-".join(m.group(1).lower().split()))):
                continue                               # not a word of that kind
            if m:
                for rest in self._cut(pieces, i + 1, text, end, memo):
                    yield [m.group(1)] + rest

    def _lexical(self, kind: str) -> bool:
        """A slot kind that names a predicate of the knowledge ({v:lemma}) reads only a word
        (or words, joined with -) that predicate has facts about: the lexicon decides."""
        return kind not in SLOT and kind not in ("chars", "words") and kind not in self.cats \
            and bool(self.base.facts_of(kind))

    def _read_with(self, t: Template, text: str, memo: dict):
        """The slot values of the first reading of text, whole, by phrase template t."""
        key = (id(t), text)
        if key not in memo:
            memo[key] = None                           # (a phrase does not contain itself)
            memo[key] = next(self._cut(t.pieces, 0, text, 0, memo), None)
        return memo[key]

    # --- questions ---------------------------------------------------------------

    def read(self, text: str, store: Store | None = None):
        """(store, question node, template) for each template that reads text, in file order.
        With a story's store, the question is asked as of its last sentence ($t)."""
        text = " ".join(text.split())
        under = store or self.base
        for t in self.kb.templates:
            m = self._match(t, text) if t.kind == "ask" else None
            if m is None:
                continue
            s = under.copy()
            q = s.fresh("q")
            slots, facts = self._slots(s, t, m)
            facts.append(("question", (q,)))
            for pred, args in t.goals:
                facts.append((pred, (q, *(s.now if a == "$t" else slots.get(a, a) for a in args))))
            for pred, args in facts:
                s.add(pred, (WORLD, *args))
            yield s, q, t

    def ask(self, text: str, store: Store | None = None):
        """The answer, or None when no template reads the question or no rule says anything."""
        if store is not None:
            self.settle(store)
        for s, q, t in self.read(text, store):
            self._run(s)
            self.settle(s)
            answer = self._answer(s, q, t)
            if answer is not None:
                self.last, self.last_template = (s, q), t
                return answer
        self.last = self.last_template = None
        return None

    def _answer(self, store: Store, q: str, t: Template):
        parts = sorted((int(i), x) for (_, i, x), _ in store.query("say", q, None, None))
        if not parts:
            return None
        if t.as_set:                             # several things at one place: all of them
            places = defaultdict(set)
            for i, x in parts:
                text = self.say_row(store, x)
                if text is None:
                    return None
                places[i].add(text)
            return "; ".join(", ".join(sorted(places[i])) for i in sorted(places))
        if len({i for i, _ in parts}) < len(parts):
            return None                          # two different things in one place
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

    @classmethod
    def say_row(cls, store: Store, x: str):
        if not store.has("row", (WORLD, x)):
            if store.has("trial", (WORLD, x)):        # a trial: what it supposes
                return ", ".join(" ".join(f) for f in cls._supposed(store, x))
            if store.has("plan-found", (WORLD, x)):   # a plan: its steps
                steps = sorted((int(i), s) for (_, i, s), _ in store.query("plan-step", x, None, None))
                return ", ".join(cls.say_row(store, s) for _, s in steps)
            atom = cls.described(store, x) if store.query("atom", x, None) else None
            return " ".join((atom.pred, *atom.args[1:])) if atom else x     # an atom: what it says

        def one(pred, a):
            found = store.query(pred, a, None)
            return found[0][0][1] if found else None

        first, last = one("first", x), one("last", x)
        if first is None or last is None:
            return None                          # an unfinished row: no answer
        node, toks = first, []
        for _ in range(10_000):
            sym = one("sym", node)
            if sym is not None:
                toks.append(sym)
            if node == last:
                return "".join(toks)
            node = one("next", node)
            if node is None:
                return None
        return None

    def why(self, text: str) -> list[str]:
        """The rules that led to the answer, the answer first."""
        if self.ask(text) is None:
            return []
        store, q = self.last
        return explain(store, [("say", (WORLD, *a)) for a, _ in store.query("say", q, None, None)],
                       skip=("first", "next", "last", "sym", "row", "question"))


    # --- looking inside: read-only, for people (the explorer's Graph pages) ----------

    def near(self, store: Store, rule: Rule, b0: dict, budget: int = 20_000) -> dict:
        """How far a hard rule's conditions get, taken in the order they are written:
        {"met": the conditions that hold, bound; "failed": the first that does not, as
        bound as it got (None: all hold); "binding"}. The deepest attempt wins; tests
        and `not`s are checked once their variables are bound. Changes nothing."""
        atoms, left = [], list(rule.body)
        while left:                                    # tests right after what binds them
            bound = {CTX} | set(b0) | {v for a in atoms if not a.neg and a.pred not in BUILTINS for v in a.vars()}
            ready = [a for a in left if (a.neg or a.pred in BUILTINS) and a.vars() <= bound]
            a = ready[0] if ready else next((x for x in left if not x.neg and x.pred not in BUILTINS), left[0])
            atoms.append(a)
            left.remove(a)
        best = [-1, b0]
        steps = [0]

        def walk(i, b):
            steps[0] += 1
            if i > best[0]:
                best[:] = [i, b]
            if i == len(atoms) or steps[0] > budget:
                return i == len(atoms)
            a = atoms[i]
            if a.neg or a.pred in BUILTINS:
                return all(not is_var(x) or x in b for x in a.args) and self._test(store, a, b) and walk(i + 1, b)
            for values in list(store.candidates(a.pred, a.args, b)):
                b2 = unify(a.args, values, b)
                if b2 is not None and walk(i + 1, b2):
                    return True
            return False

        walk(0, b0)
        n, b = best
        show = lambda a: Atom(a.pred, tuple(b.get(x, x) if is_var(x) else x for x in a.args), a.neg)  # noqa: E731
        return {"met": [show(a) for a in atoms[:n]], "failed": show(atoms[n]) if n < len(atoms) else None,
                "binding": {k: v for k, v in b.items() if k != CTX}, "of": len(atoms)}

    def soft_parts(self, store: Store, rule: Rule, ctx: str = WORLD, b0: dict | None = None):
        """(score, binding, [(part, quality)]) of a soft rule's best match in a context,
        whether or not it reaches the rule's `min`; None if its conditions never hold.
        The score is what the rule would conclude with; each part's quality is 0 when
        the part is missing. Changes nothing."""
        best = None
        for b in self._solve(store, rule.body, {CTX: ctx, **(b0 or {})}):
            if not self._checks_ok(rule, b):
                continue
            score, bound, _ = self.best_match(store, rule, b)
            if bound is not None and (best is None or score > best[0]):
                best = (score, bound)
        if best is None:
            return None
        score, b = best
        parts = []
        for p in rule.parts:
            q = max((qq for b2, qq, _ in self._part(store, p, b) if self._checks_ok(rule, b2)), default=0.0)
            parts.append((p, q))
        return score, b, parts


def proof(store: Store, fact, skip=(), depth: int = 14, limit: int = 300) -> dict:
    """How a fact came to be held, as a tree: {"fact", "weight", "rule" (None: told or
    known), "children", "seen" (already shown above), "cut" (too deep or too many)}.
    The facts a rule used whose predicate is in `skip` are left out."""
    seen, count = set(), [0]

    def node(f, d):
        count[0] += 1
        out = {"fact": f, "weight": store.w.get(f, 0.0), "rule": None, "children": [], "seen": False, "cut": False}
        why = store.why.get(f)
        if why is None:
            return out
        out["rule"] = why[0]
        if f in seen:
            out["seen"] = True
            return out
        seen.add(f)
        for u in why[1]:
            if u[0] in skip:
                continue
            if d >= depth or count[0] >= limit:
                out["cut"] = True
                break
            out["children"].append(node(u, d + 1))
        return out

    return node(fact, 0)


def explain(store: Store, facts, skip=(), limit: int = 40) -> list[str]:
    """Each fact with the rule that concluded it, then the facts that rule used, breadth first."""
    lines, seen, todo = [], set(), list(facts)
    while todo and len(lines) < limit:
        fact = todo.pop(0)
        if fact in seen or fact not in store.why:
            continue
        seen.add(fact)
        rule, used = store.why[fact]
        ctx, *args = fact[1]
        where = "" if ctx == WORLD else f"in {ctx}: "
        told = store.said.get(rule[4:]) if rule.startswith("law:") else None     # a law: its sentence
        rule = f'{rule} "{told}"' if told else rule
        lines.append(f"{where}{fact[0]} {' '.join(map(str, args))}  ({store.w[fact]:.2f})  <- rule {rule}")
        todo += [u for u in used if u[0] not in skip]
    return lines


def story(kg: KG, text: str, questions=(), facts=(), why: bool = False) -> None:
    """Print what a story or a theory answers: each question with its answer."""
    store = kg.story()
    for f in facts:
        kg.tell(store, f"fact {f}")

    def answer(q, got):
        print(f"{q}  ->  {got if got is not None else '(no answer)'}")
        if why and got is not None:
            st, node = kg.last
            for line in explain(st, [("say", (WORLD, *a)) for a, _ in st.query("say", node, None, None)],
                                skip=("first", "next", "last", "sym", "row", "question"), limit=12):
                print("     ", line)

    for sentence in filter(None, re.split(r"(?<=[.?!])\s+", text.strip())):
        got = kg.hear(store, sentence)
        if sentence.endswith("?"):
            answer(sentence, got)
        elif got is None:
            print(f"(not read) {sentence}")
    for q in questions:
        answer(q, kg.ask(q, store))


def examples(text: str) -> list:
    """Examples for KG.learn, one per line: "Sentences. A question? => answer" ("=> -": no
    answer). Blank lines and lines starting with # are skipped."""
    out = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        told, answer = (x.strip() for x in line.rsplit("=>", 1))
        sentences = [x for x in re.split(r"(?<=[.?!])\s+", told) if x]
        out.append((sentences[:-1], sentences[-1], None if answer == "-" else answer))
    return out


def learn(kg: KG, text: str, min_support: int = 2) -> None:
    """Print what was learnt, as a .kg text (what was refused, as comments)."""
    print(KG.kg_text(kg.learn(examples(text), min_support)), end="")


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
    a.add_argument("--llm", action="store_true", help="an LLM reads the question into a meaning graph (meaning.py)")
    a.add_argument("--offline", action="store_true", help="with --llm: only readings already in meaning_cache.json")
    st = sub.add_parser("story", help="hear sentences in order, then answer questions about them")
    st.add_argument("text", help="the sentences; a question in them (ending in ?) is answered where it is")
    st.add_argument("questions", nargs="*", help="asked after the last sentence")
    st.add_argument("--fact", action="append", default=[], help="a fact to tell first, e.g. 'assume open'")
    st.add_argument("--why", action="store_true")
    st.add_argument("--with", dest="extra", action="append", default=[])
    le = sub.add_parser("learn", help="learn facts or laws from examples (one per line: 'Story. Question? => answer')")
    le.add_argument("examples", type=Path)
    le.add_argument("--min", type=int, default=2, help="the fewest examples that must propose a hypothesis")
    le.add_argument("--forget", action="append", default=[], help="drop the facts of this predicate first")
    le.add_argument("--with", dest="extra", action="append", default=[])
    e = sub.add_parser("eval")
    e.add_argument("--with", dest="extra", action="append", default=[])
    s = sub.add_parser("stats")
    s.add_argument("--with", dest="extra", action="append", default=[])
    args = ap.parse_args()
    kb = load(extra=args.extra)
    kb.facts = [f for f in kb.facts if f[0] not in getattr(args, "forget", ())]
    kg = KG(kb)
    if args.cmd == "ask" and args.llm:
        from meaning import Reader, report
        for line in report(Reader(kg, offline=args.offline).ask(args.text)):
            print(line)
        if args.why and kg.last is not None:
            store, q = kg.last
            for line in explain(store, [("say", (WORLD, *a)) for a, _ in store.query("say", q, None, None)],
                                skip=("first", "next", "last", "sym", "row", "question")):
                print("   ", line)
    elif args.cmd == "ask":
        ans = kg.ask(args.text)
        print(ans if ans is not None else "(no answer: no template reads it, or the knowledge says nothing)")
        if args.why:
            for line in kg.why(args.text):
                print("   ", line)
    elif args.cmd == "story":
        story(kg, args.text, args.questions, args.fact, args.why)
    elif args.cmd == "learn":
        learn(kg, args.examples.read_text(encoding="utf-8"), args.min)
    elif args.cmd == "eval":
        evaluate(kg)
    else:
        soft = sum(1 for r in kg.kb.rules if r.min is not None)
        print(f"files: {', '.join(kg.kb.files)}")
        print(f"{len(kg.kb.facts)} facts, {len(kg.kb.rules)} rules ({soft} soft), {len(kg.kb.templates)} question "
              f"templates, {len(kg.strata)} strata; {len(kg.base.w)} facts after saturation")


if __name__ == "__main__":
    main()
