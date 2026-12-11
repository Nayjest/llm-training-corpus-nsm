"""The graph/ folder seen from the explorer: what the Graph pages show, computed.

Everything here only reads. The engine is graph/kg.py and its helpers; this
module calls them, keeps what is slow to make (a loaded knowledge set, the
card graph, the gallery) and turns their results into plain data for the
templates and for `?format=json`. No reasoning is done here.

graph/ is not a package: its modules import each other by name (`import kg`),
so graph/ is put on sys.path once, as its own scripts do.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path

GRAPH = Path(__file__).resolve().parent.parent / "graph"
if str(GRAPH) not in sys.path:
    sys.path.insert(0, str(GRAPH))

import babi  # noqa: E402
import build  # noqa: E402
import kg as kgmod  # noqa: E402
import nsm_kg  # noqa: E402
from engine import Engine, render  # noqa: E402

CORE = GRAPH / "knowledge"
MORE = GRAPH / "knowledge_more"
SCENARIOS = GRAPH / "scenarios"
WORLD = kgmod.WORLD
CTX = kgmod.CTX

# KG keeps the last answer on itself (KG.last), and a run cannot be stopped half way:
# one lock for every engine call, and caps on what one request may ask.
LOCK = threading.RLock()
MAX_SENTENCES = 80
MAX_CHARS = 8000
MAX_EXTRA = 6000

TOKENS = ("first", "next", "last", "sym", "row", "question")   # a row of symbols: folded in proofs
KERNEL_MADE = {
    "time": "a moment: the kernel makes one for each story sentence",
    "step": "the order of moments: the kernel adds it for each story sentence",
    "row": "a row of symbols read from a slot ({x:words}, {x:chars})",
    "first": "a row's first symbol", "next": "the symbol after another in a row",
    "last": "a row's last symbol", "sym": "what a symbol of a row is",
    "question": "the node of a question being asked",
    "context": "a context and its parent (a supposition, a mind)",
    "trial-holds": "a trial (suppose this; would that follow?) that held: the kernel tries it apart",
}
SITUATION_MADE = {"ent", "head", "mod", "quant", "of", "name", "is", "stmt", "pred", "polarity",
                  "modality", "smod", "role", "quoted", "asserted", "link", "expand", "binds"}
READ_BY_KERNEL = {"law", "law-if", "law-then", "atom", "arg", "no", "var", "trial", "trial-asks",
                  "trial-forbids", "trial-adds", "say", "row"}            # kg.py reads these itself
READ_BY_NSM = SITUATION_MADE | {"frame", "plays", "recog", "source", "lens", "expanded"}   # nsm_kg.py reads a situation back
TOLD_MADE = {"assume": "told by the reader of a theory (`fact assume open`)"}

KGMD = "/graph/source/KG.md"
GLOSSARY = {
    "fact": ("a statement the engine holds, with a weight and a context", "#1-facts-and-rules"),
    "rule": ("if these facts hold, add those facts; run until nothing new follows", "#1-facts-and-rules"),
    "saturation": ("running every rule until nothing new follows (a fixpoint)", "#1-facts-and-rules"),
    "template": ("a sentence pattern: `read` turns a sentence into facts, `ask` a question into a goal",
                 "#2-questions-and-answers"),
    "stratum": ("a layer of rules: a rule that asks for something to be absent (`not`) runs only "
                "after every rule that could make it present", "#3-negation-and-changing-ones-mind"),
    "revision": ("a conclusion that rested on something being absent is withdrawn when it turns up",
                 "#3-negation-and-changing-ones-mind"),
    "moment": ("each story sentence happens at its own time node; what nothing changed stays",
               "#4-stories-sentences-in-time"),
    "new node": ("a rule can make a node that was not there (`new ?x`): one per distinct match",
                 "#5-new-nodes"),
    "weight": ("how far a fact is believed, in (0, 1]; a rule's conclusion gets the weights it used",
               "#6-weights-and-soft-rules"),
    "soft rule": ("a rule matched in part: its parts are weighted, and it concludes when the parts "
                  "it found reach its `min`", "#6-weights-and-soft-rules"),
    "context": ("a world of its own that sees what its parent holds: a supposition, a dream, a mind",
                "#7-contexts"),
    "mind": ("a person's beliefs, kept as a context: what they saw happen", "#7-contexts"),
    "phrase": ("a small grammar: a slot {c:clause} is read by the `phrase` templates of that category",
               "#8-a-grammar-phrase-templates"),
    "law": ("a rule told in a sentence: facts that describe a rule become that rule",
            "#9-rules-as-facts-laws"),
    "trial": ("“suppose this; would that follow?”, tried in a throwaway copy", "#10-trials-what-if"),
    "frame": ("a card recognized in a situation: which card, and who plays X, Y…", "#6-weights-and-soft-rules"),
    "salience": ("how much a statement of a card matters to recognizing it (a part's weight)",
                 "#6-weights-and-soft-rules"),
    "lens": ("what a statement is about (emotion, motive, time…), as the converter tagged it",
             "#6-weights-and-soft-rules"),
}


# ---- knowledge sets ---------------------------------------------------------------

def file_desc(path: Path) -> str:
    """The first comment paragraph of a .kg file."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        text = line.lstrip("#").strip()
        if not text:
            if out:
                break
            continue
        out.append(text)
    return " ".join(out)


@cache
def files() -> dict[str, Path]:
    """Every knowledge file by name: knowledge/ first, then knowledge_more/."""
    return {p.name: p for p in sorted(CORE.glob("*.kg")) + sorted(MORE.glob("*.kg"))}


def core_names() -> list[str]:
    return [p.name for p in sorted(CORE.glob("*.kg"))]


def more_names() -> list[str]:
    return [p.name for p in sorted(MORE.glob("*.kg"))]


def chosen(with_: list[str] = (), without: list[str] = ()) -> tuple[str, ...]:
    """The knowledge/ files less `without`, then the `with` files of knowledge_more/."""
    known = files()
    names = [n for n in core_names() if n not in without]
    names += [n for n in more_names() if n in with_]
    return tuple(n for n in names if n in known)


@dataclass
class Loaded:
    kg: kgmod.KG | None
    names: tuple
    extra: str
    error: str = ""
    seconds: float = 0.0
    fact_files: list = field(default_factory=list)      # the file of each kb.facts entry


@lru_cache(maxsize=6)
def load(names: tuple[str, ...], extra: str = "") -> Loaded:
    """A KG of these files (and an extra text, as if a file), thought through. Cached."""
    t0 = time.perf_counter()
    kb, fact_files = kgmod.Knowledge(), []
    try:
        for n in names:
            parse_into(kb, files()[n].read_text(encoding="utf-8"), n, fact_files)
        if extra.strip():
            parse_into(kb, extra, "extra.kg", fact_files)
        with LOCK:
            k = kgmod.KG(kb)
    except (SyntaxError, ValueError, IndexError, KeyError) as exc:
        return Loaded(None, names, extra, error=f"{type(exc).__name__}: {exc}")
    return Loaded(k, names, extra, seconds=time.perf_counter() - t0, fact_files=fact_files)


def parse_into(kb, text: str, name: str, fact_files: list) -> None:
    before = len(kb.facts)
    kgmod.parse(text, name, kb)
    kb.files.append(name)
    fact_files += [name] * (len(kb.facts) - before)


def default() -> Loaded:
    return load(chosen())


def everything() -> Loaded:
    """All files, knowledge_more/ too: what the Knowledge pages describe."""
    got = load(chosen(more_names()))
    return got if got.kg else default()


# ---- the knowledge as a web of predicates -------------------------------------------

def rule_key(r) -> str:
    return f"{r.name}"


@dataclass
class Pred:
    name: str
    made_by: list = field(default_factory=list)        # rules concluding it
    used_by: list = field(default_factory=list)        # rules reading it
    negated_by: list = field(default_factory=list)     # rules reading it under `not`
    given: Counter = field(default_factory=Counter)    # file -> facts of it
    read_by: list = field(default_factory=list)        # `read` templates that tell it
    asked_by: list = field(default_factory=list)       # `ask` templates whose goal it is
    phrased_by: list = field(default_factory=list)     # `phrase` templates
    held: int = 0                                      # facts after saturation


@dataclass
class Index:
    rules: list                    # Rule, in file order
    stratum: dict                  # id(rule) -> stratum
    reads: dict                    # id(rule) -> {pred}
    negs: dict                     # id(rule) -> {pred}
    writes: dict                   # id(rule) -> {pred}
    preds: dict                    # name -> Pred
    by_name: dict                  # rule name -> [Rule]
    by_file: dict                  # file -> [Rule]
    templates: list


def rule_reads(r) -> tuple[set, set]:
    pos, neg = set(), set()
    for a in r.atoms():
        if a.pred in kgmod.BUILTINS:
            continue
        (neg if a.neg else pos).add(a.pred)
    for atoms in r.reuse:
        pos |= {a.pred for a in atoms if a.pred not in kgmod.BUILTINS}
    return pos, neg


@lru_cache(maxsize=6)
def index(names: tuple[str, ...], extra: str = "") -> Index:
    got = load(names, extra)
    k = got.kg
    stratum = {id(r): i for i, rules in enumerate(k.strata) for r in rules}
    preds: dict[str, Pred] = {}

    def p(name):
        if name not in preds:
            preds[name] = Pred(name)
        return preds[name]

    reads, negs, writes = {}, {}, {}
    by_name, by_file = defaultdict(list), defaultdict(list)
    for r in k.kb.rules:
        pos, neg = rule_reads(r)
        w = {h.pred for h in r.head + r.make}
        reads[id(r)], negs[id(r)], writes[id(r)] = pos, neg, w
        by_name[r.name].append(r)
        by_file[r.source].append(r)
        for x in pos:
            p(x).used_by.append(r)
        for x in neg:
            p(x).negated_by.append(r)
        for x in w:
            p(x).made_by.append(r)
    for (pred, _, _), name in zip(k.kb.facts, got.fact_files):
        p(pred).given[name] += 1
    for t in k.kb.templates:
        for pred, _ in t.goals:
            {"read": p(pred).read_by, "ask": p(pred).asked_by}.get(t.kind, p(pred).phrased_by).append(t)
    for name, pr in preds.items():
        pr.held = len(k.base.facts_of(name))
    return Index(list(k.kb.rules), stratum, reads, negs, writes, preds, dict(by_name), dict(by_file),
                 list(k.kb.templates))


def default_index() -> Index:
    got = everything()
    return index(got.names, got.extra)


@cache
def source_lines(name: str) -> list[str]:
    path = files().get(name)
    return path.read_text(encoding="utf-8").splitlines() if path else []


def rule_text(r) -> str:
    """A rule as it is written in its file."""
    lines = source_lines(r.source)
    if not r.line or not lines:
        return ""
    out = [lines[r.line - 1]]
    for line in lines[r.line:]:
        if line.strip() and not line.startswith((" ", "\t")):
            break
        out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)


def where(x) -> str:
    """file:line of a rule or template."""
    return f"{x.source}:{x.line}" if getattr(x, "line", 0) else x.source


def origin(pred: str, ix: Index) -> str:
    """Where facts of a predicate come from, when no rule makes them."""
    pr = ix.preds.get(pred)
    if pred in KERNEL_MADE:
        return "the kernel: " + KERNEL_MADE[pred]
    if pr and (pr.read_by or pr.asked_by or pr.phrased_by):
        return "templates: read from sentences"
    if pr and pr.given:
        return "facts in " + ", ".join(sorted(pr.given))
    if pred in SITUATION_MADE:
        return "a situation (nsm_kg.py turns its lines into these facts)"
    if pred in TOLD_MADE:
        return TOLD_MADE[pred]
    return ""


def lint(ix: Index) -> dict:
    """Predicates and templates that do not connect: read but never made, made but never read."""
    never_made, never_read, dead_asks = [], [], []
    for name, pr in sorted(ix.preds.items()):
        made = pr.made_by or pr.given or pr.read_by or pr.asked_by or pr.phrased_by
        if (pr.used_by or pr.negated_by) and not made and name not in KERNEL_MADE:
            never_made.append({"pred": name, "origin": origin(name, ix),
                               "users": [where(r) + " " + r.name for r in (pr.used_by or pr.negated_by)[:4]]})
        if pr.made_by and not pr.used_by and not pr.negated_by and name != "say":
            reader = ("the kernel reads it (kg.py)" if name in READ_BY_KERNEL
                      else "nsm_kg.py reads it back to say a situation" if name in READ_BY_NSM else "")
            never_read.append({"pred": name, "reader": reader,
                               "makers": [where(r) + " " + r.name for r in pr.made_by[:3]]
                               + ([f"… {len(pr.made_by) - 3} more"] if len(pr.made_by) > 3 else [])})
    for t in ix.templates:
        if t.kind == "ask" and not any(ix.preds.get(g) and (ix.preds[g].used_by or ix.preds[g].negated_by)
                                       for g, _ in t.goals):
            dead_asks.append({"template": t.text, "where": where(t), "goals": [g for g, _ in t.goals]})
    return {"never_made": never_made, "never_read": never_read, "dead_asks": dead_asks}


def strata(ix: Index) -> list[dict]:
    out = defaultdict(lambda: defaultdict(set))
    for r in ix.rules:
        for x in ix.writes[id(r)]:
            out[ix.stratum[id(r)]][r.source].add(x)
    rules = Counter(ix.stratum[id(r)] for r in ix.rules)
    return [{"n": n, "rules": rules[n],
             "files": [(f, sorted(ps)) for f, ps in sorted(out[n].items())]} for n in sorted(out)]


def neighbours(pred: str, ix: Index, cap: int = 14) -> dict:
    """One step around a predicate: what the rules making it read, what the rules reading it make."""
    pr = ix.preds.get(pred)
    if pr is None:
        return {"inputs": [], "outputs": []}
    inputs, outputs = Counter(), Counter()
    for r in pr.made_by:
        for x in ix.reads[id(r)] | ix.negs[id(r)]:
            if x != pred and x not in TOKENS:
                inputs[x] += 1
    for r in pr.used_by + pr.negated_by:
        for x in ix.writes[id(r)]:
            if x != pred:
                outputs[x] += 1
    return {"inputs": [x for x, _ in inputs.most_common(cap)], "outputs": [x for x, _ in outputs.most_common(cap)],
            "more_in": max(0, len(inputs) - cap), "more_out": max(0, len(outputs) - cap)}


def highlight(name: str, ix: Index) -> list[dict]:
    """A .kg file, line by line, with a note before each rule (its stratum, reads and writes)."""
    rules_at = {r.line: r for r in ix.by_file.get(name, [])}
    temps_at = {t.line: t for t in ix.templates if t.source == name}
    out = []
    for n, line in enumerate(source_lines(name), 1):
        row = {"n": n, "text": line, "rule": None, "template": None}
        r = rules_at.get(n)
        if r is not None:
            row["rule"] = {"name": r.name, "stratum": ix.stratum[id(r)], "soft": r.min is not None,
                           "reads": sorted(ix.reads[id(r)]), "negs": sorted(ix.negs[id(r)]),
                           "writes": sorted(ix.writes[id(r)])}
        t = temps_at.get(n)
        if t is not None:
            row["template"] = {"kind": t.kind, "goals": [g for g, _ in t.goals]}
        out.append(row)
    return out


KEYWORDS = r"^(\s*)(rule|if|then|make|part|maybe|prefer|need|reuse|facts?|chain|ask|read|phrase|new)\b"


def code_tokens(line: str, known: set) -> list[tuple[str, str]]:
    """(kind, text) pieces of a .kg line: comment, keyword, var, pred (a known predicate), str, text."""
    if line.lstrip().startswith("#"):
        return [("comment", line)]
    body, hash_, comment = line.partition(" #")
    out = []
    for piece in re.split(r'(\s+|"[^"]*")', body):
        if not piece:
            continue
        if piece.startswith('"'):
            out.append(("str", piece))
        elif piece.startswith("?"):
            out.append(("var", piece))
        elif piece in ("rule", "if", "then", "make", "part", "maybe", "prefer", "need", "reuse", "fact", "facts",
                       "chain", "ask", "read", "phrase", "new", "not", "in", "min", "gate", "same", "differ", "=>"):
            out.append(("kw", piece))
        elif piece.rstrip(":") in known and not piece.isdigit():
            out.append(("pred", piece))
        else:
            out.append(("text", piece))
    if hash_:
        out.append(("comment", hash_ + comment))
    return out


# ---- running: a story, questions, a theory ------------------------------------------

def split_input(text: str) -> list[dict]:
    """Sentences of a story box. A line may carry an expected answer after a tab (as in
    bAbI files); a leading line number ("3 Where is Mary?") is dropped."""
    out = []
    for line in text.splitlines():
        line, _, expect = line.partition("\t")
        line = re.sub(r"^\s*\d+\s+(?=\S)", "", line).strip()
        if not line:
            continue
        parts = [s for s in re.split(r"(?<=[.?!])\s+", line) if s.strip()]
        for j, s in enumerate(parts):
            out.append({"text": s.strip(), "expect": expect.strip() if j == len(parts) - 1 else ""})
    return out[:MAX_SENTENCES]


def fact_text(f) -> str:
    pred, (ctx, *args) = f
    return " ".join([pred, *map(str, args)])


def ctx_labels(store) -> dict[str, str]:
    """A readable name for each context: the world, a person's mind, a supposition."""
    owner = {}
    for (ctx, person, child), _ in [((a[0], a[1], a[2]), w) for a, w in _all(store, "mind")]:
        if child != ctx and child not in owner:
            owner[child] = (ctx, person)
    labels = {WORLD: "the world"}

    def label(c, depth=0):
        if c in labels:
            return labels[c]
        if c in owner and depth < 8:
            parent, person = owner[c]
            base = label(parent, depth + 1)
            labels[c] = (f"{person.capitalize()}'s mind" if parent == WORLD
                         else f"{base} → {person.capitalize()}'s mind")
        else:
            labels[c] = c
        return labels[c]

    for c in contexts_of(store):
        label(c)
    return labels


def contexts_of(store) -> set:
    """Every context a fact is in. Minds are contexts that rules write into (`in ?m ...`),
    not only those made with a `context` fact (store.contexts)."""
    return {args[0] for _, args in store.w.keys()} | set(store.contexts)


def _all(store, pred):
    """[(args with context, weight)] of every fact of a predicate, in every context."""
    return [(args, store.w[(pred, args)]) for args in store.facts_of(pred)]


def context_tree(store, labels: dict) -> list[dict]:
    """Contexts as a tree, each with how it differs from its parent."""
    parent = {}
    for (ctx, child, par), _ in [(a, w) for a, w in _all(store, "context")]:
        if ctx == WORLD:
            parent[child] = par
    owner = {}
    for (ctx, person, child), _ in _all(store, "mind"):
        if child != ctx:
            owner.setdefault(child, ctx)
    every = contexts_of(store)
    for c in every:
        if c != WORLD and c not in parent:
            parent[c] = owner.get(c, WORLD)
    held = defaultdict(set)
    for (pred, args) in list(store.w.keys()):
        if pred in TOKENS or pred in ("context", "mind", "step", "time", "self", "level", "deeper"):
            continue
        held[args[0]].add((pred, args[1:]))
    nodes = []
    for c in sorted(every - {WORLD}, key=lambda c: (labels.get(c, c).count("→"), labels.get(c, c))):
        p = parent.get(c, WORLD)
        first = lambda x: (x[0] != "at", x)  # noqa: E731   where things are, first
        only_here = sorted(held[c] - held[p], key=first)
        preds_here = {x[0] for x in only_here}
        not_here = sorted((x for x in held[p] - held[c] if x[0] in preds_here), key=first)
        nodes.append({"ctx": c, "label": labels.get(c, c), "parent": p, "parent_label": labels.get(p, p),
                      "only_here": [" ".join([x[0], *x[1]]) for x in only_here[:40]],
                      "not_here": [" ".join([x[0], *x[1]]) for x in not_here[:40]],
                      "more": max(0, len(only_here) - 40) + max(0, len(not_here) - 40)})
    return nodes


def timeline(store, labels: dict) -> list[dict]:
    """Per context: things by moment, from the `at` facts (where each thing is after each moment)."""
    order = [t for t in store.said]
    rank = {t: i for i, t in enumerate(order)}
    by_ctx = defaultdict(lambda: defaultdict(dict))
    for (ctx, t, thing, place), _ in [(a, w) for a, w in _all(store, "at") if len(a) == 4]:
        if t in rank:
            by_ctx[ctx][thing][t] = place
    out = []
    for ctx in sorted(by_ctx, key=lambda c: (c != WORLD, labels.get(c, c))):
        rows = []
        for thing in sorted(by_ctx[ctx]):
            cells, prev = [], None
            for t in order:
                place = by_ctx[ctx][thing].get(t, "")
                cells.append({"place": place, "changed": bool(place) and place != prev})
                prev = place or prev
            rows.append({"thing": thing, "cells": cells})
        out.append({"ctx": ctx, "label": labels.get(ctx, ctx), "rows": rows})
    return out


def proof_view(store, tree: dict, ix: Index, labels: dict, base, question: str = "") -> dict:
    """A proof tree (kgmod.proof) made readable: each fact's text, its rule and where that
    rule is written, the sentence a told fact came from, and what a rule took as absent."""
    said_index = {t: i for i, t in enumerate(store.said)}

    def node(n):
        f = n["fact"]
        pred, (ctx, *args) = f
        out = {"text": fact_text(f), "pred": pred, "ctx": "" if ctx == WORLD else labels.get(ctx, ctx),
               "weight": round(n["weight"], 3), "rule": n["rule"], "seen": n["seen"], "cut": n["cut"],
               "where": "", "told": "", "absent": [], "law": "", "children": []}
        rule = n["rule"]
        if rule is None:
            moments = [a for a in args if a in store.said]
            moment = max(moments, key=said_index.get) if moments else None
            if f in base.w:
                out["told"] = "known: a fact of the knowledge"
            elif question and question in args:
                out["told"] = "the question: its template made this goal"
            elif moment is not None:
                out["told"] = f"told in sentence {said_index[moment] + 1}: “{store.said[moment]}”"
            else:
                out["told"] = "told"
        elif rule.startswith("law:"):
            out["law"] = store.said.get(rule[4:], "")
        else:
            rs = ix.by_name.get(rule, [])
            if rs:
                out["where"] = where(rs[0])
                out["file"], out["line"] = rs[0].source, rs[0].line
                out["absent"] = sorted({" ".join([a.pred, *[x for x in a.args[1:]]])
                                        for a in rs[0].body if a.neg})
        out["children"] = [node(c) for c in n["children"]]
        return out

    return node(tree)


def answer_facts(store, q) -> list:
    return [("say", (WORLD, *a)) for a, _ in store.query("say", q, None, None)]


def run_ask(names: tuple, extra: str, text: str, questions: str, open_world: bool, skip: set) -> dict:
    """Tell a story sentence by sentence and ask its questions; everything the pages show."""
    got = load(names, extra)
    if got.kg is None:
        return {"error": got.error, "sentences": [], "questions": [], "timeline": [], "contexts": [],
                "laws": {"laws": [], "bad": []}, "facts": [], "fired": [], "n_facts": 0, "load_s": 0}
    k = got.kg
    ix = index(names, extra)
    sentences = split_input(text[:MAX_CHARS])
    asked = [q.strip() for q in questions[:MAX_CHARS].splitlines() if q.strip()][:MAX_SENTENCES]
    fired = Counter()
    with LOCK:
        store = k.story()
        if open_world:
            k.tell(store, "fact assume open")
        out = []
        for i, s in enumerate(sentences, 1):
            item = {"i": i, "text": s["text"], "expect": s["expect"], "question": s["text"].endswith("?"),
                    "skipped": i in skip}
            if i in skip:
                out.append(item)
                continue
            t0 = time.perf_counter()
            if item["question"]:
                item.update(ask_one(k, ix, s["text"], store, fired))
            else:
                before = set(overlay(store))
                t, m = k.reader(s["text"])
                res = k.hear(store, s["text"])
                item["read"] = res is not None
                if t is not None:
                    item["template"] = {"text": t.text, "where": where(t), "file": t.source, "line": t.line,
                                        "slots": [(name, kind, slot_value(v)) for (name, kind), v in zip(t.slots, m)]}
                else:
                    item["closest"] = closest(k, s["text"], "read")
                new = [f for f in overlay(store) if f not in before]
                told = [f for f in new if f not in store.why]
                concluded = [f for f in new if f in store.why]
                fired.update(store.why[f][0] for f in concluded)
                item["told"] = [fact_text(f) for f in told if f[0] not in TOKENS]
                item["concluded"] = [ctx_prefix(f) + fact_text(f) for f in concluded if f[0] not in TOKENS][:80]
                item["n_concluded"] = len(concluded)
                item["revised"] = [ctx_prefix(f) + fact_text(f) + (f"  (it was held by rule {w[0]})" if w else "")
                                   for f, w in store.revised][:40]
            item["ms"] = round(1000 * (time.perf_counter() - t0), 1)
            out.append(item)
        after = []
        for q in asked:
            t0 = time.perf_counter()
            item = {"i": "", "text": q, "expect": "", "question": True, "skipped": False}
            item.update(ask_one(k, ix, q, store, fired))
            item["ms"] = round(1000 * (time.perf_counter() - t0), 1)
            after.append(item)
        labels = ctx_labels(store)
        world_new = [f for f in overlay(store) if f[1][0] == WORLD and f[0] not in TOKENS]
        by_pred = Counter(f[0] for f in world_new)
        facts = {p: sorted(fact_text(f) for f in world_new if f[0] == p)[:40] for p in by_pred}
        return {"error": "", "sentences": out, "questions": after,
                "timeline": timeline(store, labels), "contexts": context_tree(store, labels),
                "laws": laws_view(k, store), "facts": [(p, n, facts[p]) for p, n in by_pred.most_common()],
                "fired": fired.most_common(20), "n_facts": len(overlay(store)), "load_s": round(got.seconds, 2)}


def overlay(store):
    """The facts a story added to the knowledge."""
    return list(store.w.maps[0]) if hasattr(store.w, "maps") else list(store.w)


def ctx_prefix(f) -> str:
    return "" if f[1][0] == WORLD else f"in {f[1][0]}: "


def slot_value(v) -> str:
    if isinstance(v, tuple):                       # a phrase: (template, values)
        t, values = v
        return f"[{t.text}: " + ", ".join(slot_value(x) for x in values) + "]"
    return str(v)


def ask_one(k, ix: Index, q: str, store, fired: Counter) -> dict:
    got = k.ask(q, store)
    item = {"answer": got}
    if got is None:
        item["whynot"] = whynot(k, ix, q, store)
        return item
    st, node = k.last
    t = k.last_template
    item["template"] = {"text": t.text, "where": where(t), "file": t.source, "line": t.line, "slots": []}
    fired.update(st.why[f][0] for f in overlay(st) if f in st.why and f[1][0] == WORLD and f[0] == "say")
    labels = ctx_labels(st)
    item["proofs"] = [proof_view(st, kgmod.proof(st, f, skip=TOKENS), ix, labels, k.base, node)
                      for f in answer_facts(st, node)]
    if len(contexts_of(st)) > 1:                     # minds or suppositions made for this question
        item["contexts"] = context_tree(st, labels)
        item["timeline"] = [t for t in timeline(st, labels) if t["ctx"] != WORLD]
    return item


def whynot(k, ix: Index, q: str, store) -> dict:
    """Why a question has no answer: the goal each template made of it, and how far the
    rules that could answer it got."""
    q = " ".join(q.split())
    readings = []
    for s2, node, t in k.read(q, store):
        k._run(s2)
        k.settle(s2)
        goals = [f for f in overlay(s2) if len(f[1]) > 1 and f[1][1] == node and f[0] != "question"]
        gp = {f[0] for f in goals}
        tries = []
        for r in list(k.kb.rules) + list(s2.laws.values()):
            if r.min is not None or not any(h.pred == "say" for h in r.head):
                continue
            goal_atoms = [a for a in r.body if not a.neg and a.pred in gp]
            if not goal_atoms:
                continue
            b0 = None
            for g in goals:
                if g[0] == goal_atoms[0].pred:
                    b0 = kgmod.unify(goal_atoms[0].args, g[1], {CTX: WORLD})
                    if b0 is not None:
                        break
            if b0 is None:
                continue
            near = k.near(s2, r, b0)
            tries.append({"rule": r.name, "where": where(r), "met": [atom_text(a) for a in near["met"]],
                          "failed": atom_text(near["failed"]) if near["failed"] else "",
                          "of": near["of"], "share": len(near["met"]) / max(1, near["of"])})
        tries.sort(key=lambda x: -x["share"])
        said = [fact_text(f) for f in answer_facts(s2, node)]
        readings.append({"template": t.text, "where": where(t), "goals": [fact_text(f) for f in goals],
                         "rules": tries[:6], "said": said,
                         "note": "two different things are said at one place: an unclear answer is not given"
                         if len({f[1][2] for f in answer_facts(s2, node)}) < len(answer_facts(s2, node)) else ""})
    if not readings:
        return {"readings": [], "closest": closest(k, q, "ask")}
    return {"readings": readings, "closest": []}


def atom_text(a) -> str:
    args = a.args[1:] if a.args and a.args[0] in (CTX, WORLD) else a.args
    return ("not " if a.neg else "") + " ".join([a.pred, *map(str, args)])


def closest(k, text: str, kind: str, n: int = 3) -> list[dict]:
    """The templates whose fixed words are most of the sentence's words: a hint, not a reading."""
    words = set(re.findall(r"[a-z']+", text.lower()))
    scored = []
    for t in k.kb.templates:
        if t.kind != kind:
            continue
        lits = [w for p in t.pieces if p[0] == "lit" for w in re.findall(r"[a-z']+", p[1].lower())]
        if not lits:
            continue
        share = sum(w in words for w in lits) / len(lits)
        scored.append((share, len(lits), t))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [{"text": t.text, "where": where(t), "share": round(s, 2)} for s, _, t in scored[:n] if s > 0]


def laws_view(k, store) -> dict:
    laws = getattr(store, "laws", {}) or {}
    out = []
    for node, r in laws.items():
        body = ", ".join(atom_text(a) for a in r.body)
        head = ", ".join(atom_text(a) for a in r.head)
        out.append({"sentence": store.said.get(node, node), "rule": f"if {body} then {head}"})
    bad = [store.said.get(b, b) for b in getattr(store, "bad_laws", [])]
    return {"laws": out, "bad": bad}


# ---- the card graph and situations ----------------------------------------------------

@cache
def card_graph() -> dict:
    """The card graph (build.graph(), in memory), indexed for the pages."""
    cards, nodes, edges = build.skeleton()
    nodes, edges, good = build.graph(cards, nodes, edges)
    by_id = {n["id"]: n for n in nodes}
    out, into = defaultdict(list), defaultdict(list)
    for e in edges:
        out[e["from"]].append(e)
        into[e["to"]].append(e)
    return {"nodes": nodes, "edges": edges, "good": good, "by_id": by_id, "out": out, "into": into,
            "node_types": Counter(n["type"] for n in nodes), "edge_types": Counter(e["rel"] for e in edges)}


@cache
def situations() -> nsm_kg.NSM:
    g = card_graph()
    with LOCK:
        return nsm_kg.NSM(kg=default().kg, eng=Engine(nodes=g["nodes"], edges=g["edges"]))


def has_card(cid: str) -> bool:
    return cid in card_graph()["good"]


def card_view(cid: str) -> dict | None:
    g = card_graph()
    if cid not in g["good"]:
        return None
    raw = g["good"][cid]
    concept = g["by_id"].get(f"concept:{cid}", {})
    ents = {x["id"]: x for x in raw["entities"]}
    palette = ["#1d4da8", "#b45309", "#2b8a3e", "#9c36b5", "#c92a2a", "#0b7285", "#5c940d", "#862e9c"]
    colours = {}
    for i, e in enumerate(["R", "X", "Y", "Z"] + sorted(x for x in ents if x not in "RXYZ")):
        if e in ents:
            colours[e] = palette[len(colours) % len(palette)]
    stmts = []
    for s in raw["statements"]:
        roles = [(role, target, colours.get(target, "")) for role, target in (s.get("args") or {}).items()]
        mods = {k: v for k, v in (s.get("mods") or {}).items() if v not in (None, "pos", 1.0, 1)}
        stmts.append({"id": s["id"], "line": s["line"], "pred": s["pred"], "roles": roles, "mods": mods,
                      "lens": s.get("lens", []), "salience": s.get("salience"), "quoted": bool(s.get("quoted"))})
    lines = []
    explication = concept.get("explication", [])
    for n, text in enumerate(explication, 1):
        lines.append({"n": n, "text": text, "stmts": [s for s in stmts if s["line"] == n]})
    links = [(ln["from"], ln["rel"], ln["to"], ln.get("weight", 1.0)) for ln in raw.get("links", [])]
    for s in raw["statements"]:
        c = (s.get("args") or {}).get("content")
        if c and c.startswith("s"):
            links.append((s["id"], "content", c, 1.0))
    rules = [{"id": r["id"], "type": r["type"], "if": r["if"],
              "then": [r["then"]] if isinstance(r["then"], str) else r["then"], "strength": r["strength"]}
             for r in raw.get("rules", [])]
    ix = index(default().names)
    compiled = [{"name": r.name, "where": where(r), "soft": r.min is not None}
                for r in ix.by_file.get("cards.kg", []) if r.name.split(":", 1)[-1].split("#")[0] == cid]
    entities = [{"id": e["id"], "head": e["head"], "mods": e.get("mods") or [], "quant": e.get("quant"),
                 "word": e.get("word"), "colour": colours.get(e["id"], "")} for e in raw["entities"]]
    near = Counter()
    mine = {e["to"]: e["weight"] for e in g["out"][f"concept:{cid}"] if e["rel"] == "SAYS"}
    for p, w in mine.items():
        for e in g["into"][p]:
            if e["rel"] == "SAYS" and e["from"] != f"concept:{cid}":
                near[e["from"][8:]] += min(w, e["weight"])
    uses = [e["to"][8:] for e in g["out"][f"concept:{cid}"] if e["rel"] in ("USES", "NEEDS")]
    used_by = [e["from"][8:] for e in g["into"][f"concept:{cid}"] if e["rel"] in ("USES", "NEEDS")]
    related = [(r["rel"], r["to"], r["weight"]) for r in raw.get("related", [])]
    return {"id": cid, "kind": raw.get("kind"), "frame": raw.get("frame"), "lines": lines, "entities": entities,
            "statements": stmts, "links": links, "rules": rules, "compiled": compiled,
            "issues": raw.get("issues") or [], "uses": uses, "used_by": used_by, "related": related,
            "near": [(c, round(w, 3)) for c, w in near.most_common(8)], "colours": colours,
            "area": concept.get("area"), "level": concept.get("level")}


def expand_card(cid: str) -> dict:
    """The card put on named people by its expand rule, said in English, and how the card
    then scores against every card (self-recognition)."""
    nsm = situations()
    card = nsm.eng.cards.get(cid)
    if card is None:
        return {"texts": [], "own": None}
    with LOCK:
        g, bind = nsm.people(card)
        text = nsm_kg.situation_text(g) + f"fact expand q {cid}\n" + "".join(
            f"fact binds q {v} {e}\n" for v, e in bind.items())
        store = nsm.kg.session(text)
        gl = nsm_kg.to_graphlet(store)
        texts = [render(gl, s) for (_, s), _ in store.query("expanded", "q", None)]
        own = nsm.scores(store)[cid]
        close = sorted(((c, round(s, 3)) for c, s in nsm.scores(store, floor=own - 0.05).items()
                        if c != cid and s >= own - 0.05), key=lambda x: -x[1])
    return {"texts": texts, "people": {v: nsm.NAMES[v] for v in bind}, "own": round(own, 3),
            "rank": 1 + sum(s > own + 1e-9 for _, s in close), "close": close[:8]}


def scenario_files() -> list[str]:
    """Situation files (the card format), relative to graph/scenarios."""
    out = []
    for p in sorted(SCENARIOS.glob("*.txt")) + sorted((SCENARIOS / "demo").glob("*.txt")):
        out.append(str(p.relative_to(SCENARIOS)))
    return out


def scenario_text(name: str) -> str:
    if name not in scenario_files():
        return ""
    return (SCENARIOS / name).read_text(encoding="utf-8")


def run_situation(text: str, suppose: str = "") -> dict:
    nsm = situations()
    try:
        with LOCK:
            store, g = nsm.situation(text[:MAX_CHARS])
            worlds = [WORLD]
            if suppose.strip():
                nsm.suppose(store, "supposed", text + "\n" + suppose[:MAX_CHARS])
                worlds.append("supposed")
            out = []
            for ctx in worlds:
                rep = nsm.report(store, set(g.stmts), ctx)
                out.append(world_view(nsm, store, rep, ctx))
    except (ValueError, KeyError, IndexError, SyntaxError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "worlds": []}
    return {"error": "", "worlds": out, "given": [render(g, s) for s in g.stmts]}


def world_view(nsm, store, rep: dict, ctx: str) -> dict:
    gl = rep["graph"]
    cg = card_graph()

    def who(plays):
        return ", ".join(f"{v}={gl.ents[e].name or e if e in gl.ents else e}" for v, e in sorted(plays.items()))

    recognized = []
    for score, card, plays in rep["recognized"][:10]:
        rule = best_rule(store, card, ctx)
        recognized.append({"card": card, "score": score, "who": who(plays),
                           "parts": parts_view(nsm, store, rule, ctx, plays, gl, card, cg) if rule else []})
    seen = {c for _, c, _ in rep["recognized"]}
    near = []
    for card, rules in nsm.recognizers().items():
        if card in seen:
            continue
        for r in rules:
            if nsm.kg._possible(store, r, ctx) < 0.4:
                continue
            sp = nsm.kg.soft_parts(store, r, ctx)
            if sp and 0.4 <= sp[0] < (r.min or 0):
                near.append((sp[0], card, r))
    near.sort(key=lambda x: -x[0])
    seen_near = set()
    near = [x for x in near if not (x[1] in seen_near or seen_near.add(x[1]))]
    near_view = []
    for score, card, r in near[:8]:
        parts = parts_view(nsm, store, r, ctx, {}, gl, card, cg)
        near_view.append({"card": card, "score": round(score, 3), "min": r.min,
                          "missing": [p for p in parts if p["quality"] == 0]})
    inferred = []
    for s in rep["inferred"]:
        st = gl.stmts[s]
        rules = sorted(a[1] for a, _ in store.query("source", s, None, ctx=ctx))    # every rule that made it
        inferred.append({"id": s, "text": render(gl, s), "conf": st.conf, "lens": list(st.lens),
                         "rules": [("infer:" + r, r.split("#")[0]) for r in rules]})
    return {"ctx": ctx, "recognized": recognized, "near": near_view, "inferred": inferred}


def best_rule(store, card: str, ctx: str):
    nsm = situations()
    best, rule = -1.0, None
    for (f,), w in store.query("recog", None, ctx=ctx):
        if store.query("frame", f, card, ctx=ctx) and w > best:
            why = store.why.get(("recog", (ctx, f)))
            if why:
                best = w
                rule = next((r for r in nsm.recognizers().get(card, []) if r.name == why[0]), None)
    return rule


def parts_view(nsm, store, rule, ctx: str, plays: dict, gl, card: str, cg: dict) -> list[dict]:
    """A soft rule's parts: each with its weight, how well it matched, and the card statement it stands for."""
    b0 = {f"?E_{v}": e for v, e in plays.items()}
    sp = nsm.kg.soft_parts(store, rule, ctx, b0) or nsm.kg.soft_parts(store, rule, ctx)
    if sp is None:
        return []
    score, b, parts = sp
    out = []
    for p, q in parts:
        if p.prefer:
            continue
        var = next((x for a in p.atoms for x in a.args[1:2] if isinstance(x, str) and x.startswith("?S_")), None)
        local = var[3:] if var else None
        first = p.atoms[0] if p.atoms else None
        if first is not None and first.pred == "link" and len(first.args) == 4:     # a link between statements
            _, x, rel, y = first.args
            out.append({"weight": p.weight, "quality": round(q, 3), "stmt": "",
                        "card_text": f"{str(x)[3:]} {rel} {str(y)[3:]} (a link between two statements)",
                        "matched": "found" if q else "", "inferred": False})
            continue
        node = cg["by_id"].get(f"stmt:{card}#{local}") if local else None
        bound = b.get(var) if var else None
        out.append({"weight": p.weight, "quality": round(q, 3), "stmt": local,
                    "card_text": node["text"] if node else " · ".join(atom_text(a) for a in p.atoms[:3]),
                    "matched": render(gl, bound) if bound in gl.stmts else (bound or ""),
                    "inferred": bool(bound) and bound in gl.stmts and gl.stmts[bound].source != "given"})
    return out


# ---- the lab: questions about the whole ------------------------------------------------

@cache
def gallery() -> dict:
    """Every hand-written story in the bAbI and ToMi formats, run with the default knowledge:
    each answer against the expected one; which rules fired over them all."""
    got = default()
    k = got.kg
    runs, fired = [], Counter()
    for folder in ("babi_format", "tomi_format"):
        for path in sorted((SCENARIOS / folder).glob("*.txt")):
            for n, story in enumerate(babi.stories(path.read_text(encoding="utf-8")), 1):
                t0 = time.perf_counter()
                right = asked = 0
                fails = []
                with LOCK:
                    s = k.story()
                    for line, answer in story:
                        res = k.hear(s, line)
                        if answer is None:
                            continue
                        asked += 1
                        if res is not None and res.lower() == answer.lower():
                            right += 1
                        else:
                            fails.append((line, answer, res))
                        if k.last:
                            st = k.last[0]
                            fired.update(st.why[f][0] for f in overlay(st) if f in st.why)
                    fired.update(s.why[f][0] for f in overlay(s) if f in s.why)
                text = "\n".join(line + (f"\t{answer}" if answer is not None else "") for line, answer in story)
                runs.append({"file": f"{folder}/{path.name}", "n": n, "right": right, "asked": asked,
                             "fails": fails, "ms": round(1000 * (time.perf_counter() - t0)), "text": text})
    situ = []
    nsm = situations()
    for name in scenario_files():
        t0 = time.perf_counter()
        with LOCK:
            store, g = nsm.situation(scenario_text(name))
            rep = nsm.report(store, set(g.stmts))
            fired.update(store.why[f][0] for f in overlay(store) if f in store.why)
        situ.append({"file": name, "top": [(c, s) for s, c, _ in rep["recognized"][:3]],
                     "inferred": len(rep["inferred"]), "ms": round(1000 * (time.perf_counter() - t0))})
    ix = index(got.names)
    by_file = []
    for name in got.names:
        rules = ix.by_file.get(name, [])
        never = [r.name for r in rules if fired[r.name] == 0]
        by_file.append({"file": name, "rules": len(rules), "fired": len(rules) - len(never), "never": never})
    return {"stories": runs, "situations": situ, "fired": fired, "by_file": by_file,
            "right": sum(r["right"] for r in runs), "asked": sum(r["asked"] for r in runs)}


@cache
def self_recognition() -> dict:
    """Each card put on named people and recognized (test_nsm_kg.py): misses, and close calls."""
    nsm = situations()
    t0 = time.perf_counter()
    rows = []
    for cid in sorted(nsm.recognizers()):
        if cid not in nsm.eng.cards:
            continue
        with LOCK:
            own, rank, better = nsm.self_recognition(cid)
        rows.append({"card": cid, "own": round(own, 3), "rank": rank, "better": [(c, round(s, 3)) for c, s in better[:3]]})
    misses = [r for r in rows if r["own"] < 0.95 or r["rank"] > 1]
    return {"rows": rows, "misses": misses, "seconds": round(time.perf_counter() - t0, 1),
            "ok": len(rows) - len(misses)}


def compare(text: str, questions: str, a: tuple, b: tuple, open_world: bool) -> dict:
    """The same input with two sets of knowledge: the answers side by side."""
    ra = run_ask(a, "", text, questions, open_world, set())
    rb = run_ask(b, "", text, questions, open_world, set())
    rows = []
    for x, y in zip(ra["sentences"] + ra["questions"], rb["sentences"] + rb["questions"]):
        if not x["question"]:
            continue
        rows.append({"q": x["text"], "a": x.get("answer"), "b": y.get("answer"),
                     "differ": x.get("answer") != y.get("answer")})
    unread = [(x["text"], x.get("read"), y.get("read")) for x, y in zip(ra["sentences"], rb["sentences"])
              if not x["question"] and x.get("read") != y.get("read")]
    return {"rows": rows, "unread": unread, "error": ra["error"] or rb["error"]}
