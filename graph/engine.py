"""Reasoning over the NSM concept graph, without an LLM.

A *situation* is a small graph of entities and statements in the same
vocabulary as the cards: primes, and concepts as `concept:<id>`. The
engine works on it with the cards of out/graph:

* recognize  which concepts the situation is an instance of, with a score
             for partial matches (pattern matching with variable binding);
* expand     what a concept says about given participants (top-down: the
             card's statements instantiated on them);
* infer      forward chaining with the cards' infer rules until nothing new
             follows, every new statement with its confidence and source;
* spread     lens-weighted activation from the situation's primes and
             concepts, to rank cards by relevance (attention) before any
             matching is done.

    python graph/engine.py run graph/scenarios/insult.txt
    python graph/engine.py run graph/scenarios/insult.txt --lens motive
    python graph/engine.py expand angry Y=john X=mary
    python graph/engine.py card angry

Situations are written in a small text format; see graph/scenarios/ and
`parse` below. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPH = HERE / "out" / "graph"

VARIABLES = {"R", "X", "Y", "Z"}
LINK_WEIGHT = 0.5
FACTIVE = {"KNOW", "SEE", "HEAR"}               # «X knows that P» says P is so                              # a link between matched statements counts like half a statement
PERSONS = {"SOMEONE", "PEOPLE", "I", "YOU"}
REQUIRED_MODS = {"GOOD", "BAD", "BIG", "SMALL"}
DISCOURSE_MODS = {"THIS", "OTHER", "THE SAME"}
ROLES = ("subj", "obj", "content", "to", "with", "place", "about")
LENSES = ("emotion", "mental", "motive", "perception", "speech", "action", "event", "cause",
          "condition", "time_past", "time_future", "evaluation", "social", "body", "space",
          "existence", "quantity", "similarity", "life", "possession", "kinship")


# --- data -------------------------------------------------------------------

@dataclass
class Ent:
    id: str
    head: str                                  # a prime ("SOMEONE") or "concept:<id>"
    mods: frozenset = frozenset()
    quant: str | None = None
    of: str | None = None
    count: str | None = None
    name: str | None = None                    # a proper name, for rendering
    types: set = field(default_factory=set)    # concepts recognized for this entity


@dataclass
class Stmt:
    id: str
    pred: str
    args: dict
    mods: dict
    conf: float = 1.0
    lens: tuple = ()
    salience: float = 1.0
    quoted: bool = False
    source: str = "given"                      # given | rule:<card>#rN | expand:<card>
    because: tuple = ()                        # statement ids it was derived from
    asserted: bool = True                      # False: only the content of another statement (a thought, a want)
    line: int = 0                              # the explication line (card patterns)


@dataclass
class Graphlet:
    """A situation, or a card's own pattern: entities and statements."""
    ents: dict = field(default_factory=dict)
    stmts: dict = field(default_factory=dict)
    links: set = field(default_factory=set)    # (statement, rel, statement): BECAUSE, AFTER, OR...
    fresh: set = field(default_factory=set)    # entities the engine made up («some people», «something»)
    fired: set = field(default_factory=set)    # (card, rule, binding) already fired here

    def new_id(self, prefix: str) -> str:
        n = 1
        while f"{prefix}{n}" in self.ents or f"{prefix}{n}" in self.stmts:
            n += 1
        return f"{prefix}{n}"


@dataclass
class Rule:
    id: str
    card: str
    type: str                                  # recognize | infer
    if_: list
    then: list                                 # statement ids, or ["concept:<id>"]
    strength: float


@dataclass
class Card:
    id: str
    kind: str | None
    frame: str | None
    level: int | None
    area: str | None
    pattern: Graphlet
    rules: list
    links: list                                # (from, rel, to)


# --- prime names ------------------------------------------------------------

def _line(card, sid: str) -> int:
    return card.pattern.stmts[sid].line


def _norm(name: str) -> str:
    return re.sub(r"[^A-Z]", "", name.upper())


class Primes:
    ALIASES = {"BE": "BE (SOMEONE/SOMETHING)", "BESPEC": "BE (SOMEONE/SOMETHING)",
               "BEAT": "BE (SOMEWHERE)", "BEIN": "BE (SOMEWHERE)", "MINE": "(IS) MINE",
               "DONTWANT": "DON'T WANT", "THING": "SOMETHING", "PERSON": "SOMEONE",
               "SAME": "THE SAME", "ELSE": "OTHER", "MANY": "MUCH", "FEW": "LITTLE",
               "PLACE": "WHERE", "TIME": "WHEN", "LONG": "A LONG TIME", "SHORT": "A SHORT TIME"}

    def __init__(self, names):
        names = list(names)
        self.names = set(names)
        self.by_norm = {_norm(n): n for n in names}
        for alias, full in self.ALIASES.items():
            self.by_norm.setdefault(alias, full)

    def get(self, token: str) -> str | None:
        return self.by_norm.get(_norm(token))

    def term(self, token: str) -> str:
        """A prime, or a concept: «DO», «dont_want», «concept:give», «give»."""
        if token.startswith("concept:"):
            return token
        if token.isupper() or token.startswith("("):
            prime = self.get(token)
            if prime:
                return prime
            raise ValueError(f"not a prime: {token}")
        return f"concept:{token}"


# --- the engine -------------------------------------------------------------

class Engine:
    def __init__(self, folder: Path = GRAPH, nodes: list | None = None, edges: list | None = None):
        """The graph of out/graph, or the nodes and edges given (build.graph())."""
        if nodes is None:
            nodes = [json.loads(l) for l in (folder / "nodes.jsonl").read_text(encoding="utf-8").splitlines() if l]
            edges = [json.loads(l) for l in (folder / "edges.jsonl").read_text(encoding="utf-8").splitlines() if l]
        self.nodes = {n["id"]: n for n in nodes}
        out = defaultdict(list)
        for e in edges:
            out[e["from"]].append(e)
        self.primes = Primes(n["label"] for n in nodes if n["type"] == "prime")
        self.cards: dict[str, Card] = {}
        self._load_cards(out)
        self.uses = defaultdict(set)           # concept -> concepts it builds on, and back
        for e in edges:
            if e["rel"] in ("USES", "NEEDS"):
                a, b = e["from"][8:], e["to"][8:]
                self.uses[a].add(b)
                self.uses[b].add(a)
        self.parents = self._taxonomy(out)
        self.facts = {cid: self._card_facts(card) for cid, card in self.cards.items()}
        self._features()

    # loading

    def _load_cards(self, out) -> None:
        def term(node_id: str) -> str:
            return node_id[6:] if node_id.startswith("prime:") else node_id

        for nid, n in self.nodes.items():
            if n["type"] != "concept":
                continue
            cid = n["label"]
            g = Graphlet()
            stmt_ids = [e["to"] for e in out[nid] if e["rel"] == "DEFINED_BY"]
            if not stmt_ids:
                continue
            seen_ents: set[str] = set()

            def local(x: str) -> str:
                return x.split("#", 1)[1]

            def add_ent(eid: str) -> None:
                if eid in seen_ents:
                    return
                seen_ents.add(eid)
                en = self.nodes[eid]
                head, mods, of, count = None, set(), None, None
                for e in out[eid]:
                    if e["rel"] == "HEAD":
                        head = term(e["to"])
                    elif e["rel"] == "MOD":
                        mods.add(term(e["to"]))
                    elif e["rel"] == "OF":
                        of = local(e["to"])
                        add_ent(e["to"])
                    elif e["rel"] == "COUNT":
                        count = local(e["to"])
                        add_ent(e["to"])
                g.ents[local(eid)] = Ent(local(eid), head, frozenset(mods), en.get("quant"), of, count,
                                         name=en.get("word"))

            links = []
            for sid in stmt_ids:
                sn = self.nodes[sid]
                pred, args = None, {}
                for e in out[sid]:
                    if e["rel"] == "PRED":
                        pred = term(e["to"])
                    elif e["rel"].startswith("ARG:"):
                        args[e["rel"][4:]] = local(e["to"])
                        if e["to"].startswith("ent:"):
                            add_ent(e["to"])
                    elif e["rel"] in ("BECAUSE", "IF", "WHEN", "BEFORE", "AFTER", "OR", "LIKE", "THE SAME", "PART"):
                        links.append((local(sid), e["rel"], local(e["to"])))
                g.stmts[local(sid)] = Stmt(local(sid), pred, args, dict(sn.get("mods") or {}),
                                           lens=tuple(sn.get("lens") or ()), salience=sn.get("salience", 1.0),
                                           quoted=sn.get("quoted", False), source=f"card:{cid}",
                                           line=sn.get("line", 0))
            g.links = set(links)
            self.cards[cid] = Card(cid, n.get("kind"), n.get("frame"), n.get("level"), n.get("area"), g, [], links)
        for rid, rn in self.nodes.items():
            if rn["type"] != "rule" or rn["card"] not in self.cards:
                continue
            if_ = [e["to"].split("#", 1)[1] for e in out[rid] if e["rel"] == "RULE_IF"]
            then = [e["to"] if e["to"].startswith("concept:") else e["to"].split("#", 1)[1]
                    for e in out[rid] if e["rel"] == "RULE_THEN"]
            self.cards[rn["card"]].rules.append(Rule(rid.split("#", 1)[1], rn["card"], rn["rule_type"],
                                                     if_, then, rn["strength"]))

    @staticmethod
    def _card_facts(card: Card) -> set:
        """The card's statements that it states as so: not quoted, and either the first on
        their line or not held by another statement except as what someone knows/sees/hears."""
        pg = card.pattern
        holders = defaultdict(set)
        for s in pg.stmts.values():
            for r in ("content", "about"):
                if s.args.get(r) in pg.stmts:
                    holders[s.args[r]].add(s.pred)
        first = {}
        for sid in sorted(pg.stmts, key=lambda s: int(s[1:])):
            first.setdefault(_line(card, sid), sid)
        facts = set()
        for sid, s in pg.stmts.items():
            if s.quoted:
                continue
            if not holders[sid] or holders[sid] <= FACTIVE or first.get(_line(card, sid)) == sid:
                facts.add(sid)
        return facts

    def _taxonomy(self, out) -> dict[str, set]:
        """Concept -> its genus: KIND_OF / PART_OF... only KIND_OF, plus the genus line and R's head."""
        parents = defaultdict(set)
        for nid, n in self.nodes.items():
            if n["type"] != "concept":
                continue
            for e in out[nid]:
                if e["rel"] == "KIND_OF":
                    parents[f"concept:{n['label']}"].add(e["to"])
        for cid, card in self.cards.items():
            r = card.pattern.ents.get("R")
            if not r:
                continue
            parents[f"concept:{cid}"].add(r.head)
            for s in card.pattern.stmts.values():
                if s.pred == "BE (SOMEONE/SOMETHING)" and s.args.get("subj") == "R" and "obj" in s.args:
                    head = card.pattern.ents[s.args["obj"]].head
                    if head not in ("KIND", "PART", "SOMETHING"):
                        parents[f"concept:{cid}"].add(head)
        return parents

    def ancestors(self, head: str) -> set[str]:
        seen, todo = {head}, [head]
        while todo:
            for p in self.parents.get(todo.pop(), ()):
                if p not in seen:
                    seen.add(p)
                    todo.append(p)
        return seen

    # --- matching -----------------------------------------------------------

    def heads_of(self, e: Ent) -> set[str]:
        heads = self.ancestors(e.head)
        for t in e.types:
            heads |= self.ancestors(f"concept:{t}")
        return heads

    def ent_score(self, p: Ent, s: Ent) -> float:
        heads = self.heads_of(s)
        person = bool(heads & PERSONS)
        if p.head in heads:
            score = 1.0
        elif p.head == "SOMETHING" and not person:
            score = 0.9
        elif p.head in ("SOMEONE", "I", "YOU") and person:
            score = 0.95
        elif p.head == "PEOPLE" and person and not s.name and (s.head == "PEOPLE" or s.quant not in (None, "ONE")):
            score = 0.8
        else:
            return 0.0
        for m in p.mods - DISCOURSE_MODS:
            if m not in s.mods:
                if m in REQUIRED_MODS:
                    return 0.0
                score *= 0.9
        return score

    @staticmethod
    def mods_score(p: dict, s: dict) -> float:
        if p.get("polarity", "pos") != s.get("polarity", "pos"):
            return 0.0
        score = 1.0
        pm, sm = p.get("modality"), s.get("modality")
        if pm != sm:
            score *= {(None, "CAN"): 0.7, (None, "MAYBE"): 0.6, ("CAN", None): 0.9, ("CAN", "MAYBE"): 0.8,
                      ("MAYBE", None): 0.9, ("MAYBE", "CAN"): 0.9}.get((pm, sm), 0.5)
        for key in ("time", "degree", "duration", "place_rel"):
            pv, sv = p.get(key), s.get(key)
            if pv and pv != sv:
                score *= 0.9 if sv is None else 0.6
        return score

    def match_stmt(self, pg: Graphlet, sg: Graphlet, pid: str, sid: str, b: dict, q: dict):
        """Yield (binding, qualities) for pattern statement pid matched to situation statement sid."""
        p, s = pg.stmts[pid], sg.stmts[sid]
        if pid in b:
            if b[pid] == sid:
                yield b, q
            return
        if p.pred != s.pred:
            return
        base = self.mods_score(p.mods, s.mods)
        if base == 0:
            return
        b = {**b, pid: sid}
        q = {**q, pid: base * s.conf}
        yield from self._match_args(pg, sg, pid, sid, [r for r in ROLES if r in p.args], b, q)

    def _match_args(self, pg, sg, pid, sid, roles, b, q):
        if not roles:
            yield b, q
            return
        role, rest = roles[0], roles[1:]
        p, s = pg.stmts[pid], sg.stmts[sid]
        ptarget, starget = p.args[role], s.args.get(role)
        if starget is None:
            if role == "subj":
                return
            q = {**q, pid: q[pid] * (0.6 if role == "content" else 0.8)}
            yield from self._match_args(pg, sg, pid, sid, rest, b, q)
            return
        if ptarget in pg.stmts:
            if starget not in sg.stmts:
                return
            for b2, q2 in self.match_stmt(pg, sg, ptarget, starget, b, q):
                yield from self._match_args(pg, sg, pid, sid, rest, b2, q2)
            return
        if starget not in sg.ents:
            return
        for b2, factor in self.match_ent(pg, sg, ptarget, starget, b):
            q2 = {**q, pid: q[pid] * factor}
            yield from self._match_args(pg, sg, pid, sid, rest, b2, q2)

    def match_ent(self, pg, sg, pe_id, se_id, b):
        if pe_id in b:
            if b[pe_id] == se_id:
                yield b, 1.0
            return
        if pe_id in VARIABLES and any(b.get(v) == se_id for v in VARIABLES if v != pe_id):
            return
        score = self.ent_score(pg.ents[pe_id], sg.ents[se_id])
        if score == 0:
            return
        b = {**b, pe_id: se_id}
        pe, se = pg.ents[pe_id], sg.ents[se_id]
        if pe.of and se.of:
            for b2, f in self.match_ent(pg, sg, pe.of, se.of, b):
                yield b2, score * f
            return
        yield b, score * (0.9 if pe.of else 1.0)

    def match(self, card: Card, stmt_ids: list, sg: Graphlet, bind: dict | None = None, use_links: bool = True):
        """Best binding of the card's statements to the situation: (score, binding, qualities).

        With use_links, links between the statements (BECAUSE, AFTER…) count too: they
        tell «tomorrow» from «yesterday». Inference leaves them out: a situation
        seldom says «because» or «when» about its own statements.
        """
        pg = card.pattern
        scope = self._closure(pg, stmt_ids)
        weight = {sid: pg.stmts[sid].salience or 0.1 for sid in scope}
        inside = set(scope)
        links = [(f, rel, to) for f, rel, to in card.links if f in inside and to in inside] if use_links else []
        total = sum(weight.values()) + LINK_WEIGHT * len(links)
        nested = {pg.stmts[s].args[r] for s in scope for r in ("content", "about")
                  if r in pg.stmts[s].args and pg.stmts[s].args[r] in pg.stmts}
        top = sorted((s for s in scope if s not in nested), key=lambda s: -weight[s])
        index, every = defaultdict(list), defaultdict(list)
        for sid, st in sg.stmts.items():
            every[st.pred].append(sid)
            if st.asserted:
                index[st.pred].append(sid)
        facts = self.facts.get(card.id, set())
        best = [0.0, {}, {}]

        def value(q, b):
            held = sum(1 for f, rel, to in links if f in b and to in b and (b[f], rel, b[to]) in sg.links)
            return (sum(weight[s] * q.get(s, 0) for s in scope) + LINK_WEIGHT * held) / total

        def upper(i, q):
            return (sum(weight[s] * q.get(s, 0) for s in scope)
                    + sum(self._subtree(pg, s, weight) for s in top[i:]) + LINK_WEIGHT * len(links)) / total

        def walk(i, b, q):
            if upper(i, q) <= best[0] + 1e-9:
                return
            if i == len(top):
                v = value(q, b)
                if v > best[0]:
                    best[:] = [v, b, q]
                return
            pid = top[i]
            if pid not in b:
                for sid in (index if pid in facts else every).get(pg.stmts[pid].pred, ()):
                    for b2, q2 in self.match_stmt(pg, sg, pid, sid, b, q):
                        walk(i + 1, b2, q2)
            walk(i + 1, b, q)

        walk(0, dict(bind or {}), {})
        return best[0], best[1], best[2]

    @staticmethod
    def _closure(pg: Graphlet, ids) -> list:
        out, todo = [], list(ids)
        while todo:
            sid = todo.pop()
            if sid in out or sid not in pg.stmts:
                continue
            out.append(sid)
            for r in ("content", "about"):
                t = pg.stmts[sid].args.get(r)
                if t in pg.stmts:
                    todo.append(t)
        return out

    @staticmethod
    def _subtree(pg, sid, weight) -> float:
        total, todo, seen = 0.0, [sid], set()
        while todo:
            s = todo.pop()
            if s in seen or s not in weight:
                continue
            seen.add(s)
            total += weight[s]
            for r in ("content", "about"):
                t = pg.stmts[s].args.get(r)
                if t in pg.stmts:
                    todo.append(t)
        return total

    # --- recognize ----------------------------------------------------------

    def recognize(self, sg: Graphlet, threshold: float = 0.75, candidates=None, top: int = 10):
        """Concepts the situation is an instance of: [(score, card, binding)], best first."""
        found = []
        for cid in candidates or self.cards:
            card = self.cards[cid]
            for rule in card.rules:
                if rule.type != "recognize":
                    continue
                score, b, _ = self.match(card, rule.if_, sg)
                if score >= threshold:
                    size = len(self._closure(card.pattern, rule.if_))
                    found.append((round(score, 3), cid, {k: v for k, v in b.items() if k in VARIABLES}, size))
        best: dict[str, tuple] = {}
        for item in found:
            if item[1] not in best or item[0] > best[item[1]][0]:
                best[item[1]] = item
        # equal scores: the more specific card (more statements matched) first
        ranked = sorted(best.values(), key=lambda x: (-x[0], -x[3], self.cards[x[1]].level or 0))
        return [x[:3] for x in ranked[:top]]

    # --- instantiate: expand and infer ------------------------------------------

    def _ent_key(self, sg: Graphlet, eid: str):
        e = sg.ents.get(eid)
        if e is None or e.name or e.types or (self.heads_of(e) & PERSONS and eid not in sg.fresh):
            return eid
        return ("thing", e.head, e.mods - DISCOURSE_MODS, e.quant)

    def _signature(self, sg: Graphlet, st: Stmt) -> tuple:
        """Two statements say the same if they match here: people by identity, things by kind."""
        args = tuple(sorted((r, self._signature(sg, sg.stmts[t]) if t in sg.stmts else self._ent_key(sg, t))
                            for r, t in st.args.items()))
        mods = tuple(sorted((k, v) for k, v in st.mods.items() if k in ("polarity", "modality")))
        return st.pred, args, mods

    def instantiate(self, card: Card, pid: str, b: dict, sg: Graphlet, conf: float, source: str,
                    because: tuple, made: list, asserted: bool = True) -> str:
        """Put pattern statement pid into the situation under binding b; returns the situation id.

        Statements it holds as content (a thought, a want) are put in as not asserted.
        """
        if pid in b:
            if asserted and b[pid] in sg.stmts and not sg.stmts[b[pid]].asserted:
                sg.stmts[b[pid]].asserted = True
                made.append(b[pid])
            return b[pid]
        pg = card.pattern
        p = pg.stmts[pid]
        args = {}
        for role, target in p.args.items():
            if target in pg.stmts:
                args[role] = self.instantiate(card, target, b, sg, conf, source, because, made, asserted=False)
            else:
                args[role] = self._ent(card, target, b, sg)
        sid = sg.new_id("i")
        st = Stmt(sid, p.pred, args, dict(p.mods), conf=round(conf, 3), lens=p.lens, salience=p.salience,
                  quoted=p.quoted, source=source, because=because, asserted=asserted)
        sg.stmts[sid] = st
        sig = self._signature(sg, st)
        del sg.stmts[sid]
        for other in sg.stmts.values():
            if self._signature(sg, other) == sig:
                b[pid] = other.id
                if asserted and not other.asserted:
                    other.asserted = True
                    other.conf, other.source = st.conf, source
                    other.because = tuple(x for x in because if x != other.id)
                    made.append(other.id)
                return other.id
        sg.stmts[sid] = st
        b[pid] = sid
        if asserted:
            made.append(sid)
        return sid

    @staticmethod
    def _nested(pg: Graphlet, ids) -> set:
        """Statements that ids hold as content or topic."""
        return {pg.stmts[s].args[r] for s in ids if s in pg.stmts for r in ("content", "about")
                if pg.stmts[s].args.get(r) in pg.stmts}

    def _ent(self, card: Card, pe_id: str, b: dict, sg: Graphlet) -> str:
        if pe_id in b:
            return b[pe_id]
        pe = card.pattern.ents[pe_id]
        of = self._ent(card, pe.of, b, sg) if pe.of else None       # the owner first: it takes its own id
        if pe_id in b:                                              # (a cycle through `of` bound it already)
            return b[pe_id]
        eid = sg.new_id("n")
        sg.ents[eid] = Ent(eid, pe.head, pe.mods - DISCOURSE_MODS, pe.quant, of, None, pe.name)
        sg.fresh.add(eid)
        b[pe_id] = eid
        if pe.count:
            sg.ents[eid].count = self._ent(card, pe.count, b, sg)
        return eid

    @staticmethod
    def _copy_links(card: Card, b: dict, sg: Graphlet) -> None:
        for f, rel, to in card.links:
            if f in b and to in b and b[f] in sg.stmts and b[to] in sg.stmts:
                sg.links.add((b[f], rel, b[to]))

    def expand(self, sg: Graphlet, cid: str, bind: dict) -> list:
        """The card's statements about the bound participants (top-down)."""
        card = self.cards[cid]
        b = dict(bind)
        made: list = []
        facts = self.facts[cid]
        for pid in sorted(card.pattern.stmts, key=lambda s: int(s[1:])):
            self.instantiate(card, pid, b, sg, 1.0, f"expand:{cid}", (), made, asserted=pid in facts)
        self._copy_links(card, b, sg)
        if "R" in b and b["R"] in sg.ents:
            sg.ents[b["R"]].types.add(cid)
        return made

    def _needs_people(self, card: Card, rule: Rule, b: dict) -> bool:
        """Would the rule's conclusion introduce a participant (R/X/Y/Z) the match left unbound?"""
        pg = card.pattern
        for sid in self._closure(pg, [t for t in rule.then if t in pg.stmts]):
            for t in pg.stmts[sid].args.values():
                if t in VARIABLES and t not in b:
                    return True
        return False

    def infer(self, sg: Graphlet, max_steps: int = 5, threshold: float = 0.95, candidates=None,
              invent_people: bool = False, seeds: dict | None = None) -> list:
        """Forward chaining with the infer rules; returns the new statement ids in order.

        A rule whose conclusion is about a participant its premises did not
        bind («X feels bad -> X says words to Y») fires only with invent_people.
        `seeds` (card -> binding of its participants) come from recognition: the
        rules of a recognized card are also tried with its participants bound, so
        «promise» knows who Y is when only X's failure is stated.
        """
        made: list = []
        fired = sg.fired
        for _ in range(max_steps):
            before = len(made)
            for cid in candidates or self.cards:
                card = self.cards[cid]
                starts = [None] + ([seeds[cid]] if seeds and cid in seeds else [])
                for rule in card.rules:
                    if rule.type != "infer":
                        continue
                    for start in starts:
                        self._fire(card, rule, sg, start, threshold, invent_people, fired, made)
            if len(made) == before:
                break
        return made

    def _fire(self, card, rule, sg, start, threshold, invent_people, fired, made) -> None:
        score, b, q = self.match(card, rule.if_, sg, bind=start, use_links=False)
        if score < threshold:
            return
        if not invent_people and self._needs_people(card, rule, b):
            return
        key = (card.id, rule.id, tuple(sorted(b.items())))
        if key in fired:
            return
        fired.add(key)
        used = tuple(b[s] for s in self._closure(card.pattern, rule.if_) if s in b)
        conf = rule.strength * score * min((sg.stmts[s].conf for s in used), default=1.0)
        b2 = dict(b)
        nested = self._nested(card.pattern, rule.then) - self.facts[card.id]
        for pid in rule.then:
            if pid not in nested:
                self.instantiate(card, pid, b2, sg, conf, f"rule:{card.id}#{rule.id}", used, made)
        self._copy_links(card, b2, sg)

    # --- spread: lens-weighted activation over cards ----------------------------

    def _features(self) -> None:
        """Card -> weighted features: the primes and concepts its statements use, per lens."""
        self.feat = {}                          # cid -> {feature: [weight, lens set]}
        df = defaultdict(int)
        for cid, card in self.cards.items():
            f: dict = {}
            for s in card.pattern.stmts.values():
                heads = [s.pred] + [card.pattern.ents[t].head for t in s.args.values() if t in card.pattern.ents]
                heads += [m for t in s.args.values() if t in card.pattern.ents
                          for m in card.pattern.ents[t].mods - DISCOURSE_MODS]
                for h in heads:
                    w, lenses = f.get(h, (0.0, set()))
                    f[h] = (w + (s.salience or 0.1), lenses | set(s.lens))
            f[f"concept:{cid}"] = (2.0, set())
            self.feat[cid] = f
            for h in f:
                df[h] += 1
        n = len(self.cards)
        self.idf = {h: math.log((n + 1) / (c + 0.5)) for h, c in df.items()}

    def spread(self, sg: Graphlet, lens: str | None = None, top: int = 10, hop: float = 0.3):
        """Cards ranked by activation from the situation's features, boosted by lens."""
        seeds = defaultdict(float)
        for st in sg.stmts.values():
            seeds[st.pred] += 1
            for t in st.args.values():
                if t in sg.ents:
                    e = sg.ents[t]
                    seeds[e.head] += 0.5
                    for m in e.mods:
                        seeds[m] += 0.5
                    for typ in e.types:
                        seeds[f"concept:{typ}"] += 1
        act = {}
        for cid, f in self.feat.items():
            a = 0.0
            for h, (w, lenses) in f.items():
                if h in seeds:
                    boost = 3.0 if lens and lens in lenses else 1.0
                    a += seeds[h] * w * self.idf[h] * boost
            act[cid] = a / math.sqrt(sum(w for w, _ in f.values()))
        if lens:
            for cid, f in self.feat.items():
                if not any(lens in lenses for _, lenses in f.values()):
                    act[cid] *= 0.3
        spread = dict(act)
        for cid, a in act.items():
            for other in self.uses.get(cid, ()):
                if other in spread:
                    spread[other] += hop * a / max(1, len(self.uses[cid]))
        return sorted(((round(v, 3), c) for c, v in spread.items() if v > 0), reverse=True)[:top]

    # --- one call -----------------------------------------------------------

    def think(self, sg: Graphlet, lens: str | None = None, attend: int | None = 20, rounds: int = 3):
        """spread -> recognize -> infer. Returns a report dict.

        Recognition tries every card. Inference uses only the cards in focus:
        the `attend` most activated ones plus the recognized ones (None: all
        cards). A card's rules are about its own context, so a generic rule
        («something happens -> something moves» of `wind`) should not fire
        in a scene the card has nothing to do with.
        """
        t0 = time.perf_counter()
        focus = self.spread(sg, lens, top=len(self.cards))
        first = None
        inferred: list = []
        for _ in range(rounds):
            # recognize, then infer; what follows can complete a pattern («angry» needs the
            # bad feeling), so recognize again, until a round adds nothing
            recognized = self.recognize(sg)
            for score, cid, b in recognized:
                if "R" in b and b["R"] in sg.ents:
                    sg.ents[b["R"]].types.add(cid)
            if first is None:
                first = {c for _, c, _ in recognized}
            candidates = None
            if attend:
                candidates = list(dict.fromkeys([c for _, c, _ in recognized] + [c for _, c in focus[:attend]]))
            seeds = {cid: b for _, cid, b in recognized}
            new = self.infer(sg, candidates=candidates, seeds=seeds)
            inferred += new
            if not new:
                break
        else:
            recognized = self.recognize(sg)
        ms = (time.perf_counter() - t0) * 1000
        return {"focus": focus[:10], "recognized": recognized, "inferred": inferred,
                "new_concepts": [c for _, c, _ in recognized if c not in first], "ms": round(ms, 1)}


# --- the situation format ----------------------------------------------------------

def parse(text: str, primes: Primes) -> Graphlet:
    """
        john = SOMEONE name=John          an entity: id = HEAD [MODS] [quant=Q] [of=E] [name=N] [is=concept]
        insult = SOMETHING BAD
        s1: DO subj=mary obj=insult to=john time=BEFORE
        s2: THINK subj=john about=s1 content=s3
        s3: DO subj=mary obj=insult to=john quoted
        s4: HAPPEN subj=x not can          flags: not can maybe very more; quoted / embedded: only the
                                           content of another statement, not a fact; key=value for mods
        link s3 BECAUSE s1                 a link between statements: BECAUSE IF WHEN BEFORE AFTER OR LIKE
    """
    g = Graphlet()
    pending = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if re.match(r"^\w+\s*=", line):
            eid, rest = (x.strip() for x in line.split("=", 1))
            toks = rest.split()
            head = primes.term(toks[0])
            ent = Ent(eid, head)
            mods = set()
            for tok in toks[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "name":
                        ent.name = v.replace("_", " ")
                    elif k == "quant":
                        ent.quant = primes.term(v)
                    elif k in ("of", "count"):
                        setattr(ent, k, v)
                    elif k == "is":
                        ent.types.add(v)
                    else:
                        raise ValueError(f"unknown entity key {k} in: {raw}")
                else:
                    mods.add(primes.term(tok))
            ent.mods = frozenset(mods)
            g.ents[eid] = ent
            continue
        if line.startswith("link "):
            _, a, rel, b = line.split(None, 1)[0], *re.match(r"link\s+(\w+)\s+(.+?)\s+(\w+)$", line).groups()
            g.links.add((a, rel.upper(), b))
            continue
        m = re.match(r"^(\w+)\s*:\s*(.+)$", line)
        if not m:
            raise ValueError(f"cannot read: {raw}")
        sid, rest = m.groups()
        # a predicate can have spaces: everything before the first key=value or flag
        toks = rest.split()
        pred_toks = []
        while toks and "=" not in toks[0] and toks[0].lower() not in ("not", "can", "maybe", "very", "more", "quoted", "embedded"):
            pred_toks.append(toks.pop(0))
        pred = primes.term("_".join(pred_toks) if pred_toks[0].isupper() else pred_toks[0])
        args, mods, quoted, embedded = {}, {}, False, False
        for tok in toks:
            low = tok.lower()
            if low == "not":
                mods["polarity"] = "neg"
            elif low in ("can", "maybe"):
                mods["modality"] = low.upper()
            elif low in ("very", "more"):
                mods["degree"] = low.upper()
            elif low == "quoted":
                quoted = True
            elif low == "embedded":
                embedded = True
            else:
                k, v = tok.split("=", 1)
                if k in ROLES:
                    args[k] = v
                elif k in ("time", "duration", "place_rel", "degree", "modality"):
                    mods[k] = primes.term(v)
                elif k == "conf":
                    pending.append((sid, float(v)))
                else:
                    raise ValueError(f"unknown key {k} in: {raw}")
        g.stmts[sid] = Stmt(sid, pred, args, mods, quoted=quoted, asserted=not (quoted or embedded))
    for sid, conf in pending:
        g.stmts[sid].conf = conf
    for st in g.stmts.values():
        for r, t in st.args.items():
            if t not in g.ents and t not in g.stmts:
                raise ValueError(f"{st.id}: {r}={t} is neither an entity nor a statement")
    for a, rel, b in g.links:
        if a not in g.stmts or b not in g.stmts:
            raise ValueError(f"link {a} {rel} {b}: not statements")
    return g


# --- rendering ---------------------------------------------------------------------

VERBS = {  # pred: (base, 3rd person, past)
    "THINK": ("think", "thinks", "thought"), "KNOW": ("know", "knows", "knew"),
    "WANT": ("want", "wants", "wanted"), "DON'T WANT": ("want", "wants", "wanted"),
    "FEEL": ("feel", "feels", "felt"), "SEE": ("see", "sees", "saw"), "HEAR": ("hear", "hears", "heard"),
    "SAY": ("say", "says", "said"), "DO": ("do", "does", "did"), "HAPPEN": ("happen", "happens", "happened"),
    "MOVE": ("move", "moves", "moved"), "LIVE": ("live", "lives", "lived"), "DIE": ("die", "dies", "died"),
    "TOUCH": ("touch", "touches", "touched"), "BE (SOMEWHERE)": ("be", "is", "was"),
    "BE (SOMEONE/SOMETHING)": ("be", "is", "was"), "THERE IS": ("be", "is", "was"),
    "(IS) MINE": ("be", "is", "was"), "LIKE": ("be", "is", "was"),
}
COMPLEMENT = {"TRUE": "true", "GOOD": "good", "BAD": "bad", "BIG": "big", "SMALL": "small"}
QUANT = {"ONE": "one", "TWO": "two", "SOME": "some", "ALL": "all", "MUCH": "many", "LITTLE": "few"}


def render_ent(g: Graphlet, eid: str, seen: frozenset = frozenset()) -> str:
    e = g.ents[eid]
    if e.name:
        return e.name
    head = e.head[8:].replace("_", " ") if e.head.startswith("concept:") else e.head.lower()
    head = {"where": "place", "when": "time", "(is) mine": "something"}.get(head, head)
    mods = [m.lower() for m in sorted(e.mods) if m in REQUIRED_MODS]
    quant = QUANT.get(e.quant or "", "")
    if head in ("someone", "something") and mods:
        text = f"{head} {' '.join(mods)}"
    else:
        text = " ".join(x for x in (quant, *mods, head) if x)
    if e.of and e.of in g.ents and e.of not in seen and e.of != eid:
        text += f" of {render_ent(g, e.of, seen | {eid})}"
    return f"{text} [{eid}]"


def render(g: Graphlet, sid: str, depth: int = 0) -> str:
    s = g.stmts[sid]
    a = s.args
    subj = render_ent(g, a["subj"]) if a.get("subj") in g.ents else ("it" if a.get("subj") else "")
    past = s.mods.get("time") == "BEFORE"
    neg = s.mods.get("polarity") == "neg" or s.pred == "DON'T WANT"
    modal = s.mods.get("modality")
    if s.pred.startswith("concept:"):
        base = f"[{s.pred[8:].replace('_', ' ')}]"
        verb = (base, base, base)
    elif s.pred in COMPLEMENT:
        verb = ("be", "is", "was")
    else:
        verb = VERBS.get(s.pred, (s.pred.lower(),) * 3)
    be = verb[0] == "be"
    se = g.ents.get(a.get("subj", ""))
    plural = bool(se) and not se.name and (se.head == "PEOPLE" or se.quant in ("TWO", "SOME", "ALL", "MUCH", "LITTLE"))
    if plural:
        verb = (verb[0], "are" if be else verb[0], "were" if be else verb[2])
    if modal == "CAN":
        vp = ("could" if past else "can") + (" not " if neg else " ") + verb[0]
    elif neg:
        aux = verb[2] if be and past else verb[1] if be else "did" if past else "do" if plural else "does"
        vp = f"{aux} not" + ("" if be else f" {verb[0]}")
    else:
        vp = verb[2] if past else verb[1]
    if modal == "MAYBE":
        vp = "maybe " + vp
    if s.pred == "THERE IS":
        words = ["there", vp, render_ent(g, a["subj"]) if a.get("subj") in g.ents else "something"]
    elif s.pred == "LIKE":
        words = [subj, vp, "like"]
    elif s.pred in COMPLEMENT:
        words = [subj or "it", vp, COMPLEMENT[s.pred]]
    else:
        words = [subj, vp]
    if s.pred == "(IS) MINE":
        words.append("someone's")
    for role, prep in (("obj", ""), ("to", "to"), ("with", "with"), ("place", None), ("about", "about")):
        t = a.get(role)
        if t is None or (role == "subj"):
            continue
        if role == "place":
            prep = {"INSIDE": "inside", "ABOVE": "above", "BELOW": "below", "NEAR": "near", "FAR": "far from",
                    "SIDE": "on one side of", "HERE": "here at"}.get(s.mods.get("place_rel"), "in")
        text = render_ent(g, t) if t in g.ents else f"[{render(g, t, depth + 1)}]"
        words += [prep, text] if prep else [text]
    if "content" in a and a["content"] in g.stmts:
        inner = render(g, a["content"], depth + 1)
        joiner = {"THINK": ": ", "SAY": ": ", "KNOW": " that ", "WANT": " this: ", "DON'T WANT": " this: ",
                  "FEEL": " like this: "}.get(s.pred, ": ")
        return " ".join(w for w in words if w) + joiner + (f"“{inner}”" if g.stmts[a["content"]].quoted else inner)
    tail = {"A LONG TIME": " for a long time", "A SHORT TIME": " for a short time",
            "FOR SOME TIME": " for some time", "MOMENT": " for a moment"}.get(s.mods.get("duration"), "")
    if s.mods.get("degree") == "VERY":
        tail += " (very)"
    elif s.mods.get("degree") == "MORE":
        tail += " (more)"
    return " ".join(w for w in words if w) + tail


def explain(g: Graphlet, sid: str) -> str:
    s = g.stmts[sid]
    lens = ",".join(s.lens)
    why = f" because of {', '.join(s.because)}" if s.because else ""
    return f"{sid}: {render(g, sid)}   (conf {s.conf}; {s.source}{why}; lens {lens})"


# --- CLI ---------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="think about a situation file")
    r.add_argument("file")
    r.add_argument("--lens", choices=LENSES)
    r.add_argument("--attend", type=int, default=20, help="infer with the N most activated cards (0: all)")
    e = sub.add_parser("expand", help="what a concept says about participants: expand angry Y=john X=mary")
    e.add_argument("card")
    e.add_argument("bind", nargs="*")
    e.add_argument("--lens", choices=LENSES)
    c = sub.add_parser("card", help="show a card's statements and rules")
    c.add_argument("card")
    args = ap.parse_args()

    eng = Engine()
    if args.cmd == "card":
        card = eng.cards[args.card]
        print(f"{card.id} ({card.kind}; {card.frame}; level {card.level}, {card.area})")
        for sid in card.pattern.stmts:
            print(" ", explain(card.pattern, sid))
        for rule in card.rules:
            print(f"  {rule.id} {rule.type}: {rule.if_} -> {rule.then} ({rule.strength})")
        for link in card.links:
            print("  link", *link)
        return
    if args.cmd == "expand":
        g = Graphlet()
        bind = {}
        for item in args.bind:
            var, name = item.split("=", 1)
            g.ents[name] = Ent(name, "SOMEONE", name=name.capitalize())
            bind[var] = name
        made = eng.expand(g, args.card, bind)
        made += eng.infer(g)
        for sid in made:
            if not args.lens or args.lens in g.stmts[sid].lens:
                print(explain(g, sid))
        return

    g = parse(Path(args.file).read_text(encoding="utf-8"), eng.primes)
    given = list(g.stmts)
    report = eng.think(g, lens=args.lens, attend=args.attend)
    print("situation:")
    for sid in given:
        print("  " + explain(g, sid))
    print(f"\nattention{' (lens ' + args.lens + ')' if args.lens else ''}: "
          + ", ".join(f"{c} {a}" for a, c in report["focus"]))
    print("\nrecognized:")
    for score, cid, b in report["recognized"]:
        who = ", ".join(f"{k}={g.ents[v].name or v}" for k, v in sorted(b.items()))
        new = "  <- after inference" if cid in report["new_concepts"] else ""
        print(f"  {score:.2f} {cid}  ({eng.cards[cid].frame}; {who}){new}")
    print("\ninferred:")
    shown = [s for s in report["inferred"] if not args.lens or args.lens in g.stmts[s].lens]
    for sid in shown:
        print("  " + explain(g, sid))
    if not shown:
        print("  (nothing new" + (" under this lens)" if args.lens else ")"))
    print(f"\n{report['ms']} ms, {len(eng.cards)} cards")


if __name__ == "__main__":
    main()
