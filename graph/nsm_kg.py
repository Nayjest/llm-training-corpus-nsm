"""The NSM concept cards as kg.py knowledge, and NSM situations as kg.py facts.

    python graph/nsm_kg.py compile                  # out/graph -> knowledge/cards.kg
    python graph/nsm_kg.py run graph/scenarios/insult.txt
    python graph/nsm_kg.py run graph/scenarios/lie.txt --suppose "s7: SAY subj=tom obj=story to=anna not"

`compile` is the bridge from the LLM's conversion to the kernel, run once,
offline: every card becomes three rules of cards.kg, all data:

* recognize:CARD  a soft rule: the card's recognize pattern, each statement a
                  part weighted by its salience; it makes a frame (`frame ?f CARD`,
                  `plays ?f X ?x`) whose weight is the score;
* infer:CARD#rN   a soft rule: the premises as parts, the conclusion made as new
                  statements; a recognized frame of the card binds its people first;
* expand:CARD     the whole card put on given participants (`expand ?q CARD`,
                  `binds ?q X ?x`): what the concept says about them.

How close an entity or a modifier is to what a card asks for is knowledge too
(knowledge/situations.kg). Nothing here runs at question time except turning
the situation text into facts and the facts back into English.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from engine import (DISCOURSE_MODS, PERSONS, REQUIRED_MODS, VARIABLES, Engine, Ent, Graphlet,  # noqa: E402
                    Stmt, explain as explain_stmt, parse as parse_situation, render)
from kg import CTX, KG, WORLD, Store, explain, load  # noqa: E402

CARDS_KG = HERE / "knowledge" / "cards.kg"
KEYS = ("time", "degree", "duration", "place_rel")
ROLE_PENALTY = {"content": 0.6}          # a role the card names and the situation leaves out
DEFAULT_PENALTY = 0.8
LINK_WEIGHT = 0.5
ATTEND = 0.45                            # the share of a card's distinctive features that brings it into focus


def q(x) -> str:
    return shlex.quote(str(x))


# --- compiling the cards ---------------------------------------------------------------

class Compiler:
    def __init__(self, eng: Engine):
        self.eng = eng
        self.pred_names = {s.pred for c in eng.cards.values() for s in c.pattern.stmts.values()}
        self.mod_names = {m for c in eng.cards.values() for e in c.pattern.ents.values() for m in e.mods}

    def ev(self, eid: str) -> str:
        return f"?E_{eid}"

    def sv(self, sid: str) -> str:
        return f"?S_{sid}"

    def made_vars(self, made: set) -> list:
        """The variables of new nodes (statements, then entities), in a fixed order."""
        num = lambda v: (len(v), v)                     # ?S_s2 before ?S_s10
        return sorted((self.sv(s) for s in made if not isinstance(s, tuple)), key=num) + \
            sorted((self.ev(x[1]) for x in made if isinstance(x, tuple)), key=num)

    def ent_checks(self, pg: Graphlet, eid: str, seen=frozenset()):
        """(atoms that must hold, maybe blocks) for a card entity."""
        e = pg.ents[eid]
        v = self.ev(eid)
        atoms = [f"isa {v} {q(e.head)}"]
        maybes = []
        for m in sorted(e.mods - DISCOURSE_MODS):
            if m in REQUIRED_MODS:
                atoms.append(f"mod {v} {q(m)}")
            else:
                maybes.append((0.9, [f"mod {v} {q(m)}"]))
        if e.of and e.of in pg.ents and e.of not in seen and e.of != eid:
            inner, inner_maybes = self.ent_checks(pg, e.of, seen | {eid})
            maybes.append((0.9, [f"of {v} {self.ev(e.of)}"] + inner))
            maybes += inner_maybes
        return atoms, maybes

    def stmt_part(self, card, sid: str, facts: set, nested: bool = False):
        pg = card.pattern
        s = pg.stmts[sid]
        v = self.sv(sid)
        atoms = [f"stmt {v}", f"pred {v} {q(s.pred)}",
                 f"polarity {v} {'neg' if s.mods.get('polarity') == 'neg' else 'pos'}",
                 f"modal {v} {q(s.mods.get('modality') or 'none')}"]
        if sid in facts and not nested:                     # held by another: matched through it
            atoms.append(f"asserted {v}")
        for k in KEYS:
            if s.mods.get(k):
                atoms.append(f"keyval {v} {k} {q(s.mods[k])}")
        maybes = []
        for role in ("subj", "obj", "content", "to", "with", "place", "about"):
            t = s.args.get(role)
            if t is None:
                continue
            if t in pg.stmts:                               # what it holds must be that statement
                inner_s = pg.stmts[t]
                block = [f"role {v} {role} {self.sv(t)}", f"pred {self.sv(t)} {q(inner_s.pred)}",
                         f"polarity {self.sv(t)} {'neg' if inner_s.mods.get('polarity') == 'neg' else 'pos'}"]
                inner = []
            else:
                checks, inner = self.ent_checks(pg, t)
                block = [f"role {v} {role} {self.ev(t)}"] + checks
            if role == "subj":
                atoms += block
            else:
                maybes.append((ROLE_PENALTY.get(role, DEFAULT_PENALTY), block))
            maybes += inner
        weight = s.salience or 0.1
        lines = [f"  part {weight:g}"] + [f"       {a}" for a in atoms]
        for pen, block in maybes:
            lines.append(f"  maybe {pen:g}")
            lines += [f"       {a}" for a in block]
        return lines

    def pattern(self, card, ids, links: bool):
        pg = card.pattern
        scope = self.eng._closure(pg, ids)
        nested = self.eng._nested(pg, scope)
        facts = self.eng.facts.get(card.id, set())
        top = sorted((s for s in scope if s not in nested), key=lambda s: -(pg.stmts[s].salience or 0.1))
        order, todo = [], list(top)
        while todo:                                         # each statement before what it holds
            sid = todo.pop(0)
            if sid in order:
                continue
            order.append(sid)
            for r in ("content", "about"):
                t = pg.stmts[sid].args.get(r)
                if t in pg.stmts and t in scope:
                    todo.insert(0, t)
        lines = []
        for sid in order:
            lines += self.stmt_part(card, sid, facts, sid in nested)
        if links:
            inside = set(scope)
            for f, rel, to in card.links:
                if f in inside and to in inside:
                    lines += [f"  part {LINK_WEIGHT:g} bound", f"       link {self.sv(f)} {q(rel)} {self.sv(to)}"]
        people = sorted({t for s in scope for t in pg.stmts[s].args.values() if t in VARIABLES})
        checks = [f"differ {self.ev(a)} {self.ev(b)}" for i, a in enumerate(people) for b in people[i + 1:]]
        return lines, checks, people

    def same_stmt(self, card, sid: str) -> list:
        """Atoms that find a statement saying what card statement sid says: people by
        identity, things by kind."""
        pg = card.pattern
        s = pg.stmts[sid]
        v = self.sv(sid)
        atoms = [f"stmt {v}", f"pred {v} {q(s.pred)}",
                 f"polarity {v} {'neg' if s.mods.get('polarity') == 'neg' else 'pos'}",
                 f"modality {v} {q(s.mods.get('modality') or 'none')}"]
        for role, t in s.args.items():
            if t in pg.stmts:
                atoms.append(f"role {v} {role} {self.sv(t)}")
            elif t in VARIABLES:
                atoms.append(f"role {v} {role} {self.ev(t)}")
            else:
                atoms += [f"role {v} {role} {self.ev(t)}", f"head {self.ev(t)} {q(pg.ents[t].head)}"]
        return atoms

    def make_stmt(self, card, sid: str, asserted: bool, out: list, made: set) -> None:
        """make lines for a card statement and what it holds, put into a situation."""
        if sid in made:
            return
        made.add(sid)
        pg = card.pattern
        s = pg.stmts[sid]
        v = self.sv(sid)
        out += [f"stmt {v}", f"pred {v} {q(s.pred)}",
                f"polarity {v} {'neg' if s.mods.get('polarity') == 'neg' else 'pos'}",
                f"modality {v} {q(s.mods.get('modality') or 'none')}"]
        out += [f"smod {v} {k} {q(s.mods.get(k) or 'none')}" for k in KEYS]
        if s.quoted:
            out.append(f"quoted {v}")
        for role, t in s.args.items():
            target = self.sv(t) if t in pg.stmts else self.ev(t)
            out.append(f"role {v} {role} {target}")
            if t in pg.stmts:
                self.make_stmt(card, t, False, out, made)
            else:
                self.make_ent(card, t, out, made)
        out.append(f"lens {v} {q(','.join(s.lens) or '-')}")

    def make_ent(self, card, eid: str, out: list, made: set) -> None:
        key = ("ent", eid)
        if key in made:
            return
        made.add(key)
        e = card.pattern.ents[eid]
        v = self.ev(eid)
        out += [f"ent {v}", f"head {v} {q(e.head)}"]
        out += [f"mod {v} {q(m)}" for m in sorted(e.mods - DISCOURSE_MODS)]
        if e.quant:
            out.append(f"quant {v} {q(e.quant)}")
        if e.of and e.of in card.pattern.ents:
            out.append(f"of {v} {self.ev(e.of)}")
            self.make_ent(card, e.of, out, made)

    def card(self, card) -> list[str]:
        out = [f"# --- {card.id} ({card.kind}, {card.frame})"]
        pg = card.pattern
        facts = self.eng.facts.get(card.id, set())
        for rule in card.rules:
            if rule.type == "recognize":
                parts, checks, people = self.pattern(card, rule.if_, links=True)
                out.append(f"rule recognize:{card.id}#{rule.id} ({rule.strength:g}) min 0.75:")
                if checks:
                    out.append("  if   " + "\n       ".join(checks))
                out += parts
                out.append("  then new ?F")
                out.append("       recog ?F")
                out.append(f"  make frame ?F {q(card.id)}")
                out += [f"       plays ?F {p} {self.ev(p)}" for p in people]
            elif rule.type == "infer":
                parts, checks, people = self.pattern(card, rule.if_, links=False)
                concl = [t for t in rule.then if t in pg.stmts]
                nested = self.eng._nested(pg, concl) - facts
                closure = self.eng._closure(pg, concl)
                need = sorted({t for s in closure for t in pg.stmts[s].args.values()
                               if t in VARIABLES})
                everyone = sorted(set(people) | set(need))
                checks = [f"differ {self.ev(a)} {self.ev(b)}" for i, a in enumerate(everyone) for b in everyone[i + 1:]]
                out.append(f"rule infer:{card.id}#{rule.id} ({rule.strength:g}) min 0.95:")
                out.append("  if   " + "\n       ".join([f"focus {q(card.id)}"] + checks))
                for p in everyone:                          # a recognized frame of this card says who is who
                    out += ["  prefer", f"       frame ?SEED {q(card.id)}", f"       plays ?SEED {p} {self.ev(p)}"]
                out += parts
                if need:
                    out.append("  need " + " ".join(self.ev(p) for p in need))
                for sid in concl:                           # a conclusion already there is not made again
                    if sid not in nested and sid not in rule.if_:
                        out += ["  reuse"] + [f"       {a}" for a in self.same_stmt(card, sid)]
                made: set = set()
                mk: list = []
                for sid in concl:
                    if sid not in nested:
                        self.make_stmt(card, sid, True, mk, made)
                out.append("  new " + " ".join(self.made_vars(made)))
                asserted = [self.sv(s) for s in concl if s not in nested]
                out.append("  then " + "\n       ".join([f"asserted {a}" for a in asserted] +
                                                      [f"source {a} {q(card.id + '#' + rule.id)}" for a in asserted]))
                for f, rel, to in card.links:
                    out.append(f"       link {self.sv(f)} {q(rel)} {self.sv(to)}")
                out.append("  make " + "\n       ".join(mk))
            out.append("")
        # attend: the card comes into focus when enough of what is distinctive in it is there
        feats = sorted(self.eng.feat[card.id].items(), key=lambda kv: -kv[1][0] * self.eng.idf[kv[0]])
        out.append(f"rule attend:{card.id} min {ATTEND:g} gate:")
        for h, (w, _) in feats:
            weight = round(w * self.eng.idf[h], 2)
            if weight <= 0:
                continue
            if h.startswith("concept:") and h[8:] == card.id:
                atom = f"kind ?_ {q(h)}"
            elif h in self.mod_names:
                atom = f"mod ?_ {q(h)}"
            elif h in self.pred_names:
                atom = f"pred ?_ {q(h)}"
            else:
                atom = f"head ?_ {q(h)}"
            out += [f"  part {weight:g}", f"       {atom}"]
        out.append(f"  then focus {q(card.id)}")
        out.append("")
        # expand: the whole card on given participants
        people = sorted(e for e in pg.ents if e in VARIABLES)
        out.append(f"rule expand:{card.id}:")
        out.append(f"  if   expand ?Q {q(card.id)}")
        for p in people:
            out += ["  prefer", f"       binds ?Q {p} {self.ev(p)}"]
        made, mk = set(), []
        for sid in sorted(pg.stmts, key=lambda s: int(s[1:])):
            self.make_stmt(card, sid, sid in facts, mk, made)
        out.append("  new " + " ".join(self.made_vars(made)))
        then = [f"asserted {self.sv(s)}" for s in sorted(facts, key=lambda s: int(s[1:]))]
        then += [f"link {self.sv(f)} {q(rel)} {self.sv(to)}" for f, rel, to in card.links]
        then += [f"expanded ?Q {self.sv(s)}" for s in sorted(pg.stmts, key=lambda s: int(s[1:]))]
        out.append("  then " + "\n       ".join(then))
        out.append("  make " + "\n       ".join(mk))
        out.append("")
        return out

    def static(self) -> list[str]:
        eng = self.eng
        heads = set()
        for card in eng.cards.values():
            heads |= {e.head for e in card.pattern.ents.values()}
            heads.add(f"concept:{card.id}")
        heads |= set(eng.primes.names)
        out = ["# The taxonomy: what each concept is a kind of (the KIND_OF edges, a card's genus)."]
        for child in sorted(eng.parents):
            for parent in sorted(eng.parents[child]):
                out.append(f"fact kind_of {q(child)} {q(parent)}")
        out.append("\n# The card of each concept.")
        out.append("facts concept: " + " | ".join(f"{q('concept:' + c)} {q(c)}" for c in sorted(eng.cards)))
        out.append("\n# Heads of people and of things.")
        person = {h for h in heads if eng.ancestors(h) & PERSONS}
        out.append("facts personhead: " + " | ".join(q(h) for h in sorted(person)))
        out.append("facts thinghead: " + " | ".join(q(h) for h in sorted(heads - person)))
        values = defaultdict(set)
        for card in eng.cards.values():
            for s in card.pattern.stmts.values():
                for k in KEYS:
                    if s.mods.get(k):
                        values[k].add(s.mods[k])
        out.append("\n# The values a card can ask of a statement's time, degree, duration, place.")
        for k in KEYS:
            out.append("facts modvalue: " +" | ".join(f"{k} {q(v)}" for v in sorted(values[k])))
        return out


def compile_cards(path: Path = CARDS_KG) -> None:
    eng = Engine()
    c = Compiler(eng)
    lines = ["# Generated by graph/nsm_kg.py compile from out/graph (the LLM's conversion of the cards).",
             "# Do not edit: change the cards or the compiler, and compile again.", ""]
    lines += c.static()
    lines.append("")
    for cid in sorted(eng.cards):
        lines += c.card(eng.cards[cid])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rules = sum(1 for l in lines if l.startswith("rule "))
    print(f"wrote {path.relative_to(HERE.parent)}: {len(eng.cards)} cards, {rules} rules, {len(lines)} lines")


# --- situations to facts and back ---------------------------------------------------------

def situation_text(g: Graphlet) -> str:
    """The .kg facts of a parsed situation."""
    out = []
    for e in g.ents.values():
        out += [f"fact ent {e.id}", f"fact head {e.id} {q(e.head)}"]
        out += [f"fact mod {e.id} {q(m)}" for m in sorted(e.mods)]
        if e.quant:
            out.append(f"fact quant {e.id} {q(e.quant)}")
        if e.of:
            out.append(f"fact of {e.id} {e.of}")
        if e.name:
            out.append(f"fact name {e.id} {q(e.name)}")
        out += [f"fact is {e.id} {q('concept:' + t)}" for t in sorted(e.types)]
    for s in g.stmts.values():
        out += [f"fact stmt {s.id}", f"fact pred {s.id} {q(s.pred)}",
                f"fact polarity {s.id} {'neg' if s.mods.get('polarity') == 'neg' else 'pos'}",
                f"fact modality {s.id} {q(s.mods.get('modality') or 'none')}"]
        out += [f"fact smod {s.id} {k} {q(s.mods.get(k) or 'none')}" for k in KEYS]
        out += [f"fact role {s.id} {r} {t}" for r, t in s.args.items()]
        if s.quoted:
            out.append(f"fact quoted {s.id}")
        if s.asserted:
            out.append(f"fact asserted {s.id} @{s.conf:g}")
    for a, rel, b in g.links:
        out.append(f"fact link {a} {q(rel)} {b}")
    return "\n".join(out) + "\n"


def to_graphlet(store: Store, ctx: str = WORLD) -> Graphlet:
    """The situation as the store holds it in a context, for rendering."""
    g = Graphlet()
    one = lambda pred, x: [a[1] for a, _ in store.query(pred, x, None, ctx=ctx)]  # noqa: E731
    for (e,), _ in store.query("ent", None, ctx=ctx):
        head = (one("head", e) or ["SOMETHING"])[0]
        g.ents[e] = Ent(e, head, frozenset(one("mod", e)), (one("quant", e) or [None])[0],
                        (one("of", e) or [None])[0], None, (one("name", e) or [None])[0])
        g.ents[e].types = {t[8:] for t in one("is", e)}
    for (s,), _ in store.query("stmt", None, ctx=ctx):
        args = {r: t for (_, r, t), _ in store.query("role", s, None, None, ctx=ctx)}
        mods = {}
        if one("polarity", s) == ["neg"]:
            mods["polarity"] = "neg"
        m = one("modality", s)
        if m and m[0] != "none":
            mods["modality"] = m[0]
        for (_, k, v), _ in store.query("smod", s, None, None, ctx=ctx):
            if v != "none":
                mods[k] = v
        conf = store.weight("asserted", (ctx, s))
        src = one("source", s)
        lens = one("lens", s)
        g.stmts[s] = Stmt(s, (one("pred", s) or ["?"])[0], args, mods, conf=round(conf or 1.0, 3),
                          lens=tuple(lens[0].split(",")) if lens and lens[0] != "-" else (),
                          quoted=store.has("quoted", (ctx, s)),
                          source=f"rule:{src[0]}" if src else "given", asserted=conf > 0)
    for (a, rel, b), _ in store.query("link", None, None, None, ctx=ctx):
        if a in g.stmts and b in g.stmts:
            g.links.add((a, rel, b))
    return g


def recognized(store: Store, ctx: str = WORLD) -> list:
    """[(score, card, {var: entity})], the best frame of each card, best first."""
    best = {}
    for (f,), w in store.query("recog", None, ctx=ctx):
        card = store.query("frame", f, None, ctx=ctx)[0][0][1]
        plays = {v: x for (_, v, x), _ in store.query("plays", f, None, None, ctx=ctx)}
        if card not in best or w > best[card][0]:
            best[card] = (round(w, 3), card, plays)
    return sorted(best.values(), key=lambda x: (-x[0], -len(x[2]), x[1]))


def inferred(store: Store, given: set, ctx: str = WORLD) -> list:
    """Statement ids the rules asserted, in the order they were made."""
    ids = [s for (s, _), _ in store.query("source", None, None, ctx=ctx) if s not in given]
    return sorted(set(ids), key=lambda s: int(s[1:]) if s[1:].isdigit() else 0)


class NSM:
    """The kernel with the NSM knowledge, and situations in the scenario format."""

    def __init__(self, kg: KG | None = None, eng: Engine | None = None):
        self.eng = eng or Engine()             # only for prime names and rendering
        self.kg = kg or KG(load())

    def situation(self, text: str) -> tuple[Store, Graphlet]:
        g = parse_situation(text, self.eng.primes)
        return self.kg.session(situation_text(g)), g

    def suppose(self, store: Store, name: str, text: str, parent: str = WORLD) -> Store:
        g = parse_situation(text, self.eng.primes)
        return self.kg.suppose(store, name, situation_text(g), parent)

    # --- a card on its own: what test_nsm_kg.py checks, and the explorer shows ---------

    NAMES = {"R": "Rita", "X": "Xena", "Y": "Yuri", "Z": "Zack"}

    def recognizers(self) -> dict:
        """card -> its recognize rules in cards.kg."""
        if not hasattr(self, "_recognizers"):
            out: dict = {}
            for r in self.kg.kb.rules:
                if r.name.startswith("recognize:"):
                    out.setdefault(r.name.split(":")[1].split("#")[0], []).append(r)
            self._recognizers = out
        return self._recognizers

    def people(self, card) -> tuple[Graphlet, dict]:
        """A situation of the card's people only, named (X is Xena), and {variable: entity}."""
        g, bind = Graphlet(), {}
        for var in sorted(VARIABLES):
            e = card.pattern.ents.get(var)
            if e and var != "R" and e.head in ("SOMEONE", "PEOPLE", "I", "YOU"):
                g.ents[var.lower()] = Ent(var.lower(), e.head, e.mods, e.quant, name=self.NAMES[var])
                bind[var] = var.lower()
        return g, bind

    def score(self, store: Store, cid: str, floor: float = 0.0) -> float:
        """One card's best recognition score, without the threshold of its rule."""
        best = 0.0
        for r in self.recognizers().get(cid, ()):
            if self.kg._possible(store, r, WORLD) > max(best, floor):
                best = max(best, self.kg.best_match(store, r, {CTX: WORLD})[0])
        return best

    def scores(self, store: Store, floor: float = 0.0) -> dict:
        """Every card's best recognition score, without the threshold of its rule."""
        return {cid: self.score(store, cid, floor) for cid in self.recognizers()}

    def self_recognition(self, cid: str) -> tuple[float, int, list]:
        """The card put on named people by its expand rule (data), then recognized:
        (its own score, its rank, [(card, score)] of the cards that score higher)."""
        card = self.eng.cards[cid]
        g, bind = self.people(card)
        text = situation_text(g) + f"fact expand q {cid}\n" + "".join(f"fact binds q {v} {e}\n" for v, e in bind.items())
        store = self.kg.session(text)
        own = self.score(store, cid)
        better = sorted(((c, s) for c, s in self.scores(store, floor=own).items() if s > own + 1e-9),
                        key=lambda x: -x[1])
        return own, len(better) + 1, better

    def report(self, store: Store, given: set, ctx: str = WORLD) -> dict:
        g = to_graphlet(store, ctx)
        new = inferred(store, given, ctx)
        return {"recognized": recognized(store, ctx), "inferred": new, "graph": g,
                "texts": [render(g, s) for s in new]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("compile")
    r = sub.add_parser("run")
    r.add_argument("file")
    r.add_argument("--suppose", action="append", default=[], help="a line of situation text, true only in a supposition")
    r.add_argument("--why", action="store_true")
    args = ap.parse_args()
    if args.cmd == "compile":
        compile_cards()
        return
    t0 = time.perf_counter()
    nsm = NSM()
    t1 = time.perf_counter()
    text = Path(args.file).read_text(encoding="utf-8")
    store, g = nsm.situation(text)
    t2 = time.perf_counter()
    worlds = [(WORLD, store)]
    if args.suppose:
        nsm.suppose(store, "supposed", text + "\n" + "\n".join(args.suppose))
        worlds.append(("supposed", store))
    for ctx, st in worlds:
        rep = nsm.report(st, set(g.stmts), ctx)
        print(f"== {ctx}" + (": " + "; ".join(args.suppose) if ctx != WORLD else ""))
        print("recognized:")
        for score, card, b in rep["recognized"][:8]:
            who = ", ".join(f"{k}={rep['graph'].ents[v].name or v}" for k, v in sorted(b.items()) if v in rep["graph"].ents)
            print(f"  {score:.2f} {card}  ({who})")
        print("inferred:")
        for s in rep["inferred"]:
            print("  " + explain_stmt(rep["graph"], s))
        if args.why:
            for s in rep["inferred"][:3]:
                for line in explain(st, [("asserted", (ctx, s))], limit=8):
                    print("     ", line)
    print(f"\nload {1000 * (t1 - t0):.0f} ms, think {1000 * (t2 - t1):.0f} ms")


if __name__ == "__main__":
    main()
