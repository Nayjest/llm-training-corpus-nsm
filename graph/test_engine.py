"""Tests of the reasoning engine on the merged graph (run graph/build.py merge first).

    python -m unittest graph.test_engine -v
    python graph/test_engine.py --report      # per-card self-recognition and rule results
"""

from __future__ import annotations

import statistics
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import GRAPH, VARIABLES, Engine, Ent, Graphlet, parse, render  # noqa: E402

SCENARIOS = Path(__file__).resolve().parent / "scenarios"
NAMES = {"R": "Rita", "X": "Xena", "Y": "Yuri", "Z": "Zack"}

if not (GRAPH / "nodes.jsonl").exists():
    raise unittest.SkipTest("no merged graph: run graph/build.py merge")

ENGINE = Engine()


def people(card) -> dict:
    """Named people for the card's person variables."""
    g, bind = Graphlet(), {}
    for var in sorted(VARIABLES):
        e = card.pattern.ents.get(var)
        if e and var != "R" and e.head in ("SOMEONE", "PEOPLE", "I", "YOU"):
            g.ents[var.lower()] = Ent(var.lower(), e.head, e.mods, e.quant, name=NAMES[var])
            bind[var] = var.lower()
    return g, bind


def self_recognition(cid: str):
    """Expand a card on named people, recognize: (own score, own rank, best other)."""
    card = ENGINE.cards[cid]
    g, bind = people(card)
    ENGINE.expand(g, cid, bind)
    for e in g.ents.values():
        e.types.discard(cid)
    found = ENGINE.recognize(g, threshold=0.0, top=len(ENGINE.cards))
    scores = {c: s for s, c, _ in found}
    own = scores.get(cid, 0.0)
    order = [c for _, c, _ in found]
    better = order[:order.index(cid)] if cid in order else order
    ties = [c for c, s in scores.items() if c != cid and abs(s - own) < 1e-9]
    return own, len(better) + 1, ties


def rule_check(cid: str, rule) -> bool:
    """Only the rule's premises in a situation: does inference derive its conclusion?"""
    card = ENGINE.cards[cid]
    g, bind = people(card)
    made: list = []
    b = dict(bind)
    for pid in rule.if_:
        ENGINE.instantiate(card, pid, b, g, 1.0, "test", (), made)
    made = ENGINE.infer(g, candidates=[cid], invent_people=True)
    if any(g.stmts[s].source == f"rule:{cid}#{rule.id}" for s in made):
        return True
    # put the conclusion in a copy: if every statement of it is already there, it was derived
    probe = Graphlet(dict(g.ents), dict(g.stmts))
    new: list = []
    b = {k: v for k, v in b.items() if k in VARIABLES or k in rule.if_ or k in card.pattern.ents}
    for pid in rule.then:
        ENGINE.instantiate(card, pid, dict(b), probe, 1.0, "probe", (), new)
    return not new


class SelfRecognition(unittest.TestCase):
    def test_every_card_recognizes_itself(self):
        cards = [c for c, card in ENGINE.cards.items() if any(r.type == "recognize" for r in card.rules)]
        misses = []
        for cid in cards:
            own, rank, _ = self_recognition(cid)
            if own < 0.95 or rank > 1:
                misses.append((cid, round(own, 2), rank))
        rate = 1 - len(misses) / len(cards)
        print(f"\n  self-recognition: {len(cards) - len(misses)}/{len(cards)} cards top-1 with score >= 0.95"
              + (f"; misses: {misses[:15]}" if misses else ""))
        self.assertGreaterEqual(rate, 0.95)

    def test_partial_situation_scores_lower(self):
        """Dropping the most salient statement lowers the score but keeps the card in the list."""
        checked = lower = 0
        for cid, card in list(ENGINE.cards.items())[:80]:
            rule = next((r for r in card.rules if r.type == "recognize"), None)
            if not rule or len(rule.if_) < 3:
                continue
            g, bind = people(card)
            ENGINE.expand(g, cid, bind)
            full = dict((c, s) for s, c, _ in ENGINE.recognize(g, threshold=0.0, top=999))[cid]
            top = max(rule.if_, key=lambda s: card.pattern.stmts[s].salience)
            g2, bind2 = people(card)
            b = dict(bind2)
            made: list = []
            for pid in rule.if_:
                if pid != top:
                    ENGINE.instantiate(card, pid, b, g2, 1.0, "test", (), made)
            if top in b:            # a quoted copy of it came back with another statement
                continue
            part = dict((c, s) for s, c, _ in ENGINE.recognize(g2, threshold=0.0, top=999)).get(cid, 0)
            self.assertLessEqual(part, full, cid)
            self.assertGreater(part, 0.2, cid)
            lower += part < full    # equal when the dropped statement was one branch of an OR
            checked += 1
        self.assertGreater(checked, 10)
        self.assertGreaterEqual(lower / checked, 0.8)


class Rules(unittest.TestCase):
    def test_every_infer_rule_fires_on_its_premises(self):
        rules = [(c, r) for c, card in ENGINE.cards.items() for r in card.rules if r.type == "infer"]
        fails = [(c, r.id) for c, r in rules if not rule_check(c, r)]
        print(f"\n  infer rules: {len(rules) - len(fails)}/{len(rules)} derive their conclusion from their premises"
              + (f"; fails: {fails[:15]}" if fails else ""))
        self.assertGreaterEqual(1 - len(fails) / len(rules), 0.95)

    def test_no_invented_people_by_default(self):
        g = parse(SCENARIOS.joinpath("apology.txt").read_text(), ENGINE.primes)
        ENGINE.infer(g)
        people = [e for e in g.ents.values() if e.head == "SOMEONE" and not e.name]
        self.assertEqual(people, [])


class Scenarios(unittest.TestCase):
    def run_file(self, name, **kw):
        g = parse(SCENARIOS.joinpath(name).read_text(), ENGINE.primes)
        return g, ENGINE.think(g, **kw)

    def need(self, *cards):
        missing = [c for c in cards if c not in ENGINE.cards]
        if missing:
            self.skipTest(f"cards not converted yet: {missing}")

    def texts(self, g, ids):
        return [render(g, s) for s in ids]

    def test_apology(self):
        self.need("apologize")
        g, r = self.run_file("apology.txt")
        self.assertEqual(r["recognized"][0][1], "apologize")
        self.assertEqual(r["recognized"][0][2], {"X": "mary", "Y": "john"})

    def test_blame_infers_bad_thoughts_about_tom(self):
        self.need("blame")
        g, r = self.run_file("blame.txt")
        self.assertIn("blame", [c for _, c, _ in r["recognized"]])
        self.assertTrue(any(t.startswith("Anna thinks something bad") and t.endswith("about Tom")
                            for t in self.texts(g, r["inferred"])), self.texts(g, r["inferred"]))

    def test_insult_is_anger(self):
        self.need("angry")
        g, r = self.run_file("insult.txt")
        found = {c: (s, b) for s, c, b in r["recognized"]}
        self.assertIn("angry", found)
        self.assertEqual(found["angry"][1].get("Y"), "john")
        texts = self.texts(g, r["inferred"])
        self.assertTrue(any(t.startswith("John feels something bad") for t in texts), texts)
        self.assertTrue(any(t.startswith("John wants this") for t in texts), texts)

    def test_lie(self):
        self.need("lie")
        g, r = self.run_file("lie.txt")
        self.assertEqual(r["recognized"][0][1], "lie")
        self.assertEqual(r["recognized"][0][2], {"X": "tom", "Y": "anna"})

    def test_broken_promise_uses_recognized_participants(self):
        """«Y can feel bad» needs Y, which only recognition of «promise» binds."""
        self.need("promise")
        g, r = self.run_file("broken_promise.txt")
        self.assertIn("promise", [c for _, c, _ in r["recognized"]])
        texts = self.texts(g, r["inferred"])
        self.assertTrue(any(t.startswith("Anna can feel something bad") for t in texts), texts)

    def test_rounds_do_not_repeat_rules(self):
        g, r = self.run_file("broken_promise.txt")
        texts = [t.split(" [")[0] + t.split("]", 1)[-1] for t in self.texts(g, r["inferred"])]
        self.assertEqual(len(texts), len(set(texts)), texts)

    def test_lens_filters_and_reranks(self):
        g = parse(SCENARIOS.joinpath("apology.txt").read_text(), ENGINE.primes)
        plain = [c for _, c in ENGINE.spread(g, top=15)]
        motive = [c for _, c in ENGINE.spread(g, lens="motive", top=15)]
        self.assertNotEqual(plain, motive)
        for cid in motive[:5]:
            self.assertTrue(any("motive" in s.lens for s in ENGINE.cards[cid].pattern.stmts.values()), cid)

    def test_expand_angry(self):
        self.need("angry")
        g = Graphlet()
        g.ents["john"] = Ent("john", "SOMEONE", name="John")
        g.ents["mary"] = Ent("mary", "SOMEONE", name="Mary")
        made = ENGINE.expand(g, "angry", {"Y": "john", "X": "mary"})
        texts = self.texts(g, made)
        self.assertTrue(any(t.startswith("Mary did something bad") and "to John" in t for t in texts), texts)


class Controls(unittest.TestCase):
    """Pairs of situations that differ in one fact: the concept holds in one only."""
    PAIRS = [  # (file, card, binding) recognized / file where the card must not be recognized
        ("1a_gift.txt", "thank", {"X": "mary", "Y": "john"}, "1b_gift_bad.txt"),
        ("3a_lie.txt", "lie", {"X": "tom", "Y": "anna"}, "3b_truth.txt"),
        ("4a_day_after.txt", "tomorrow", {"R": "d"}, None),
        ("4b_day_before.txt", "yesterday", {"R": "d"}, None),
        ("6a_umbrella.txt", "steal", {"X": "john", "Y": "jessica"}, "6b_umbrella_his.txt"),
        ("5_who_is_she.txt", "mother", {"R": "olena", "X": "ivan"}, None),
        ("2_insult_swapped.txt", "angry", {"X": "john", "Y": "mary"}, None),
        ("7_order.txt", "obey", {"X": "mila", "Y": "yuri"}, None),
    ]

    def think(self, name):
        g = parse(SCENARIOS.joinpath("demo", name).read_text(), ENGINE.primes)
        return ENGINE.think(g)["recognized"]

    def test_pairs(self):
        for yes, card, bind, no in self.PAIRS:
            with self.subTest(yes):
                found = self.think(yes)
                self.assertEqual(found[0][1], card, found)
                self.assertEqual(found[0][2], bind, found)
            if no:
                with self.subTest(no):
                    self.assertNotIn(card, [c for _, c, _ in self.think(no)])


class Speed(unittest.TestCase):
    def test_think_is_fast(self):
        times = []
        for path in sorted(SCENARIOS.glob("*.txt")):
            for _ in range(3):
                g = parse(path.read_text(), ENGINE.primes)
                t0 = time.perf_counter()
                ENGINE.think(g)
                times.append((time.perf_counter() - t0) * 1000)
        median = statistics.median(times)
        print(f"\n  think(): median {median:.1f} ms over {len(times)} runs, {len(ENGINE.cards)} cards")
        self.assertLess(median, 200)


def report() -> None:
    rows = []
    for cid, card in sorted(ENGINE.cards.items()):
        if any(r.type == "recognize" for r in card.rules):
            own, rank, ties = self_recognition(cid)
            rows.append((cid, own, rank, ties))
    ok = sum(1 for _, own, rank, _ in rows if own >= 0.95 and rank == 1)
    print(f"self-recognition: {ok}/{len(rows)}")
    for cid, own, rank, ties in rows:
        if own < 0.95 or rank > 1 or ties:
            print(f"  {cid:16} score {own:.2f} rank {rank}" + (f"  ties: {', '.join(ties[:6])}" if ties else ""))
    rules = [(c, r) for c, card in ENGINE.cards.items() for r in card.rules if r.type == "infer"]
    fails = [(c, r.id) for c, r in rules if not rule_check(c, r)]
    print(f"infer rules: {len(rules) - len(fails)}/{len(rules)}; fails: {fails}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        unittest.main()
