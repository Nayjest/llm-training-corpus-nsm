"""The NSM card reasoning, run by the kg.py kernel from knowledge/cards.kg (data only).

The same checks as test_engine.py, which tests the older engine.py: there the
matching, attention and inference were Python; here they are soft rules.

    python graph/test_nsm_kg.py
"""

from __future__ import annotations

import statistics
import time
import unittest
from pathlib import Path

from engine import VARIABLES, Ent, Graphlet
from kg import CTX, WORLD
from nsm_kg import NSM, recognized, situation_text

HERE = Path(__file__).resolve().parent
SCENARIOS = HERE / "scenarios"
NAMES = {"R": "Rita", "X": "Xena", "Y": "Yuri", "Z": "Zack"}

NSMKG = NSM()
KG, ENG = NSMKG.kg, NSMKG.eng
RECOGNIZE: dict = {}
for _r in KG.kb.rules:
    if _r.name.startswith("recognize:"):
        RECOGNIZE.setdefault(_r.name.split(":")[1].split("#")[0], []).append(_r)


def people(card) -> tuple[Graphlet, dict]:
    g, bind = Graphlet(), {}
    for var in sorted(VARIABLES):
        e = card.pattern.ents.get(var)
        if e and var != "R" and e.head in ("SOMEONE", "PEOPLE", "I", "YOU"):
            g.ents[var.lower()] = Ent(var.lower(), e.head, e.mods, e.quant, name=NAMES[var])
            bind[var] = var.lower()
    return g, bind


def scores(store, floor: float = 0.0) -> dict:
    """Every card's best recognition score, without the 0.75 threshold."""
    out = {}
    for cid, rules in RECOGNIZE.items():
        best = 0.0
        for r in rules:
            if KG._possible(store, r, WORLD) > max(best, floor):
                best = max(best, KG.best_match(store, r, {CTX: WORLD})[0])
        out[cid] = best
    return out


def self_recognition(cid: str):
    """The card put on named people by its expand rule (data), then every card's score."""
    card = ENG.cards[cid]
    g, bind = people(card)
    text = situation_text(g) + f"fact expand q {cid}\n" + "".join(f"fact binds q {v} {e}\n" for v, e in bind.items())
    store = KG.session(text)
    own = scores(store)[cid]
    better = [c for c, s in scores(store, floor=own).items() if s > own + 1e-9]
    return own, len(better) + 1


def premises(card, ids) -> tuple[Graphlet, dict]:
    """A situation holding only the given statements of a card (engine.py builds it: a fixture)."""
    g, bind = people(card)
    b, made = dict(bind), []
    for pid in ids:
        ENG.instantiate(card, pid, b, g, 1.0, "test", (), made)
    return g, bind


class SelfRecognition(unittest.TestCase):
    def test_every_card_recognizes_itself(self):
        misses = []
        for cid in RECOGNIZE:
            own, rank = self_recognition(cid)
            if own < 0.95 or rank > 1:
                misses.append((cid, round(own, 2), rank))
        rate = 1 - len(misses) / len(RECOGNIZE)
        print(f"\n  self-recognition: {len(RECOGNIZE) - len(misses)}/{len(RECOGNIZE)} top-1 with score >= 0.95"
              + (f"; misses: {misses[:15]}" if misses else ""))
        self.assertGreaterEqual(rate, 0.95)

    def test_partial_situation_scores_lower(self):
        checked = lower = 0
        for cid, card in list(ENG.cards.items())[:80]:
            rule = next((r for r in card.rules if r.type == "recognize"), None)
            if not rule or len(rule.if_) < 3:
                continue
            full = scores(KG.session(situation_text(premises(card, rule.if_)[0])))[cid]
            top = max(rule.if_, key=lambda s: card.pattern.stmts[s].salience)
            part = scores(KG.session(situation_text(premises(card, [s for s in rule.if_ if s != top])[0])))[cid]
            self.assertLessEqual(part, full + 1e-9, cid)
            self.assertGreater(part, 0.2, cid)
            lower += part < full - 1e-9
            checked += 1
        self.assertGreater(checked, 10)
        self.assertGreaterEqual(lower / checked, 0.8)


class Rules(unittest.TestCase):
    def test_every_infer_rule_fires_on_its_premises(self):
        rules = [(c, r) for c, card in ENG.cards.items() for r in card.rules if r.type == "infer"]
        fails = []
        for cid, rule in rules:
            card = ENG.cards[cid]
            g, bind = premises(card, rule.if_)
            if "R" in card.pattern.ents and "R" not in bind:    # the frame knows its R, as recognition would
                g.ents["r"] = Ent("r", card.pattern.ents["R"].head)
                bind["R"] = "r"
            text = situation_text(g) + f"fact focus {cid}\nfact frame seed {cid}\n" + \
                "".join(f"fact plays seed {v} {e}\n" for v, e in bind.items())
            store = KG.session(text)
            if not store.query("source", None, f"{cid}#{rule.id}"):
                fails.append((cid, rule.id))
        print(f"\n  infer rules: {len(rules) - len(fails)}/{len(rules)} derive their conclusion from their premises"
              + (f"; fails: {fails[:15]}" if fails else ""))
        self.assertGreaterEqual(1 - len(fails) / len(rules), 0.95)

    def test_no_invented_people(self):
        store, g = NSMKG.situation(SCENARIOS.joinpath("apology.txt").read_text())
        made = [e for (e,), _ in store.query("ent", None) if e not in g.ents]
        persons = [e for e in made if store.query("head", e, "SOMEONE")]
        self.assertEqual(persons, [])


class Scenarios(unittest.TestCase):
    def run_file(self, name):
        store, g = NSMKG.situation(SCENARIOS.joinpath(name).read_text())
        return NSMKG.report(store, set(g.stmts))

    def test_apology(self):
        r = self.run_file("apology.txt")
        self.assertEqual(r["recognized"][0][1], "apologize")
        self.assertEqual(r["recognized"][0][2], {"X": "mary", "Y": "john"})

    def test_blame_infers_bad_thoughts_about_tom(self):
        r = self.run_file("blame.txt")
        self.assertIn("blame", [c for _, c, _ in r["recognized"]])
        self.assertTrue(any(t.startswith("Anna thinks something bad") and t.endswith("about Tom")
                            for t in r["texts"]), r["texts"])

    def test_insult_is_anger(self):
        r = self.run_file("insult.txt")
        found = {c: b for _, c, b in r["recognized"]}
        self.assertEqual(found["angry"].get("Y"), "john")
        self.assertTrue(any(t.startswith("John feels something bad") for t in r["texts"]), r["texts"])
        self.assertTrue(any(t.startswith("John wants this") for t in r["texts"]), r["texts"])

    def test_lie(self):
        r = self.run_file("lie.txt")
        self.assertEqual(r["recognized"][0][1:], ("lie", {"X": "tom", "Y": "anna"}))

    def test_broken_promise_uses_recognized_participants(self):
        r = self.run_file("broken_promise.txt")
        self.assertIn("promise", [c for _, c, _ in r["recognized"]])
        self.assertTrue(any(t.startswith("Anna can feel something bad") for t in r["texts"]), r["texts"])

    def test_conclusions_not_repeated(self):
        for name in ("broken_promise.txt", "insult.txt", "apology.txt"):
            texts = [t.split(" [")[0] + t.split("]", 1)[-1] for t in self.run_file(name)["texts"]]
            self.assertEqual(len(texts), len(set(texts)), texts)

    def test_expand_angry(self):
        store = KG.session("fact ent john\nfact head john SOMEONE\nfact name john John\n"
                           "fact ent mary\nfact head mary SOMEONE\nfact name mary Mary\n"
                           "fact expand q angry\nfact binds q Y john\nfact binds q X mary\n")
        from engine import render
        from nsm_kg import to_graphlet
        g = to_graphlet(store)
        texts = [render(g, s) for (_, s), _ in store.query("expanded", "q", None)]
        self.assertTrue(any(t.startswith("Mary did something bad") and "to John" in t for t in texts), texts)


class Controls(unittest.TestCase):
    """Pairs of situations that differ in one fact: the concept holds in one only."""
    PAIRS = [
        ("1a_gift.txt", "thank", {"X": "mary", "Y": "john"}, "1b_gift_bad.txt"),
        ("3a_lie.txt", "lie", {"X": "tom", "Y": "anna"}, "3b_truth.txt"),
        ("4a_day_after.txt", "tomorrow", {"R": "d"}, None),
        ("4b_day_before.txt", "yesterday", {"R": "d"}, None),
        ("6a_umbrella.txt", "steal", {"X": "john", "Y": "jessica"}, "6b_umbrella_his.txt"),
        ("5_who_is_she.txt", "mother", {"R": "olena", "X": "ivan"}, None),
        ("2_insult_swapped.txt", "angry", {"X": "john", "Y": "mary"}, None),
        ("7_order.txt", "obey", {"X": "mila", "Y": "yuri"}, None),
    ]

    def found(self, name):
        store, _ = NSMKG.situation(SCENARIOS.joinpath("demo", name).read_text())
        return recognized(store)

    def test_pairs(self):
        for yes, card, bind, no in self.PAIRS:
            with self.subTest(yes):
                found = self.found(yes)
                self.assertEqual(found[0][1:], (card, bind), found)
            if no:
                with self.subTest(no):
                    self.assertNotIn(card, [c for _, c, _ in self.found(no)])


class Suppositions(unittest.TestCase):
    """Contexts: what would follow if something were so, without making it so."""

    def test_what_he_knows_decides(self):
        base = SCENARIOS.joinpath("demo", "8_told.txt").read_text()
        store, _ = NSMKG.situation(base)
        NSMKG.suppose(store, "knows_false", base + "s2: KNOW subj=tom content=s3\ns3: TRUE subj=story not embedded\n")
        NSMKG.suppose(store, "knows_true", base + "s2: KNOW subj=tom content=s3\ns3: TRUE subj=story embedded\n")
        cards = {ctx: [c for _, c, _ in recognized(store, ctx)] for ctx in (WORLD, "knows_false", "knows_true")}
        self.assertNotIn("lie", cards[WORLD])
        self.assertIn("lie", cards["knows_false"])
        self.assertNotIn("lie", cards["knows_true"])

    def test_inference_runs_inside_the_supposition(self):
        base = "mary = SOMEONE name=Mary\njohn = SOMEONE name=John\ninsult = SOMETHING BAD\n"
        store, _ = NSMKG.situation(base)
        NSMKG.suppose(store, "insulted", base + SCENARIOS.joinpath("insult.txt").read_text())
        inside = NSMKG.report(store, set(), "insulted")["texts"]
        outside = NSMKG.report(store, set(), WORLD)["texts"]
        self.assertTrue(any(t.startswith("John feels something bad") for t in inside), inside)
        self.assertEqual(outside, [])


class Speed(unittest.TestCase):
    def test_think_is_fast_enough(self):
        times = []
        for path in sorted(SCENARIOS.glob("*.txt")):
            for _ in range(2):
                t0 = time.perf_counter()
                NSMKG.situation(path.read_text())
                times.append((time.perf_counter() - t0) * 1000)
        median = statistics.median(times)
        print(f"\n  situation: median {median:.0f} ms over {len(times)} runs")
        self.assertLess(median, 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
