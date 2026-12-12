"""Tests for meaning.py: free questions read into a meaning graph, answered by the kernel.

    python graph/test_meaning.py

The readings come from meaning_cache.json, so these tests need no network and no LLM.
With NSM_MEANING_LIVE=1 and the LLM set up in the .env file at the root of the
repository (see MEANING.md), one more test sends a question to the LLM.
"""

import copy
import os
import tempfile
import unittest
from pathlib import Path

from kg import KG
from meaning import CACHE, ENV_FILE, Reader, first_json, load_cache, show, system_prompt, validate

BASE = KG()
READER = Reader(BASE, offline=True)


def arith(pred, roles, x, y):
    return {"kind": "question",
            "entities": [{"id": "a", "head": "SOMETHING", "is": "number", "value": x},
                         {"id": "b", "head": "SOMETHING", "is": "number", "value": y},
                         {"id": "r", "head": "SOMETHING", "is": "number"}],
            "statements": [{"id": "s1", "pred": pred, "roles": {roles[0]: "a", roles[1]: "b", "result": "r"}}],
            "asked": "r"}


ADD = arith("add", ("obj", "to"), "306", "289")
SALLY_ANNE = "Sally and Anne are in the room. The ball is in the basket. Sally goes out. Anne moves the ball to the box."


class Cache(unittest.TestCase):
    def test_every_reading_in_the_cache_is_valid(self):
        """A reading kept as good is valid; one kept as refused (with its errors) is still refused."""
        for q, entry in load_cache().items():
            with self.subTest(q=q):
                if entry.get("errors"):
                    self.assertTrue(entry["meaning"] is None or validate(entry["meaning"], READER.vocab))
                else:
                    self.assertEqual(validate(entry["meaning"], READER.vocab), [])

    def test_a_refused_reading_is_kept_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cache.json"
            bad = arith("add", ("obj", "to"), "2", "2")
            bad["statements"][0]["pred"] = "sum"
            path.write_text(__import__("json").dumps({"2 + 2": {"source": "test", "meaning": bad, "errors": ["x"]},
                                                      "3 + 3": {"source": "test", "meaning": None, "errors": ["no JSON"]}}))
            reader = Reader(BASE, offline=True, cache=path)
            self.assertIsNone(reader.ask("2 + 2")["answer"])
            self.assertTrue(reader.ask("2 + 2")["errors"])
            self.assertEqual(reader.ask("3 + 3")["errors"], ["no JSON"])

    def test_the_answers(self):
        for q, a in [
            ("One plus one equal", "Two."),
            ("1 + 1 =", "Two."),
            ("What is four hundred and twelve minus three hundred and eighty-nine?", "Twenty-three."),
            ("What is three hundred and six plus two hundred and eighty-nine?", "Five hundred and ninety-five."),
            ("What's 412 take away 389?", "Twenty-three."),
            ("how much is 7 multiplied by 8", "Fifty-six."),
            ("What is half of 96?", "Forty-eight."),
            ("(2 + 3) * 4", "Twenty."),
            ("If I have 3 apples and buy 4 more, how many apples do I have?", "Seven."),
            ("Mary went to the kitchen. Then she went to the garden. Where is Mary?", "Garden."),
            ("John picked up the apple and walked to the office. Where is the apple now?", "Office."),
            ("Tom and Lisa went to the hallway. Then they went back to the bedroom. Where is Lisa?", "Bedroom."),
            ("Марія пішла на кухню. Потім вона взяла яблуко й пішла в сад. Де яблуко?", "Сад."),
            ("Марія пішла на кухню. Де Марія?", "Кухня."),
        ] + [(SALLY_ANNE + " " + q, a) for q, a in [
            ("Where will Sally look for the ball?", "Basket."),
            ("Where does Anne think Sally will look for the ball?", "Basket."),
            ("Where is the ball really?", "Box."),
            ("Where was the ball at the beginning?", "Basket."),
        ]]:
            with self.subTest(q=q):
                self.assertEqual(READER.ask(q)["answer"], a)

    def test_read_but_not_known(self):
        """The LLM reads these; the knowledge has no rules for them, so there is no answer."""
        for q in ["What is four hundred and twelve minus nine hundred and eighty-nine?",   # below zero
                  "List few names", "Count from 1 to 10", "hi there"]:
            with self.subTest(q=q):
                r = READER.ask(q)
                self.assertEqual(r["errors"], [])
                self.assertIsNone(r["answer"])

    def test_offline_never_calls_the_llm(self):
        r = READER.ask("A question nobody has asked yet?")
        self.assertIsNone(r["meaning"])
        self.assertIn("--offline", r["errors"][0])

    def test_no_settings_no_llm(self):
        with tempfile.TemporaryDirectory() as d:
            r = Reader(BASE, cache=Path(d) / "cache.json", env_file=Path(d) / ".env").ask("What is 2 plus 2?")
            self.assertIsNone(r["meaning"])
            self.assertTrue(r["errors"][0].startswith("the LLM gave no reading: "))
            self.assertFalse((Path(d) / "cache.json").exists())                # nothing kept

    def test_a_new_reading_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cache.json"
            path.write_text('{"2 + 2": {"source": "test", "meaning": %s}}' %
                            __import__("json").dumps(arith("add", ("obj", "to"), "2", "2")))
            r = Reader(BASE, offline=True, cache=path).ask("2   +  2")       # spaces do not matter
            self.assertEqual((r["source"], r["answer"]), ("test", "Four."))


class Checking(unittest.TestCase):
    def broken(self, change) -> list:
        m = copy.deepcopy(ADD)
        change(m)
        return validate(m, READER.vocab)

    def test_a_good_reading(self):
        self.assertEqual(validate(ADD, READER.vocab), [])

    def test_only_primes_and_concepts(self):
        self.assertTrue(self.broken(lambda m: m["statements"][0].update(pred="sum")))        # no such concept
        self.assertTrue(self.broken(lambda m: m["statements"][0].update(pred="Do")))         # a prime is upper case
        self.assertTrue(self.broken(lambda m: m["entities"][0].update(head="THING")))
        self.assertTrue(self.broken(lambda m: m["entities"][0].update(**{"is": "integer"})))
        self.assertTrue(self.broken(lambda m: m["entities"][0].update(mods=["HUGE"])))
        self.assertEqual(self.broken(lambda m: m["statements"][0].update(pred="concept:add")), [])

    def test_roles_name_something(self):
        self.assertTrue(self.broken(lambda m: m["statements"][0]["roles"].update(to="z")))
        self.assertTrue(self.broken(lambda m: m["statements"][0]["roles"].update(towards="b")))

    def test_numbers_in_digits(self):
        self.assertTrue(self.broken(lambda m: m["entities"][0].update(value="three")))
        self.assertTrue(self.broken(lambda m: m["entities"][0].update(value="-3")))

    def test_a_question_says_what_it_asks(self):
        self.assertTrue(self.broken(lambda m: m.pop("asked")))
        self.assertEqual(self.broken(lambda m: m.update(asked="s1")), [])     # a yes/no question: is s1 so?
        self.assertTrue(self.broken(lambda m: m.update(asked="s1", kind="request")))   # a request asks for something
        self.assertTrue(self.broken(lambda m: m.update(asked="s9")))          # no such statement
        self.assertTrue(self.broken(lambda m: m["statements"][0]["roles"].pop("result")))   # asked, but in no statement
        self.assertTrue(self.broken(lambda m: m.update(kind="statement")))    # a statement asks nothing
        self.assertTrue(self.broken(lambda m: m.update(kind="maybe")))

    def test_mods_and_links(self):
        self.assertTrue(self.broken(lambda m: m["statements"][0].update(mods={"time": "LATER"})))
        self.assertTrue(self.broken(lambda m: m.update(links=[{"from": "s1", "rel": "SO", "to": "s1"}])))
        self.assertTrue(self.broken(lambda m: m.update(links=[{"from": "s1", "rel": "IF", "to": "s1"}])))
        self.assertTrue(self.broken(lambda m: m.update(links=[{"from": "s1", "rel": "IF", "to": "a"}])))


class Answering(unittest.TestCase):
    def test_the_order_of_a_subtraction(self):
        m = arith("subtract", ("from", "obj"), "412", "389")
        self.assertEqual(READER.answer(m)[0], "Twenty-three.")
        m = arith("subtract", ("from", "obj"), "389", "412")
        self.assertIsNone(READER.answer(m)[0])                                 # below zero: not known

    def test_digits_beyond_the_places(self):
        self.assertIsNone(READER.answer(arith("add", ("obj", "to"), "12345", "1"))[0])
        self.assertEqual(READER.answer(arith("add", ("obj", "to"), "0012", "1"))[0], "Thirteen.")

    def test_the_llm_never_answers(self):
        m = arith("add", ("obj", "to"), "2", "2")
        m["entities"][2]["value"] = "5"                                         # the asked entity, given
        self.assertTrue(validate(m, READER.vocab))
        m = arith("add", ("obj", "to"), "2", "3")                              # (2 + 3) x 4, with 2 + 3 = 6 given
        m["entities"][2].update(value="6")
        m["entities"].append({"id": "c", "head": "SOMETHING", "is": "number", "value": "4"})
        m["entities"].append({"id": "x", "head": "SOMETHING", "is": "number"})
        m["statements"].append({"id": "s2", "pred": "multiply", "roles": {"obj": "r", "by": "c", "result": "x"}})
        m["asked"] = "x"
        self.assertEqual(validate(m, READER.vocab), [])
        self.assertEqual(READER.answer(m)[0], "Twenty.")                       # the kernel's 5, not the given 6

    def test_a_statement_without_a_bridge_gives_nothing(self):
        m = arith("add", ("obj", "to"), "2", "2")
        m["statements"][0]["pred"] = "compare"
        self.assertIsNone(READER.answer(m)[0])

    def test_digits_in_the_templates_too(self):
        self.assertEqual(BASE.ask("What is 1 plus 1?"), "Two.")
        self.assertEqual(BASE.ask("What is 7 times 8?"), "Fifty-six.")

    def test_the_reading_is_shown(self):
        self.assertEqual(show(arith("subtract", ("from", "obj"), "412", "389")),
                         ["s1: [subtract] from 412, obj 389, result ? (number)"])


def story(entities, events, question, first=False):
    """A story reading: people (by name), places and things, events in time order (each
    linked AFTER the one before), and the question's statements, the first linked after
    the last event (or before the first event: a question about the beginning)."""
    ents = [{"id": "p", "head": "WHERE"}]
    for e in entities:
        if e[0].isupper():
            ents.append({"id": e.lower(), "head": "SOMEONE", "name": e})
        elif READER.vocab.concept(e):
            ents.append({"id": e, "head": "SOMETHING", "is": e})
        else:
            ents.append({"id": e, "head": "WHERE", "name": e})
    stmts = [{"id": f"s{i}", "pred": pred, "roles": roles, **({"mods": {"polarity": "neg"}} if neg else {})}
             for i, (pred, roles, neg) in enumerate(((e + (False,))[:3] for e in events), 1)]
    q = [{"id": f"q{i}", "pred": pred, "roles": roles} for i, (pred, roles) in enumerate(question, 1)]
    links = [{"from": f"s{i}", "rel": "AFTER", "to": f"s{i - 1}"} for i in range(2, len(stmts) + 1)]
    links.append({"from": "q1", "rel": "BEFORE", "to": "s1"} if first
                 else {"from": "q1", "rel": "AFTER", "to": f"s{len(stmts)}"})
    return {"kind": "question", "entities": ents, "statements": stmts + q, "links": links, "asked": "p"}


WHERE = lambda x: [("BE (SOMEWHERE)", {"subj": x, "place": "p"})]                     # noqa: E731
LOOK = lambda a, o: [("search", {"subj": a, "obj": o, "place": "p"})]                  # noqa: E731

# Sally and Anne are in the room; the ball is in the basket; Sally goes out; Anne moves
# the ball to the box.
SALLY = (["Sally", "Anne", "room", "ball", "basket", "box"],
         [("BE (SOMEWHERE)", {"subj": "sally", "place": "room"}),
          ("BE (SOMEWHERE)", {"subj": "anne", "place": "room"}),
          ("BE (SOMEWHERE)", {"subj": "ball", "place": "basket"}),
          ("leave", {"subj": "sally", "from": "room"}),
          ("put", {"subj": "anne", "obj": "ball", "to": "box"})])


class Stories(unittest.TestCase):
    """Story readings written by hand, to check the bridges to time.kg and minds.kg."""

    def answer(self, m):
        self.assertEqual(validate(m, READER.vocab), [])
        return READER.answer(m)[0]

    def test_where_someone_went(self):
        m = story(["Mary", "kitchen", "garden"],
                  [("go", {"subj": "mary", "to": "kitchen"}), ("go", {"subj": "mary", "to": "garden"})], WHERE("mary"))
        self.assertEqual(self.answer(m), "Garden.")

    def test_a_thing_goes_with_whoever_has_it(self):
        took = [("take", {"subj": "john", "obj": "apple"}), ("go", {"subj": "john", "to": "office"})]
        m = story(["John", "apple", "office", "hall"], took, WHERE("apple"))
        self.assertEqual(self.answer(m), "Office.")
        dropped = took + [("put", {"subj": "john", "obj": "apple"}), ("go", {"subj": "john", "to": "hall"})]
        self.assertEqual(self.answer(story(["John", "apple", "office", "hall"], dropped, WHERE("apple"))), "Office.")
        given = took + [("give", {"subj": "john", "obj": "apple", "to": "mary"}), ("go", {"subj": "mary", "to": "hall"})]
        self.assertEqual(self.answer(story(["John", "Mary", "apple", "office", "hall"], given, WHERE("apple"))), "Hall.")

    def test_not_there_any_more(self):
        m = story(["Mary", "kitchen"], [("go", {"subj": "mary", "to": "kitchen"}),
                                        ("BE (SOMEWHERE)", {"subj": "mary", "place": "kitchen"}, True)], WHERE("mary"))
        self.assertIsNone(self.answer(m))

    def test_beliefs(self):
        """Sally did not see the ball moved: she thinks it is in the basket, and Anne knows she does."""
        for question, expect in [
            (LOOK("sally", "ball"), "Basket."),
            (LOOK("anne", "ball"), "Box."),
            ([("THINK", {"subj": "sally", "content": "q2"})] + WHERE("ball"), "Basket."),
            ([("THINK", {"subj": "anne", "content": "q2"})] + LOOK("sally", "ball"), "Basket."),
            ([("THINK", {"subj": "anne", "content": "q2"}), ("THINK", {"subj": "sally", "content": "q3"})]
             + [("BE (SOMEWHERE)", {"subj": "ball", "place": "p"})], "Basket."),
            (WHERE("ball"), "Box."),
        ]:
            with self.subTest(question=question):
                self.assertEqual(self.answer(story(*SALLY, question)), expect)

    def test_at_the_beginning(self):
        self.assertEqual(self.answer(story(*SALLY, WHERE("ball"), first=True)), "Basket.")

    def test_a_question_out_of_time_gets_no_answer(self):
        m = story(*SALLY, WHERE("ball"))
        m["links"].pop()                                                      # the question is in no line
        self.assertIsNone(self.answer(m))

    def test_time_is_one_line(self):
        m = story(*SALLY, WHERE("ball"))
        m["links"].append({"from": "s3", "rel": "AFTER", "to": "s1"})          # s3 right after s1 and s2
        self.assertTrue(validate(m, READER.vocab))
        m = story(*SALLY, WHERE("ball"))
        m["links"].append({"from": "s1", "rel": "AFTER", "to": "q1"})          # round in a circle
        self.assertTrue(validate(m, READER.vocab))
        m = story(*SALLY, WHERE("ball"))
        m["links"].append({"from": "s1", "rel": "BEFORE", "to": "ball"})       # an entity is not a moment
        self.assertTrue(validate(m, READER.vocab))

    def test_the_answer_is_said_by_its_name_or_concept(self):
        m = story(*SALLY, WHERE("ball"))
        box = next(e for e in m["entities"] if e["id"] == "box")
        box["name"] = "green crate"
        self.assertEqual(self.answer(m), "Green crate.")
        del box["name"], box["is"]                                             # nothing to say it by
        self.assertIsNone(self.answer(m))


BE = "BE (SOMEONE/SOMETHING)"


def theory(facts, rules=()):
    """A theory's reading, written by hand: facts ("Anne", "big") or ("Anne", "big", "neg"),
    and rules ([conditions], conclusion) of qualities said of someone unnamed."""
    ents, stmts, links = {}, [], []

    def ent(name, head):
        key = name.lower() if name else f"x{len(stmts)}"
        ents.setdefault(key, {"id": key, "head": head, **({"name": name} if name else {})})
        return key

    def stmt(x, quality, neg=False):
        s = {"id": f"s{len(stmts) + 1}", "pred": BE, "roles": {"subj": x, "obj": ent(quality, "SOMETHING")}}
        if neg:
            s["mods"] = {"polarity": "neg"}
        stmts.append(s)
        return s["id"]

    for name, quality, *neg in facts:
        stmt(ent(name, "SOMEONE"), quality, bool(neg))
    for conditions, conclusion in rules:
        x = ent(None, "SOMEONE")
        cs = [stmt(x, c) for c in conditions]
        c = stmt(x, conclusion)
        links += [{"from": c, "rel": "IF", "to": a} for a in cs]
    return {"kind": "statement", "entities": list(ents.values()), "statements": stmts, "links": links}


def whether(name, quality, neg=False):
    """A yes/no question: is it true that name is (not) quality?"""
    s = {"id": "s1", "pred": BE, "roles": {"subj": "x", "obj": "q"}}
    if neg:
        s["mods"] = {"polarity": "neg"}
    return {"kind": "question", "statements": [s], "asked": "s1",
            "entities": [{"id": "x", "head": "SOMEONE", "name": name}, {"id": "q", "head": "SOMETHING", "name": quality}]}


OPEN = [("assume", ("open",))]


class Theories(unittest.TestCase):
    """Theory readings written by hand, to check the bridges to logic.kg."""

    ANNE = theory([("Anne", "big"), ("Anne", "kind")],
                  [(["big", "kind"], "nice"), (["nice"], "round")])

    def judge(self, m, *question, world=()):
        for g in (m, whether(*question)):
            self.assertEqual(validate(g, READER.vocab), [])
        return READER.answer(whether(*question), [m], world)[0]

    def test_facts_and_rules_in_a_line(self):
        self.assertEqual(self.judge(self.ANNE, "Anne", "nice"), "True.")
        self.assertEqual(self.judge(self.ANNE, "Anne", "round"), "True.")        # two rules, one after the other
        self.assertEqual(self.judge(self.ANNE, "Anne", "round", True), "False.")

    def test_closed_and_open_world(self):
        self.assertEqual(self.judge(self.ANNE, "Anne", "red"), "False.")
        self.assertEqual(self.judge(self.ANNE, "Anne", "red", True), "True.")
        self.assertEqual(self.judge(self.ANNE, "Anne", "red", world=OPEN), "Unknown.")
        self.assertEqual(self.judge(self.ANNE, "Bob", "big", world=OPEN), "Unknown.")
        self.assertEqual(self.judge(self.ANNE, "Anne", "round", world=OPEN), "True.")
        told_not = theory([("Anne", "red", "neg")])
        self.assertEqual(self.judge(told_not, "Anne", "red", world=OPEN), "False.")

    def test_every_condition_counts(self):
        m = theory([("Bob", "big")], [(["big", "kind"], "nice")])
        self.assertEqual(self.judge(m, "Bob", "nice"), "False.")

    def test_one_condition_of_several_laws(self):
        """Two rules share a statement (one sentence, two conclusions): each law has its own copy."""
        m = theory([("Bob", "big")], [(["big"], "red")])
        x = next(e["id"] for e in m["entities"] if "name" not in e)
        m["statements"].append({"id": "s9", "pred": BE, "roles": {"subj": x, "obj": "round"}})
        m["entities"].append({"id": "round", "head": "SOMETHING", "name": "round"})
        m["links"].append({"from": "s9", "rel": "IF", "to": "s2"})
        self.assertEqual(self.judge(m, "Bob", "red"), "True.")
        self.assertEqual(self.judge(m, "Bob", "round"), "True.")

    def test_a_rule_read_in_part_is_not_learnt(self):
        """A quality with no name cannot be said: the law is unfinished, so it is not used."""
        m = theory([("Bob", "big")], [(["big"], "red")])
        next(e for e in m["entities"] if e.get("name") == "red").pop("name")
        self.assertEqual(self.judge(m, "Bob", "red", world=OPEN), "Unknown.")

    def test_a_rule_is_not_a_fact(self):
        m = theory([], [(["big"], "red")])
        self.assertEqual(self.judge(m, "Bob", "red", world=OPEN), "Unknown.")

    def test_read_by_the_llm(self):
        """A theory in other words than ProofWriter's, read by the model (cached)."""
        omar = ("Omar is tall, and he is always calm. Nadia isn't calm at all. Anyone who is tall and calm "
                "is patient. Patient people tend to be kind, too.")
        for q, closed, open_ in [("Is Omar kind?", "True.", "True."),
                                 ("Is Nadia patient?", "False.", "Unknown."),
                                 ("Is it true that Nadia is not calm?", "True.", "True.")]:
            with self.subTest(q=q):
                self.assertEqual(READER.ask(q, [omar])["answer"], closed)
                self.assertEqual(READER.ask(q, [omar], OPEN)["answer"], open_)
        olia = "Оля висока й завжди спокійна. Тарас не спокійний. Хто високий і спокійний, той терплячий."
        self.assertEqual(READER.ask("Чи Тарас терплячий?", [olia])["answer"], "False.")

    def test_a_hedge_counts(self):
        """"Bob may be big", "big people can be red": in a theory, a hedge does not weaken."""
        m = theory([("Bob", "big")], [(["big"], "red")])
        m["statements"][0]["mods"] = {"modality": "MAYBE"}
        m["statements"][-1]["mods"] = {"modality": "CAN"}
        self.assertEqual(self.judge(m, "Bob", "big", world=OPEN), "True.")
        self.assertEqual(self.judge(m, "Bob", "red", world=OPEN), "True.")
        m["statements"][0]["mods"] = {"modality": "MAYBE", "polarity": "neg"}       # "Bob may not be big"
        self.assertEqual(self.judge(m, "Bob", "big", world=OPEN), "False.")
        self.assertEqual(self.judge(m, "Bob", "red", world=OPEN), "Unknown.")


class Prompt(unittest.TestCase):
    def test_the_examples_are_valid_and_answered(self):
        """Every example of the prompt is a valid reading, and the kernel answers the ones it can."""
        import json
        import re
        text = system_prompt(READER.vocab)
        examples = re.findall(r"^\"([^\n]+)\"\n```\n(.+?)\n```", text, re.S | re.M)
        self.assertGreaterEqual(len(examples), 8)
        answers = {}
        for question, graph in examples:
            m = json.loads(graph)
            with self.subTest(q=question):
                self.assertEqual(validate(m, READER.vocab), [])
                answers[question] = READER.answer(m)[0]
        self.assertEqual(answers["Mary went to the kitchen. Where is Mary?"], "Kitchen.")
        self.assertEqual(answers["Is 538 an even or an odd number?"], "Even.")
        self.assertEqual(next(a for q, a in answers.items() if q.startswith("Anna and Tom")), "Basket.")
        mia = json.loads(next(g for q, g in examples if q.startswith("Mia has been")))
        sad = json.loads(next(g for q, g in examples if q == "Is it true that Mia is not sad?"))
        self.assertEqual(READER.answer(sad, [mia])[0], "False.")
        self.assertEqual(READER.answer(sad, [mia], OPEN)[0], "False.")

    def test_the_prompt_lists_the_vocabulary(self):
        text = system_prompt(READER.vocab)
        for word in ("subtract", "BE (SOMEWHERE)", "DON'T WANT", "number"):
            self.assertIn(word, text)

    def test_json_in_a_reply(self):
        self.assertEqual(first_json('Here:\n```json\n{"kind": "none"}\n```'), {"kind": "none"})


@unittest.skipUnless(os.environ.get("NSM_MEANING_LIVE") and ENV_FILE.is_file(),
                     "set NSM_MEANING_LIVE=1 and write the LLM's settings to .env to call the LLM")
class Live(unittest.TestCase):
    def test_the_llm_reads_a_new_question(self):
        with tempfile.TemporaryDirectory() as d:
            r = Reader(BASE, cache=Path(d) / "cache.json").ask("What do you get if you add 19 to 74?")
            self.assertEqual(r["errors"], [])
            self.assertEqual(r["answer"], "Ninety-three.")


if __name__ == "__main__":
    assert CACHE.exists()
    unittest.main(verbosity=2)
