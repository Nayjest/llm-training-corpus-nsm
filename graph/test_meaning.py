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
        ]:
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
        self.assertTrue(self.broken(lambda m: m.update(asked="s1")))          # a statement, not an entity
        self.assertTrue(self.broken(lambda m: m["statements"][0]["roles"].pop("result")))   # asked, but in no statement
        self.assertTrue(self.broken(lambda m: m.update(kind="statement")))    # a statement asks nothing
        self.assertTrue(self.broken(lambda m: m.update(kind="maybe")))

    def test_mods_and_links(self):
        self.assertTrue(self.broken(lambda m: m["statements"][0].update(mods={"time": "LATER"})))
        self.assertTrue(self.broken(lambda m: m.update(links=[{"from": "s1", "rel": "SO", "to": "s1"}])))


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


class Prompt(unittest.TestCase):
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
