"""Inventory denominators, textual read-back and release isolation."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from nsm import chat, release
from nsm.core import access, geography, meaning
from nsm.core.access.audit import sample
from nsm.core.access.plan import applicable
from nsm.core.access.questions import queries
from nsm.core.access.readback import Reader
from nsm.core.access.selection import CAPS, LIMIT, family
from nsm.core.corpus import Item
from nsm.core.realize import Language
from nsm.lexicon import senses


class Access(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lang = Language.load("uk")
        cls.db = access.inventory(cls.lang)
        cls.reader = Reader(cls.db)

    def test_inventory(self):
        c = meaning.concepts()
        self.assertEqual(set(self.db.catalog["senses"]), set(senses.network()))
        self.assertEqual(set(self.db.catalog["cards"]), set(c.cards))
        self.assertEqual(set(self.db.catalog["primes"]), set(c.primes))
        self.assertEqual(len([f for f in self.db.facts if f.relation == "example"]), len(c.primes))
        self.assertEqual(len({f.key for f in self.db.facts}), len(self.db.facts))
        for code in Language.available():
            lang = Language.load(code)
            self.assertEqual(access.problems(lang), [])
            self.assertIn("polish_language", lang.access["labels"])
        self.assertNotEqual(self.db.labels["polish"], self.db.labels["polish_language"])
        self.assertNotIn("pet", self.db.groups["animal"])
        self.assertEqual(self.db.labels["hand"], "рука")
        self.assertEqual(self.db.paths["part", "hand"], {"body"})
        self.assertIn("hand", self.db.paths["part", "thumb"])
        self.assertIn("foot", self.db.paths["part", "toe"])
        for key in ("car", "flight", "moon", "space"):
            self.assertNotEqual(self.db.labels[key], self.db.labels["event:" + key])
        self.assertNotIn("def:good:0", self.db.labels)
        self.assertNotIn("def:bad:0", self.db.labels)

    def test_answers_read_from_the_prompt(self):
        def accepts(prompt, answer):
            return self.reader.accepts(f"> {prompt}\n< {answer}")
        with patch("nsm.core.access.solve", side_effect=AssertionError):
            for prompt, answer, wrong in (
                ("Скільки рук зазвичай у людини?", "2.", "6."),
                ("Скільки рук у людини?", "Дві.", "Шість."),
                ("Скільки рук зазвичай у трьох людей?", "6.", "2."),
                ("Після понеділка йде…", "Вівторок.", "Неділя."),
                ("Назви три кольори.", "Синій, зелений і чорний.", "Синій, синій і чорний."),
                ("Перелічи кілька кольорів.", "Синій і чорний.", "Синій."),
                ("Назви три водні тварини.", "Кит, щука і форель.", "Кит, щука і кіт."),
                ("Три випадкові тварини.", "Кіт, кит і пес.", "Кіт і пес."),
                ("Назви всі дні тижня.", "Понеділок, вівторок, середа, четвер, п'ятниця, субота і неділя.",
                 "Вівторок, понеділок, середа, четвер, п'ятниця, субота і неділя."),
            ):
                self.assertTrue(accepts(prompt, answer), prompt)
                self.assertFalse(accepts(prompt, wrong), prompt)
            self.assertFalse(accepts("?", "2."))

    def test_world_uses_and_quoted_forms_are_separate(self):
        concepts = meaning.concepts()
        for q in queries(self.db, 0):
            ids = access.scene_ids(q)
            for key in ids:
                self.assertIsNotNone(concepts.says(key), key)
            if q.op in ("define", "recognize", "context", "part_of_speech"):
                self.assertFalse(ids)
            if q.mode == "direction":
                self.assertIn("geography:" + q.facts[0].relation, ids)
                self.assertNotIn("card:capital", ids)

    def test_numeric_bindings_are_independent(self):
        with patch("nsm.core.access.readback.queries", return_value=()):
            reader = Reader(self.db)
        prompt = "> Скільки рук зазвичай у трьох людей?\n< "
        self.assertTrue(reader.accepts(prompt + "6."))
        self.assertFalse(reader.accepts(prompt + "2."))
        self.assertFalse(reader.accepts(prompt.replace("трьох", "двох") + "6."))
        self.assertTrue(reader.accepts("> Скільки рук у людини?\n< Дві."))
        self.assertFalse(reader.accepts("> Скільки рук у людини?\n< Шість."))

    def test_release_budget_and_prompt_uniqueness(self):
        rows = list(access.iter_records(self.lang))
        questions = {r.query.prompt: r.query for r, _ in rows}
        self.assertEqual(len(rows), LIMIT)
        self.assertEqual(len(questions), len(rows))
        counts = Counter(family(q) for q in questions.values())
        for key, cap in CAPS.items():
            self.assertGreater(counts[key], 0, key)
            self.assertLessEqual(counts[key], cap, key)
        self.assertLessEqual(sum(q.domain == "geography" for q in questions.values()), CAPS["geography"])
        for op in ("example", "apply"):
            self.assertEqual(len({q.facts[0].subject for q in questions.values()
                                  if q.op == op and q.facts[0].source == "primes"}), 65)
        for prompt in ("Скільки рук у людини?", "Скільки рук зазвичай у трьох людей?",
                       "Назви три водні тварини.", "Назви три імені.", "Назви всі дні тижня.",
                       "Перелічи кілька кольорів.", "Три випадкові тварини."):
            self.assertIn(prompt, questions.keys(), prompt)
        truth = Counter()
        held = set()
        for r, text in rows:
            q = r.query
            if q.op in ("verify", "unknown"):
                truth[text.split("\n< ")[1]] += 1
            if "access:validation" in r.tags:
                held.add(q.op)
            self.assertNotIn("верхніх кінцівок", text)
            self.assertNotIn("’", text)
        yes, no, unknown = self.lang.access["special"]["truth"]
        self.assertEqual(truth[yes], truth[no])
        self.assertGreater(truth[unknown], 0)
        self.assertTrue({"multiply", "compare", "list", "context", "complete", "verify"} <= held)

    def test_typed_readings(self):
        evidence = {}
        for q in queries(self.db, 0):
            f = q.facts[0]
            if q.op in ("synonym", "synonym_back"):
                self.assertEqual(f.source, "network")
                self.assertNotIn(f.subject, ("return", "select", "start"))
            if f.source == "mention":
                self.assertEqual((q.op, q.mode), ("context", "mask"))
            if f.relation == "is":
                self.assertNotIn(f.value, ("head_part", "head_something", "piece"))
                self.assertNotEqual(f.subject, "implement")
            if q.op in ("function", "opposite", "whole") or q.mode == "filter":
                evidence[f.subject, q.op] = access.solve(self.db, q)
                if f.relation == "season":
                    self.assertIn(access.solve(self.db, q), (
                        "Грудень, січень і лютий.", "Березень, квітень і травень.",
                        "Червень, липень і серпень.", "Вересень, жовтень і листопад."))
        self.assertEqual(evidence["axe", "function"], "Колоти дрова.")
        self.assertEqual(evidence["false", "opposite"], "Істинний.")
        self.assertEqual(evidence["forward", "opposite"], "Назад.")
        self.assertNotIn("head_something", self.db.paths["is", "train"])

    def test_evidence_and_routes(self):
        held = release.Held.of(self.lang)
        seen = defaultdict(set)
        truth = Counter()
        primes = defaultdict(set)
        probe = set()
        for q in queries(self.db, 0):
            if q.op not in ("unknown", "verify", "multiply", "contrast", "apply", "example", "property"):
                continue
            r = q.facts[0]
            text = access.render(self.db, q)
            tags = access.tags_of(q)
            item = Item(type="access", tags=tags, text=text)
            split = release.split_of(item, held)
            self.assertNotIn("unseen", [f.source for f in q.facts])
            if split != "probe":
                self.assertFalse(held.shows(item))
            if tags & release.PROBE:
                self.assertEqual(split, "probe", text)
                probe.update(tags & release.PROBE)
            if q.mode == "product":
                seen[tuple(sorted((int(r.value), q.args[0])))].add(split)
            if q.mode == "possible":
                answer = text.split("\n< ")[1]
                truth[answer] += 1
                self.assertTrue(self.reader.accepts(text))
                for wrong in self.lang.access["special"]["truth"]:
                    if wrong != answer:
                        self.assertFalse(self.reader.accepts(f"> {q.prompt}\n< {wrong}"))
            if r.relation == "example":
                primes[r.subject].add(q.op)
        self.assertTrue(all(len(parts) == 1 for parts in seen.values()))
        self.assertEqual(set.union(*seen.values()), {"train", "valid"})
        self.assertEqual(set(truth), set(self.lang.access["special"]["truth"]))
        self.assertEqual(len(primes), 65)
        self.assertTrue(all({"apply", "example"} <= ops for ops in primes.values()))
        self.assertEqual(probe, {"cup:red", "apple:yellow", "book:green"})

    def test_all_questions_checked_and_chat_compatible(self):
        all_rows = 0
        directions = Counter()
        covered = set()
        for record, text in access.generate(self.db):
            self.assertTrue(self.reader.accepts(text), text)
            q = record.query
            all_rows += 1
            if q.mode == "direction":
                directions[text.split("\n< ")[1]] += 1
            if all_rows % 97 == 0:
                self.assertEqual(chat.corpus_of(chat.messages_of(text)), text)
                self.assertFalse(self.reader.accepts(text.split("\n< ")[0] + "\n< ???"))
            covered.update((f.key, q.op) for f in q.facts)
        self.assertGreater(all_rows, LIMIT)
        n = len([1 for r, _, _ in geography.world() if r in geography.AXES])
        self.assertEqual(sorted(directions.values()), [n, n])
        for f in self.db.facts:
            if f.key not in self.db.blocked:
                for op in applicable(f, self.db):
                    self.assertIn((f.key, op), covered)

    def test_distinct_seed_rotates_examples(self):
        def draws(seed):
            return [access.render(self.db, q) for q in queries(self.db, seed)
                    if q.prompt == "Назви три кольори."]
        self.assertEqual(draws(8), draws(8))
        self.assertNotEqual(draws(1), draws(8))

    def test_reserved_evidence_in_every_language(self):
        routes = defaultdict(set)
        for code in Language.available():
            lang = Language.load(code)
            db = access.inventory(lang)
            prompts = {}
            held = release.Held.of(lang)
            unseen = {f.value for f in db.facts if f.source == "unseen"}
            self.assertTrue(unseen)
            for q in queries(db, 0):
                self.assertFalse(any(f.value in unseen for f in q.facts))
                tags = access.tags_of(q)
                validation = "access:validation" in tags
                self.assertEqual(prompts.setdefault(q.prompt, validation), validation, q.prompt)
                if tags & release.PROBE:
                    item = Item(type="access", tags=tags, text=access.render(db, q))
                    self.assertEqual(release.split_of(item, held), "probe", item.text)
                if q.mode == "possible":
                    key = ("hidden", *sorted(f.subject for f in q.facts))
                elif q.mode == "product":
                    key = ("product", *sorted((int(q.facts[0].value), q.args[0])))
                elif q.facts[0].relation in geography.AXES:
                    f = q.facts[0]
                    key = ("places", *sorted((f.subject, f.value)))
                elif q.mode == "mask":
                    key = ("gap", q.facts[0].value)
                elif q.mode == "list":
                    key = ("list", *q.args)
                elif q.facts[0].relation == "scene":
                    key = ("scene", q.facts[0].subject.split(":")[-1])
                else:
                    continue
                routes[key].add("access:validation" in tags)
        self.assertTrue(all(len(parts) == 1 for parts in routes.values()))
        for kind in ("hidden", "product", "places", "gap", "list", "scene"):
            self.assertEqual({next(iter(v)) for k, v in routes.items() if k[0] == kind}, {False, True})

    def test_multiple_proofs_survive_sampling(self):
        proofs = defaultdict(set)
        cases = {}
        for q in queries(self.db, 0):
            if q.op == "filtered_list":
                text = access.render(self.db, q)
                proofs[text].update((f.key, q.op) for f in q.facts)
                cases[text] = q
        text = next(t for t, pairs in proofs.items() if len(pairs) > len(cases[t].facts))
        stages = defaultdict(set)
        with TemporaryDirectory() as folder:
            sample([(cases[text], text, proofs[text])], 1, self.db, 0, stages, Path(folder), {})
            self.assertEqual((Path(folder) / "sample.txt").read_text(encoding="utf-8").strip(), text)
        self.assertEqual(stages["sample"], proofs[text])
