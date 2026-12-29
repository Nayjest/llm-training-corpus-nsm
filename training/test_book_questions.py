"""Questions about book passages: each answer comes again from the text alone."""

from __future__ import annotations

import random
import tomllib
import unittest
from array import array

from training import book_questions as bq, common, data, tokenizer

EN = ("The heart pumps the blood through the body. Blood goes away from the heart in tubes called arteries. "
      "It comes back to the heart in tubes called veins. The smallest tubes of all are called capillaries. "
      "A grown man has about 5 litres of blood, and a child has less.\n"
      "Doctors in 1628 learned how the blood moves. They watched the pulse of many patients for years.")
OTHER = ("Rivers carry water from the mountains down to the distant sea. Farmers plant wheat along the banks "
         "and harvest golden grain every autumn.")


def books_text(lang: str, n: int = 4) -> list[tuple[str, str]]:
    """Passages and other passages of the bundled training books in `lang`."""
    rows = [r for r in common.read_jsonl(common.REPO / "civilization_books/quality/training.jsonl")
            if r["language"] == lang]
    rng = random.Random(lang)
    found = []
    for r in rng.sample(rows, min(n, len(rows))):
        text = (common.REPO / "civilization_books" / r["clean_path"]).read_text(encoding="utf-8-sig")
        at = rng.randrange(max(1, len(text) - 6000))
        found.append((text[at:at + 2200], text[at + 3000:at + 5200]))
    return found


class Forms(unittest.TestCase):
    def test_every_form_is_answered_again_from_the_text(self):
        for form in bq.FORMS:
            excerpt, asked = bq.ask(EN, "en", random.Random(form), OTHER, 2000, forms=(form,), n=1)
            [(got, question, answer)] = asked
            self.assertEqual(got, form)
            self.assertEqual(bq.solve("en", excerpt, question), (form, answer))
            self.assertNotIn("\n", question + answer)

    def test_an_excerpt_drawn_anywhere_starts_a_sentence_and_is_answered_again(self):
        flowed = bq.reflow(EN)
        firsts = set()
        for seed in range(30):
            excerpt = bq.excerpt_of(EN, 200, random.Random(seed))
            self.assertIn(excerpt, flowed)
            self.assertLessEqual(len(excerpt), 200)
            self.assertTrue(bq.whole(excerpt), excerpt)
            firsts.add(excerpt[:20])
            made = bq.ask(EN, "en", random.Random(seed), OTHER, 200, anywhere=True)
            if made:
                text = bq.record(*made)
                self.assertEqual(bq.solve_record("en", text), [a for _, _, a in made[1]])
        self.assertGreater(len(firsts), 3)
        self.assertEqual(bq.excerpt_of(EN, 200), bq.excerpt_of(EN, 200, None))

    def test_offered_words_and_numbers_do_not_occur_in_the_excerpt(self):
        for seed in range(30):
            rng = random.Random(seed)
            excerpt, asked = bq.ask(EN, "en", rng, OTHER, 2000, forms=("word_present", "number_present"), n=2)
            for form, question, answer in asked:
                options = question.split(": ")[1].rstrip("?").replace(" or ", ", ").split(", ")
                self.assertEqual(len(options), 4)
                self.assertIn(answer[:-1], options)
                for o in options:
                    if o != answer[:-1]:
                        self.assertNotIn(o.casefold(), excerpt.casefold())

    def test_a_gap_has_one_fill_and_no_cut_sentence_is_quoted(self):
        text = "eaten by the cat. The cat sat on the warm mat by the door. The dog sat on the cold mat by the door."
        for seed in range(30):
            made = bq.ask(text, "en", random.Random(seed), OTHER, 2000, forms=("gap_open", "order"), n=2)
            for form, question, answer in made[1] if made else []:
                self.assertNotIn("eaten by", question)
                self.assertEqual(bq.solve("en", made[0], question), (form, answer))

    def test_a_question_whose_answer_is_not_single_has_none(self):
        twice = "The cat sat on the mat by the door. The cat sat on the mat by the door."
        self.assertIsNone(bq.solve("en", twice, "Which word is missing in “The cat sat on the ___ by the door.”?"))
        self.assertIsNone(bq.solve("en", EN, "Which of these numbers is in the text: 1, 2, 3 or 4?"))
        self.assertIsNone(bq.solve("en", EN, "How are you?"))

    def test_underscores_and_angle_brackets_are_never_quoted(self):
        text = "Ils ont appelé _faire mal_ s'y soustraire, et _faire bien_ s'y soumettre. " * 3 + EN
        for seed in range(20):
            for _, question, _ in bq.ask(text, "en", random.Random(seed), OTHER, 4000)[1]:
                self.assertNotIn("_faire", question)
        self.assertIsNone(bq.excerpt_of("> a question\n< an answer", 100))

    def test_spanish_says_u_before_an_o(self):
        lang = bq.wordings()["es"]
        self.assertEqual(bq._options(lang, ["pan", "sal", "vino", "ocho"]), "pan, sal, vino u ocho")
        self.assertEqual(bq._options(lang, ["pan", "sal", "vino", "hora"]), "pan, sal, vino u hora")
        self.assertEqual(bq._options(lang, ["pan", "sal", "vino", "agua"]), "pan, sal, vino o agua")

    def test_every_language_has_every_form(self):
        for code, lang in bq.wordings().items():
            self.assertEqual(set(lang["forms"]), set(bq.FORMS), code)
            for texts in lang["forms"].values():
                self.assertGreaterEqual(len(texts), 2)

    def test_bundled_books_in_every_language(self):
        for code in bq.wordings():
            asked = 0
            for k, (text, other) in enumerate(books_text(code)):
                made = bq.ask(text, code, random.Random(k), other, 1500)
                self.assertIsNotNone(made, code)
                record = bq.record(*made)
                self.assertEqual(bq.solve_record(code, record), [a for _, _, a in made[1]], code)
                asked += len(made[1])
            self.assertGreaterEqual(asked, 8, code)


class Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = tomllib.loads((common.HERE / "configs/qwen3-s-books.toml").read_text(encoding="utf-8"))
        cls.tok = tokenizer.load(tokenizer.for_config(cfg, common.stats()["version"]))

    def chunks(self, lang: str) -> list[data.Chunk]:
        found = []
        for i, (text, other) in enumerate(books_text(lang, 3) * 4):
            ids = self.tok.encode(text + " " + other, add_special_tokens=False).ids[:500]
            found.append(data.Chunk(lang, str(i % 3), f"{lang}:{i}", array("I", ids), 0.0, f"{lang}{i}"))
        return found

    def test_rows_fit_in_both_layouts_and_decode_to_answered_questions(self):
        [c, other] = self.chunks("uk")[:2]
        for layout in ("chat", "corpus"):
            made = data.question_row(self.tok, self.tok.decode(list(c.ids)), self.tok.decode(list(other.ids)),
                                     "uk", random.Random(layout), 512, layout)
            self.assertIsNotNone(made)
            ids, asked = made
            self.assertLessEqual(len(ids) + 2, 512)
            text = self.tok.decode(list(ids), skip_special_tokens=False)
            for _, question, answer in asked:
                self.assertIn(question, text)
                self.assertIn(answer, text)
            self.assertEqual("<|user|>" in text, layout == "chat")
        self.assertIsNone(data.question_row(self.tok, "text", "text", "xx", random.Random(), 512, "corpus"))

    def test_question_rows_keep_the_control_rows_and_places(self):
        recs = [data.Record("uk", "train", i, str(i), [5] * 6, []) for i in range(400)]
        chunks = self.chunks("uk") + self.chunks("en")
        layouts = {"chat": 0.4, "corpus": 0.4, "plain": 0.2}

        def plan(share):
            cfg = dict(schedule="mixed", share=0.2, fixed_rows=True, question_share=share)
            return data.BookSchedule(recs, chunks, cfg, 2, 512, 3, self.tok, layouts)
        prose, asked = plan(0), plan(1.0)
        self.assertEqual(prose.places, asked.places)
        self.assertEqual([prose.count(e) for e in range(2)], [asked.count(e) for e in range(2)])
        self.assertEqual(asked.meta["question_rows"], sum(len(e) for e in asked.chunks))
        self.assertEqual(set(asked.meta["question_layouts"]), {"chat", "corpus"})
        self.assertNotIn("question_rows", prose.meta)
        for code, count in asked.meta["book_targets"].items():
            self.assertEqual(count, sum(c.size for e in asked.chunks for c in e if c.lang == code))
        for a, b in zip(prose.chunks, asked.chunks):
            for x, y in zip(a, b):
                self.assertEqual(y.key, f"{x.key}?")
                self.assertIn("\n> ", self.tok.decode(list(y.ids), skip_special_tokens=False).replace("<|user|>\n", "\n> "))
        rows, _ = asked.packed(recs, 512, 0, 3, 0, None, None)
        self.assertEqual(len(rows), asked.count(0))
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            data.BookSchedule(recs, chunks, dict(schedule="mixed", share=0.2, fixed_rows=True, question_share=0.5),
                              2, 512, 3, None, None)
        with self.assertRaisesRegex(ValueError, "share of the book rows"):
            plan(1.5)

    def test_question_rows_cannot_replace_the_last_full_read(self):
        from training import book_evidence, books
        recs = [data.Record("uk", "train", i, str(i), [5] * 6, []) for i in range(400)]
        chunks = self.chunks("uk")[:2]
        cfg = dict(schedule="mixed", fixed_rows=True, share=0.5, question_share=1, min_passes=1, max_passes=2)
        plan = data.BookSchedule(recs, chunks, cfg, 2, 512, 3, self.tok, None)
        self.assertEqual(plan.meta["question_rows"], 2)
        self.assertEqual(plan.meta["extra_prose_rows"], 0)
        self.assertCountEqual([c.key for epoch in plan.chunks for c in epoch],
                              [c.key + suffix for c in chunks for suffix in ("", "?")])
        cfg["share"] = 0.1
        plan = data.BookSchedule(recs, chunks, cfg, 2, 512, 3, self.tok, None)
        self.assertEqual(plan.meta["extra_prose_rows"], 2)
        self.assertEqual(plan.meta["question_rows"], 1)
        corpus = books.Books(chunks, [], [], {})
        info = dict(seed=3, config={"books": cfg}, dataset={"books": plan.meta})
        counts = book_evidence.draw_counts(info, corpus, plan)
        self.assertEqual(sorted(counts.values()), [1, 2])
        self.assertCountEqual([c for epoch in plan.chunks for c in epoch if not c.key.endswith("?")], chunks)

    def test_chat_phase_questions_are_answered_again_and_only_their_answers_trained(self):
        from training import books
        recs = books.question_records(self.chunks("uk") + self.chunks("en"), self.tok, 40, 300, "0")
        self.assertEqual(len(recs), 40)
        self.assertEqual({r.lang for r in recs}, {"en", "uk"})
        self.assertGreater(len({r.text.split("\n> ")[0] for r in recs}), 20)    # six passages: drawn windows differ
        for r in recs:
            excerpt = r.text.split("\n> ")[0]
            self.assertLessEqual(len(excerpt), 300)
            answers = [line[2:] for line in r.text.split("\n") if line.startswith("< ")]
            self.assertEqual(bq.solve_record(r.lang, r.text), answers)
        self.assertEqual([r.text for r in recs],
                         [r.text for r in books.question_records(self.chunks("uk") + self.chunks("en"), self.tok,
                                                                 40, 300, "0")])
        eos = data.eos_id(self.tok)
        seqs, _, masks = data.packed(recs, 512, eos, 0, 0, self.tok, {"chat": 1.0}, answer_only=True)
        trained = self.tok.decode([int(x) for row, m in zip(seqs, masks) for x, k in zip(row, m) if k and x >= 0],
                                  skip_special_tokens=False)
        self.assertNotIn("<|user|>", trained)
        for r in recs[:10]:
            for line in r.text.split("\n"):
                if line.startswith("< "):
                    self.assertIn(line[2:], trained)
        held = books.question_tests(self.chunks("en"), self.tok, 512, 2, 300)
        self.assertTrue(held)
        for r in held:
            self.assertLessEqual(len(r.text.split("\n> ")[0]), 300)


if __name__ == "__main__":
    unittest.main()
