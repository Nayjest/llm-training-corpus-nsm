"""The experiment's contract, in the corpus's spirit: every case in every
language and header carries a prompt from which the answer can be read
back and recomputed, generation is seeded, and records fit a small
context. Run: python -m unittest experiments.symbolic_foundations.test_cases
"""

from __future__ import annotations

import unittest

from experiments.symbolic_foundations.cases import (
    CASES, DESCRIBE, HEADERS, LANGS, STRINGS, make_record, prompt_of, verify,
)


class TestCases(unittest.TestCase):
    def test_every_case_is_described(self):
        # DATA.md's catalogue is generated from DESCRIBE; a case without
        # a one-line description would silently drop out of the docs
        self.assertEqual(set(DESCRIBE), set(CASES))

    def test_every_language_has_every_case(self):
        for lang in LANGS:
            for case in CASES:
                self.assertIn(case, STRINGS[lang]["titles"], f"{lang} title {case}")
                self.assertIn(case, STRINGS[lang]["clauses"], f"{lang} clause {case}")
            for intent in {v[1] for v in CASES.values()}:
                self.assertIn(intent, STRINGS[lang]["intents"], f"{lang} intent {intent}")

    def test_answers_recompute_from_text_alone(self):
        for case in CASES:
            for lang in LANGS:
                for header in HEADERS:
                    for split in ("train", "test"):
                        for seed in (7, 99):
                            rec = make_record(case, lang, header, seed, split)
                            self.assertTrue(verify(rec), f"{case}/{lang}/{header}/{split}/{seed}:\n{rec.text()}")

    def test_seeded_and_language_independent_shape(self):
        a = make_record("mul_table", "en", "md", 5, "train")
        b = make_record("mul_table", "en", "md", 5, "train")
        self.assertEqual(a.text(), b.text())
        uk = make_record("mul_table", "uk", "md", 5, "train")
        # same canonical expression and answer, different words around them
        self.assertEqual(a.payload["expr"], uk.payload["expr"])
        self.assertEqual(a.answer, uk.answer)
        self.assertNotEqual(a.clause, uk.clause)

    def test_headers_are_distinct_shapes(self):
        # a trace case, where chat_think differs from chat by its <think> block
        seen = {make_record("sub_column", "en", h, 3, "train").text()
                for h in HEADERS}
        self.assertEqual(len(seen), len(HEADERS))
        think = make_record("sub_column", "en", "chat_think", 3, "train").text()
        self.assertIn("<think>", think)
        self.assertIn("</think>\n", think)
        chat = make_record("copy_digits", "en", "chat", 3, "train").text()
        self.assertIn("<|im_start|>user", chat)
        self.assertTrue(prompt_of(make_record("copy_digits", "en", "chat", 3, "train"))
                        .endswith("<|im_start|>assistant\n"))
        self.assertFalse(prompt_of(make_record("copy_digits", "en", "chat", 3, "train"))
                         .strip().endswith("6"))  # the answer is not in the prompt

    def test_records_fit_a_small_context(self):
        for case in CASES:
            for seed in range(20):
                rec = make_record(case, "en", "md", seed, "test", scale="extrapolate")
                self.assertLessEqual(len(rec.text().encode("utf-8")), 512,
                                     f"{case} extrapolate record over 512 bytes")

    def test_prerequisites_exist_and_levels_are_ordered(self):
        order = {name: i for i, name in enumerate(("L0", "L1", "L2", "L3", "L4"))}
        for case, (level, _intent, prereq) in CASES.items():
            for p in prereq:
                self.assertIn(p, CASES)
                self.assertLessEqual(order[CASES[p][0]], order[level],
                                     f"{case} ({level}) depends on later {p}")


if __name__ == "__main__":
    unittest.main()
