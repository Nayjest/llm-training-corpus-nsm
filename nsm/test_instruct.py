"""python -m unittest nsm.test_instruct

Instruction records (core/instruct.py): every language reads back clean
through `nsm.validate`, whose reader works each answer out again from
the text; the conditions and the yes-no questions are as often true as
false; the counts, lengths and uniqueness hold; and the reader fires on
a wrong list, a wrong edit of a text and a name put in the wrong form.
"""

from __future__ import annotations

import re
import unittest
from collections import Counter
from functools import cache

from nsm import validate
from nsm.core import instruct, names
from nsm.core.realize import Language


@cache
def told(code: str) -> list[tuple[instruct.Record, str]]:
    return validate.records_of(instruct, Language.load(code))


def reader(code: str) -> validate._InstructReader:
    return validate._InstructReader(Language.load(code))


def read(code: str, r: instruct.Record, text: str) -> list[str]:
    rd = reader(code)
    return rd.read_text(text) if r.kind == "text" else rd.read_list(text)


class Records(unittest.TestCase):
    def test_every_language_reads_back(self):
        for code in Language.available():
            with self.subTest(lang=code):
                self.assertEqual(validate.instructed(Language.load(code)), [])

    def test_each_kind_has_its_share(self):
        for code in Language.available():
            kinds = Counter(r.kind for r, _ in told(code))
            for kind in instruct.KINDS:
                with self.subTest(lang=code, kind=kind):
                    self.assertGreaterEqual(kinds[kind], 120)
                    self.assertLessEqual(kinds[kind], 240)

    def test_texts_are_unique_and_short(self):
        for code in Language.available():
            texts = [t for _, t in told(code)]
            self.assertEqual(len(texts), len(set(texts)), code)
            # well under 512 tokens: the longest is about 350 of the corpus's BPE
            self.assertLess(max(map(len, texts)), 1100, code)

    def test_conditions_are_no_safe_guess(self):
        """A condition holds about as often as not, and so does a yes-no."""
        for code in ("uk", "en", "de"):
            lang = names.marked(Language.load(code))
            truth: Counter = Counter()
            for r in instruct.made(lang):
                if r.kind != "branch":
                    continue
                items = list(r.items)
                for t in r.turns:
                    if t.form == "if":
                        yes = instruct.holds(lang, items, t.cond)
                        truth["if", yes] += 1
                        items = instruct.edited(lang, r.what, items, t.steps[0] if yes else t.steps[1])
                    elif t.form == "yes_no":
                        truth["yes_no", t.cond[1] in items] += 1
                    else:
                        for s in t.steps:
                            items = instruct.edited(lang, r.what, items, s)
            for form in ("if", "yes_no"):
                with self.subTest(lang=code, form=form):
                    share = truth[form, True] / (truth[form, True] + truth[form, False])
                    self.assertGreater(share, 0.4)
                    self.assertLess(share, 0.6)

    def test_lists_sort_by_the_language_alphabet(self):
        """«є», «і», «ї» and «ґ» sort where the Ukrainian alphabet puts them."""
        lang = Language.load("uk")
        words = ["їжак", "ґанок", "яблуко", "іграшка", "єнот", "гриб"]
        rd = reader("uk")
        self.assertEqual(rd.edit("words", words, ("sort", None, None)),
                         ["гриб", "ґанок", "єнот", "іграшка", "їжак", "яблуко"])
        self.assertEqual(sorted(words, key=lambda w: instruct.words.order(lang, w)),
                         ["гриб", "ґанок", "єнот", "іграшка", "їжак", "яблуко"])

    def test_every_kind_of_turn_is_shown(self):
        ops, forms, modes, text_ops = Counter(), Counter(), Counter(), Counter()
        lang = names.marked(Language.load("uk"))
        for r in instruct.made(lang):
            for t in r.turns:
                forms[t.form] += 1
                ops.update(s.op for s in t.steps)
            modes[r.mode] += 1
            if r.kind == "text" and (done := instruct.text_edits(lang, r)):
                text_ops.update(e.op for e in done[1])
        self.assertLessEqual(set(instruct.EDITS) | set(instruct.QUERIES), set(ops))
        self.assertLessEqual({"plain", "rule", "ask", *instruct.FORMS}, set(forms))
        self.assertLessEqual(set(instruct.MODES), set(modes))
        self.assertLessEqual(set(instruct.TEXT_EDITS), set(text_ops))

    def test_a_name_is_replaced_in_every_form(self):
        """«Дала Агрипині» becomes «Дала Мальві»: the case the text says it in."""
        found = 0
        for r, text in told("uk"):
            if r.kind != "text":
                continue
            lines = text.split("\n")
            for k in range(1, len(lines), 2):
                m = re.fullmatch(r"> .*ім'я «(\w+)» на «(\w+)»\.", lines[k])
                if m and m[1] + " " not in lines[k + 1] and any(
                        w.startswith(m[2][:3]) and w != m[2] for w in re.findall(r"\w+", lines[k + 1])):
                    found += 1
        self.assertGreater(found, 5)

    def test_the_reader_fires(self):
        def first(kind: str, code: str = "uk", need: str = "") -> tuple[instruct.Record, str]:
            return next((r, t) for r, t in told(code) if r.kind == kind and need in t)

        r, text = first("list")
        lines = text.split("\n")
        answer = next(k for k, line in enumerate(lines) if line.startswith("< ") and ", " in line)
        items = lines[answer][2:-1].split(", ")
        items[0], items[1] = items[1], items[0]
        broken = lines[:answer] + ["< " + ", ".join(items) + "."] + lines[answer + 1:]
        self.assertTrue(read("uk", r, "\n".join(broken)), "a list in the wrong order")

        r, text = first("branch")
        lines = text.split("\n")
        broken = lines[:2] + ["< " + lines[2][2:].replace(", ", "; ", 1)] + lines[3:]
        self.assertTrue(read("uk", r, "\n".join(broken)), "a list said otherwise")

        r, text = first("keep", need="Усього")
        self.assertTrue(read("uk", r, text.replace("Усього: ", "Усього: 1", 1)), "a wrong count kept by the rule")

        r, text = first("text", need="речення.\n<")
        lines = text.split("\n")
        k = next(k for k, line in enumerate(lines) if line.startswith("< "))
        broken = lines[:k] + [lines[k].rsplit(" ", 1)[0] + "."] + lines[k + 1:]
        self.assertTrue(read("uk", r, "\n".join(broken)), "an edit of the text cut short")

        r, text = first("text", need="Заміни ім'я")
        lines = text.split("\n")
        k = next(k for k, line in enumerate(lines) if "Заміни ім'я" in line)
        old, new = re.search(r"«(\w+)» на «(\w+)»", lines[k]).groups()
        self.assertTrue(read("uk", r, "\n".join(lines[:k + 1] + [lines[k + 1].replace(new, old)] + lines[k + 2:])),
                        "a name left as it was")
        lines[k + 1] = re.sub(rf"\b{new[:3]}\w*", new, lines[k + 1])         # every form the nominative
        if lines[k + 1] != text.split("\n")[k + 1]:
            self.assertTrue(read("uk", r, "\n".join(lines)), "a name in the wrong case")

        r, text = first("list", need="Скасуй")
        lines = text.split("\n")
        k = next(k for k, line in enumerate(lines) if line.startswith("> Скасуй"))
        self.assertTrue(read("uk", r, "\n".join(lines[:k + 1] + [lines[k - 1]] + lines[k + 2:])),
                        "an undo answered with the list it undoes")


if __name__ == "__main__":
    unittest.main()
