"""python -m unittest nsm.test_chatfacts

The chat kinds: what each record asks is answered from its facts, in
the form it asks for. The full read-back is `nsm.validate`'s
(`chatted`); here the draw and the answers are checked directly.
"""

from __future__ import annotations

import unittest
from collections import Counter

from nsm.core import chatfacts, logic
from nsm.core.realize import Language


class ChatFacts(unittest.TestCase):
    def test_each_kind_draws_its_records(self) -> None:
        for kind in chatfacts.KINDS:
            made = chatfacts.made(kind)
            self.assertEqual(len(made), chatfacts.RECORDS)
            self.assertEqual({r.kind for r in made}, {kind})
            with_system = sum(r.system[1] >= 0 for r in made)
            if kind == "form":                # its instruction is the system line
                self.assertEqual(with_system, 0)
            else:
                self.assertTrue(0.3 * len(made) < with_system < 0.7 * len(made), (kind, with_system))

    def test_answers_come_from_the_facts(self) -> None:
        for code in ("en", "uk", "es", "pl"):
            lang = Language.load(code)
            for kind in chatfacts.KINDS:
                for r in chatfacts.made(kind):
                    lines = chatfacts.render(lang, r).split("\n")
                    answers = [l[2:] for l in lines if l.startswith("< ")]
                    if kind == "unknown":
                        self.assertEqual(answers, [lang.answers["unknown"]])
                    elif kind == "followup":
                        self.assertEqual(answers[0], chatfacts.name_of(lang, r.people[r.asked]) + ".")
                        self.assertEqual(answers[1], chatfacts.yes_no(lang, chatfacts.fact_of(r, r.asked, r.pred2).yes))
                    elif r.form == "one_word":
                        self.assertEqual(len(answers[0].split()), 1, answers)
                    elif r.form == "full_sentence":
                        record = logic.Record(r.kind, False, r.people, (), r.facts)
                        self.assertEqual(answers[0], lang.fill(
                            logic.fact(lang, record, chatfacts.fact_of(r, r.asked, r.pred))))
                    else:
                        self.assertIn(answers[0], (lang.answers["yes"], lang.answers["no"]))

    def test_the_forms_are_drawn_evenly(self) -> None:
        forms = Counter(r.form for r in chatfacts.made("form"))
        self.assertEqual(set(forms), set(chatfacts.FORMS))
        self.assertTrue(all(n > 50 for n in forms.values()))


if __name__ == "__main__":
    unittest.main()
