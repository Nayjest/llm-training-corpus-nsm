"""Fresh instructions can be answered from the user turn alone."""

from collections import Counter
from dataclasses import replace
from itertools import islice
import random
import unittest
from unittest.mock import patch

from nsm import audit, chat, validate
from nsm.core import choices, grounded, passage
from nsm.core.realize import Language


def draws(langs, count):
    return list(islice(choices.cases(langs, 471, testing=False, accept=lambda *_: True), count))


class FreshChoices(unittest.TestCase):
    def test_round_trip_and_recompute_every_answer(self):
        langs = {code: Language.load(code) for code in Language.available()}
        rows = draws(list(langs.values()), 64 * len(langs))
        self.assertEqual(len({prompt for _, _, prompt, _ in rows}), len(rows))
        # Six languages swap one name lookup for a letter lookup; other mixes keep it.
        expected = Counter(fact_name=4, find_name=4, fact_letter=8, find_number=8, repeat=8,
                           fact_open=4, fact_other=2, fact_gap=4, fact_changed=4, fact_extra=4,
                           fact_kept=2, fact_reword=2, fact_retold=2)
        expected["find_letter" if len(langs) == 6 else "find_name"] += 8
        for code, lang in langs.items():
            with self.subTest(lang=code):
                systems = chat.system_lines_for(code)
                tasks = Counter(task for c, task, _, _ in rows if c == code)
                self.assertEqual(tasks, expected)
                for c, _, prompt, answer in rows:
                    if c != code:
                        continue
                    text = choices.text_of(prompt, answer)
                    turns = chat.messages_of(text, systems)
                    self.assertEqual([t["role"] for t in turns], ["user", "assistant"])
                    self.assertEqual(chat.corpus_of(turns), text)
                    self.assertEqual(choices.read_answer(lang, turns[0]["content"]), turns[1]["content"])

    def test_one_fact_changes_and_only_its_answer_moves(self):
        rng = random.Random(42)
        for code in Language.available():
            lang = Language.load(code)
            for i in range(24):
                group = grounded.family(lang, (2*i, 2*i+1), i % 2, rng)
                self.assertEqual(len({p for _, p, _ in group}), 8)
                text, question, answer = {}, {}, {}
                for task, prompt, reply in group:
                    self.assertNotRegex(prompt, r"(?m)^[AB]\. ")
                    self.assertEqual(len(reply.split()), 1)
                    self.assertEqual(choices.read_answer(lang, prompt), reply)
                    text[task], question[task] = prompt.split("\n", 1)
                    answer[task] = reply
                for task in ("fact_gap", "fact_other", "fact_reword"):
                    self.assertEqual(text[task], text["fact_open"])
                self.assertNotEqual(question["fact_open"].splitlines()[0], question["fact_reword"].splitlines()[0])
                self.assertEqual(answer["fact_open"], answer["fact_reword"])
                self.assertEqual(question["fact_open"], question["fact_retold"])
                self.assertEqual(answer["fact_open"], answer["fact_retold"])
                self.assertNotEqual(text["fact_open"], text["fact_retold"])
                self.assertEqual(text["fact_kept"], text["fact_changed"])
                self.assertNotEqual(answer["fact_open"], answer["fact_other"])
                self.assertEqual(answer["fact_changed"], answer["fact_other"])
                for task in ("fact_kept", "fact_extra"):
                    self.assertEqual(answer[task], answer["fact_open"])
                for task in ("fact_changed", "fact_extra"):
                    self.assertEqual(question[task], question["fact_open"])
                base, changed, extra = [set(grounded.read_facts(lang, text[t]))
                                        for t in ("fact_open", "fact_changed", "fact_extra")]
                before, = base - changed
                after, = changed - base
                self.assertNotEqual(before.who, after.who)
                self.assertEqual(replace(before, who=after.who), after)
                self.assertEqual({(f.who, f.pred) for f in base},
                                 {(f.who, f.pred) for f in grounded.read_facts(lang, text["fact_retold"])})
                self.assertTrue(base < extra)
                self.assertEqual(len(extra - base), 1)

    def test_one_wording_can_support_but_never_supply_a_paraphrase(self):
        lang = Language.load("en")
        for alts in ([], [lang.logic["predicates"]["dog"]]):
            table = dict(lang.logic, forms=dict(lang.logic["forms"], dog=alts))
            limited = replace(lang, logic=table)
            self.assertTrue(any("logic dog" in error for error in audit.reasoning(limited)))
            for seed in range(8):
                topics = grounded.topics(limited, random.Random(seed), 4)
                self.assertNotIn("dog", [t[0] for t in topics])
                self.assertIn("dog", [p for t in topics for p in t[1:]])
            for _, _, prompt, answer in draws([limited], 64):
                self.assertEqual(choices.read_answer(limited, prompt), answer)
        with self.assertRaisesRegex(ValueError, "distinct wordings"):
            draws([replace(lang, logic=dict(lang.logic, forms={}))], 64)

    def test_gap_requires_one_complete_sentence_and_one_word(self):
        lang = Language.load("en")
        text = "John owns a dog. Mary speaks French."
        for span in ("John ___ a dog.", "Mary speaks ___.", "___ owns a dog."):
            question = passage.gap_questions("en", span)[0]
            word = choices.read_answer(lang, text + "\n" + question).removesuffix(".")
            self.assertIn(span.replace(passage.GAP, word), text)
        for span in ("John ___ a ___.", "John ___", "Mary owns a ___.", "John owns a dog. Mary speaks ___."):
            with self.assertRaises(ValueError):
                choices.read_answer(lang, text + "\n" + passage.gap_questions("en", span)[0])

    def test_gap_never_falls_back_to_a_short_word(self):
        rng = random.Random(42)
        for sentence, focus in (("Samuel plays for a football team and has a job at a library.", "has a job at a library"),
                                ("Benjamin grows tomatoes in the garden and is in a choir.", "is in a choir"),
                                ("Caroline se lève de bonne heure et a un chien.", "a un chien"),
                                ("John speaks French and has a dog.", "has a dog"),
                                ("Jan singt im Chor und steht früh auf.", "steht früh auf")):
            for position in ("first", "middle", "last"):
                span, word = grounded.gap(sentence, position, focus, False, rng)
                self.assertGreaterEqual(len(word), passage.LETTERS)
                self.assertEqual(span.replace(passage.GAP, word), sentence)
        with self.assertRaisesRegex(ValueError, "no word long enough"):
            grounded.gap("Jo has a dog.", "last", "has a dog", False, rng)

    def test_missing_predicate_reuses_only_a_supporting_fact(self):
        lang = Language.load("en")
        for missing in ("dog", "tomatoes"):
            table = {p: v for p, v in lang.logic["predicates"].items() if p != missing}
            reduced = replace(lang, logic=dict(lang.logic, predicates=table))
            self.assertEqual(audit.reasoning(reduced), [f"logic predicates: no {missing}"])
            topics = grounded.topics(reduced, random.Random(42), 4)
            self.assertEqual({p for t in topics for p in t}, set(grounded.PREDICATES) - {missing})
            self.assertTrue(all(len(set(t)) == 4 for t in topics))
            self.assertEqual(len({t[0] for t in topics}), 4)
            for _, _, prompt, answer in draws([reduced], 64):
                self.assertEqual(choices.read_answer(reduced, prompt), answer)

    def test_reject_ambiguous_unasked_and_wrong_answers(self):
        lang = Language.load("en")
        for text in ("John owns a dog. Mary has a dog.", "John speaks French. Mary lives by the sea.",
                     "John owns a dog. John speaks French."):
            with self.assertRaises(ValueError):
                choices.read_answer(lang, text + "\nWho has a dog?")
        with patch.object(choices, "cases", return_value=[
                ("en", "fact_open", "John owns a dog. Mary speaks French.\nWho has a dog?", "Mary.")]):
            self.assertTrue(validate.instructions(lang, 42))

    def test_choices_use_the_supplied_grammar(self):
        lang = Language.load("en")
        wording = lang.choices["name"][0]
        custom = replace(lang, choices=dict(lang.choices, name=[wording]))
        prompts = [p for _, task, p, _ in draws([custom], 32) if task.endswith("_name")]
        self.assertTrue(prompts)
        self.assertTrue(all(prompt.endswith("\n" + wording) for prompt in prompts))

    def test_switch_the_actions_and_reverse_the_options(self):
        for code in Language.available():
            lang = Language.load(code)
            f = lang.choices
            a, b = choices.names_of(lang)[:2]
            for first, second in ((a, b), (b, a)):
                body = " ".join((f["fact"][0].format(x=first), f["fact"][1].format(x=second), f["ask"][0]))
                for left, right in ((a, b), (b, a)):
                    prompt = f"A. {left}\nB. {right}\n{body}\n"
                    self.assertEqual(choices.read_answer(lang, prompt + f["name"][0]), first + ".")
                    self.assertEqual(choices.read_answer(lang, prompt + f["letter"][0]),
                                     "A." if first == left else "B.")
                with self.assertRaises(ValueError):
                    choices.read_answer(lang, f"A. {a}\nB. {a}\n{body}\n" + f["letter"][0])
