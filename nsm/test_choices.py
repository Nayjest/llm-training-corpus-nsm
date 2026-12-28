"""Fresh instructions can be answered from the user turn alone."""

from collections import Counter
from dataclasses import replace
from itertools import islice
import unittest

from nsm import chat
from nsm.core import choices
from nsm.core.realize import Language


def draws(langs, count):
    return list(islice(choices.cases(langs, 471, testing=False, accept=lambda *_: True), count))


class FreshChoices(unittest.TestCase):
    def test_six_tasks_round_trip_and_recompute_every_answer(self):
        langs = {code: Language.load(code) for code in Language.available()}
        rows = draws(list(langs.values()), 64 * len(langs))
        self.assertEqual(len({prompt for _, _, prompt, _ in rows}), len(rows))
        # Six languages swap one name lookup for a letter lookup; other mixes keep it.
        expected = Counter(fact_name=16, find_name=16, fact_letter=8, find_number=8, repeat=8)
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
