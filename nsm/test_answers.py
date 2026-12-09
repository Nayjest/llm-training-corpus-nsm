"""python -m unittest nsm.test_answers

An answer that tells an event again tells it as the text did: what the
text named first in it keeps its first mention there, "Why does Sophia
feel disappointed? — Because John did not give any bread to Sophia",
not "the bread", which would be some bread the reader has met before.
What the question has already named stays definite.
"""

from __future__ import annotations

import functools
import random
import re
import unittest

from nsm.core import talk
from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate

load = functools.cache(Language.load)


@functools.cache
def talks(n: int = 300) -> list[tuple[talk.Talk, int]]:
    library, rng = Library.load(None), random.Random(7)
    return [(talk.draw(library, rng), rng.getrandbits(64)) for _ in range(n)]


class FirstMention(unittest.TestCase):

    def test_a_talk_answer_keeps_the_talks_article(self):
        lang, checked = load("en"), 0
        for said, seed in talks():
            text = talk.render(lang, said, random.Random(seed))
            told, _, asked = text.partition("\n> ")
            for answer in re.findall(r"\n< (Because .*)", "\n> " + asked):
                for noun in re.findall(r"\bthe (\w+)", answer):
                    checked += 1
                    first = re.search(rf"\b(?:a|an|some|any) {noun}\b", told)
                    # met again later, by its noun or a pronoun: «looked for
                    # an umbrella and found it» — «found the umbrella»
                    later = re.search(rf"\b(?:the|my|your|his|her) {noun}\b"
                                      rf"|\b(?:a|an|some|any) {noun}\b.*\b(?:it|them)\b", told)
                    self.assertFalse(first and not later, text)
        self.assertGreater(checked, 0)

    def test_the_refused_bread(self):
        # «John didn't give me any bread» — «Because John did not give any
        # bread to Sophia»: whatever was refused, as the talk said it
        lang, found = load("en"), 0
        for said, seed in talks():
            text = talk.render(lang, said, random.Random(seed))
            for thing in re.findall(r"(?:did not|didn't) give me any (\w+)", text.partition("\n> ")[0]):
                found += 1
                self.assertRegex(text, rf"\n< Because .* did not give any {thing} to ")
        self.assertGreater(found, 0)

    def test_the_question_names_it_first(self):
        # «Why didn't Henry see the apple? — Because Matthew hid the apple»:
        # the question has said "the apple", so the answer does too
        lang, library = load("en"), Library.load(None)
        for seed in range(6):
            scene = generate(library, random.Random(seed), "take_and_hide")
            text = lang.render(scene, rng=random.Random(seed))
            for q, a in re.findall(r"\n> (Why .*)\n< (.*)", text):
                for noun in re.findall(r"\bthe (\w+)", q):
                    self.assertNotRegex(a, rf"\b(?:a|an|some) {noun}\b", text)

    def test_next_keeps_the_texts_article(self):
        # «Sarah gave some fish to the cat. The cat ate it.» — «The cat
        # meowed. What happened after that? — Sarah gave some fish to the cat.»
        lang, library, checked = load("en"), Library.load(None), 0
        for name in ("feed_cat", "left_in_the_morning", "sort_by_kind", "tidy_rule"):
            for seed in range(6):
                scene = generate(library, random.Random(seed), name)
                if not any(q.kind is Ask.NEXT for q in scene.questions):
                    continue
                text = lang.render(scene, rng=random.Random(seed))
                told = text.partition("\n> ")[0]
                for q, a in re.findall(r"\n> (.* What happened after that\?)\n< (.*)", text):
                    for noun in re.findall(r"\bthe (\w+)", a):
                        if noun in q:
                            continue
                        checked += 1
                        first = re.search(rf"\b(?:a|an|some|any) {noun}\b", told)
                        later = re.search(rf"\bthe {noun}\b", told)
                        self.assertFalse(first and not later, text)
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
