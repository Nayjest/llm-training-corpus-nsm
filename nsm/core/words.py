"""Word records: the letters, words and sentences of the language itself.

    > Яка перша літера в слові «груша»?          > Одна груша, а п'ять?
    < Г.                                         < П'ять груш.
    > Скільки літер у слові «груша»?             > Слово «сховати» називає річ чи дію?
    < П'ять.                                     < Дію.
    > Скільки слів у реченні «Ганна шукала м'яч»?
    < Три.
    > «Де м'яч?» — це питання?
    < Так.

Everything asked comes from the language's own data: the nouns of the
world's objects, the verbs that have an `inf`, and the sentences of the
stories, one scene per scenario. So the records differ in number from
language to language. A letter is what `str.isalpha` says it is: the
apostrophe of «м'яч» is none. A word of a sentence is what stands
between spaces: «з-під» is one. The grammar's `words` section asks.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from nsm.core import arithmetic
from nsm.core.realize import Language, capitalized
from nsm.core.story import Library, generate, shown_traits

OPERATIONS = ("first_letter", "last_letter", "letters", "many", "kind",
              "sentence_words", "is_question")
MANY = (2, 5)             # «дві груші», «п'ять груш»: the two plural forms
WORDS = (3, 10)           # a sentence counted has this many words, at least and most
PLAIN = re.compile(r"¿?[\w'’ ,-]+[.?]")    # no quotes, colons or dashes inside
ONE_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")      # «м'яч», not "at home"


@dataclass(frozen=True, slots=True)
class Question:
    op: str
    text: str             # the word or the sentence asked about
    key: str = ""         # the object or verb it is the word for; a sentence has none
    n: int = 0            # `many`: how many
    thing: bool = True    # `kind`: a thing or an action
    tags: frozenset[str] = frozenset()     # a sentence: the traits its scene shows


def questions(lang: Language, library: Library) -> list[Question]:
    nouns = {w["nom"]: key for key, w in lang.objects.items() if ONE_WORD.fullmatch(w["nom"])}
    verbs = {forms["inf"]: key for key, forms in lang.verbs.items() if "inf" in forms}
    found = [Question(op, word, key) for word, key in nouns.items()
             for op in ("first_letter", "last_letter", "letters")]
    found += [Question("many", lang.objects[key]["nom"], key, n) for key in nouns.values()
              for n in MANY if lang.count_form(n) in lang.objects[key]]
    # a word that is both («water»: the drink and "to water") has no one answer
    both = nouns.keys() & verbs.keys()
    found += [Question("kind", word, key) for word, key in nouns.items() if word not in both]
    found += [Question("kind", word, key, thing=False) for word, key in verbs.items()
              if word not in both]
    for statement, asked, tags in sentences(lang, library):
        found += [Question("sentence_words", statement, tags=tags),
                  Question("is_question", statement, tags=tags),
                  Question("is_question", asked, tags=tags)]
    return found


def sentences(lang: Language, library: Library) -> list[tuple[str, str, frozenset[str]]]:
    """One scene of every scenario the language tells: its first plain
    sentence of WORDS words, its first plain question, and the traits
    the scene shows — a green ball held out of train is held out here
    too, whichever sentence says it."""
    found = []
    for name in sorted(library.scenarios):
        if not lang.supports(library.scenarios[name], library.actions):
            continue
        scene = generate(library, random.Random(f"words:{name}"), name)
        story, *lines = lang.render(scene, rng=random.Random(f"words:{name}")).split("\n")
        told = [s for s in re.split(r"(?<=[.?])\s+", story)
                if PLAIN.fullmatch(s) and s.endswith(".")
                and WORDS[0] <= len(s.split()) <= WORDS[1]]
        asked = [line[2:] for line in lines if line.startswith("> ") and PLAIN.fullmatch(line[2:])]
        if told and asked:
            found.append((told[0], asked[0], shown_traits(scene.props)))
    return found


def records(lang: Language, library: Library) -> list[tuple[Question, str]]:
    return [(q, render(lang, q)) for q in questions(lang, library)]


def render(lang: Language, q: Question) -> str:
    said = lang.words
    if q.op == "many":
        word = lang.objects[q.key]
        question = said["many"].format(one=lang.counted_word(word, "nom", 1),
                                       n=lang.numeral(q.n, word["gender"], "nom"))
        answer = lang.counted_word(word, "nom", q.n)
    elif q.op == "sentence_words":
        question = said[q.op].format(sentence=q.text.rstrip("."))
        answer = arithmetic.number(lang, len(q.text.split()))
    elif q.op == "is_question":
        question = said[q.op].format(sentence=q.text)
        answer = lang.answers["yes" if q.text.endswith("?") else "no"].rstrip(".")
    else:
        question = said[q.op].format(word=q.text)
        letters = [c for c in q.text if c.isalpha()]
        answer = (letters[0].upper() if q.op == "first_letter" else
                  letters[-1].upper() if q.op == "last_letter" else
                  arithmetic.number(lang, len(letters)) if q.op == "letters" else
                  said["kinds"]["thing" if q.thing else "action"])
    return f"> {capitalized(question)}\n< {capitalized(answer)}."
