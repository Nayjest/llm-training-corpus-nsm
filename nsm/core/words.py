"""Word records: the letters, words and sentences of the language itself.

    > Яка перша літера в слові «груша»?          > Одна груша, а п'ять?
    < Г.                                         < П'ять груш.
    > Скільки літер у слові «груша»?             > Слово «сховати» називає річ чи дію?
    < П'ять.                                     < Дію.
    > Скільки слів у реченні «Ганна шукала м'яч»?
    < Три.
    > «Де м'яч?» — це питання?
    < Так.

and the alphabet:

    > Яка літера стоїть в абетці після «к»?      > Назви по черзі літери слова «кіт».
    < Л.                                         < К-І-Т.
    > Літера «о» голосна чи приголосна?          > Яке слово пишеться так: К-І-Т?
    < Голосна.                                   < Кіт.
    > Скільки голосних літер у слові «груша»?    > Яке слово йде першим за абеткою: «кіт» чи «дім»?
    < Дві.                                       < Дім.

Everything asked comes from the language's own data: the nouns of the
world's objects, the verbs that have an `inf`, and the sentences of the
stories, one scene per scenario. So the records differ in number from
language to language. A letter is what `str.isalpha` says it is: the
apostrophe of «м'яч» is none. A word of a sentence is what stands
between spaces: «з-під» is one. The grammar's `words` section asks.

The alphabet is the grammar's too: `alphabet` in order, `vowels`, and
`neither`, the letters that are no vowel and no consonant («ь») or both
("y") — never asked about, and a word with one has its vowels left
uncounted. A letter is asked about by its place in the alphabet, a word
is spelled in capitals joined by hyphens, and two words go in the order
of a dictionary, an accented letter sorted as the one `same` names
(«á» as «a»). Only a word of the alphabet's letters is spelled or
sorted: «м'яч» is not. A count of letters agrees with `gender`, the
gender of the word for a letter («дві», «dwie», «una»).

«Річ чи дію» is asked only of a word for a thing one handles — its
object's first class is one of `THINGS`: «м'яч», «куртка», «стілець».
Not of people or animals («люди» is no «річ»), food, drink or a home,
and not of the word that is the answer itself («Слово «річ» називає
річ чи дію?» answers itself).

A name can say what a thing is for — «цукорниця» holds sugar, and so
does a sugar bowl:

    > Для чого цукорниця?                        > Як називається посудина для цукру?
    < Для цукру.                                 < Цукорниця.

Each language lists its own such names (`named_for`): what each is
(`what`), what it is for (`for`) and the word its name is made from
(`base`), which `nsm.audit` finds in the name.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from nsm.concepts import world_ids
from nsm.core import arithmetic, meaning, names, yamlio
from nsm.core.realize import Language, capitalized
from nsm.core.story import Library, generate, shown_traits

OPERATIONS = ("first_letter", "last_letter", "letters", "many", "kind",
              "sentence_words", "is_question",
              "after", "before", "vowel", "vowels_in", "spell", "spelled", "sooner", "size",
              "for_what", "called", "fit")
# what «річ», "a thing", is said of: an object one handles, by its first class
THINGS = frozenset({"thing", "toy", "clothes", "container", "furniture"})
MANY = (2, 5)             # «дві груші», «п'ять груш»: the two plural forms
WORDS = (3, 10)           # a sentence counted has this many words, at least and most
PLAIN = re.compile(r"¿?[\w'’ ,-]+[.?]")    # no quotes, colons or dashes inside
ONE_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")      # «м'яч», not "at home"


@dataclass(frozen=True, slots=True)
class Question:
    op: str
    text: str             # the word, the sentence or the letter asked about
    key: str = ""         # the object, verb or concept the question is about
    n: int = 0            # count, index in named_for, or index in choices
    thing: bool = True    # `kind`: a thing or an action
    tags: frozenset[str] = frozenset()     # a sentence: the traits its scene shows
    other: str = ""       # `sooner`: the second word
    ids: frozenset[str] = frozenset()      # what else it says, for its level: a
                                           # sentence's scene, `sooner`'s second word


@cache
def choices() -> tuple[tuple[str, ...], ...]:
    path = Path(__file__).with_name("facts") / "word_choice.yaml"
    return tuple(tuple(r["choices"]) for r in yamlio.loads(path.read_text(encoding="utf-8")))


def headwords(lang: Language) -> dict[str, str]:
    """Local headwords for the selected senses, including primitive exponents."""
    names = {e.id: e.word for e in meaning.entries(lang.code)}
    forms = lang.words["book_words"]
    result = {}
    for group in choices():
        for key in group:
            sense, = meaning.concepts().world[f"book:{key}"]
            if key in forms or sense in names:
                result[key] = forms[key] if key in forms else names[sense]
    return result


def fits(lang: Language) -> list[Question]:
    """Choose a headword from a situation. One correct answer per slot per set."""
    clues = lang.words["clues"]
    return [Question("fit", clues[key], key, i, ids=frozenset(f"book:{k}" for k in group),
                     tags=frozenset({"book:practice"}))
            for i, group in enumerate(choices()) for key in group]


def questions(lang: Language, library: Library) -> list[Question]:
    nouns = {w["nom"]: key for key, w in lang.objects.items() if ONE_WORD.fullmatch(w["nom"])}
    verbs = {forms["inf"]: key for key, forms in lang.verbs.items() if "inf" in forms}
    found = [Question(op, word, key) for word, key in nouns.items()
             for op in ("first_letter", "last_letter", "letters")]
    found += [Question("many", lang.objects[key]["nom"], key, n) for key in nouns.values()
              for n in MANY if lang.count_form(n) in lang.objects[key]]
    # a word that is both («water»: the drink and "to water") has no one answer
    both = nouns.keys() & verbs.keys()
    answer = lang.words["kinds"]["thing"].split()[-1]          # «річ», "thing"
    found += [Question("kind", word, key) for word, key in nouns.items()
              if word not in both and word != answer and library.kinds.get(key) in THINGS]
    found += [Question("kind", word, key, thing=False) for word, key in verbs.items()
              if word not in both]
    for statement, asked, tags, ids in sentences(lang, library):
        found += [Question("sentence_words", statement, tags=tags, ids=ids),
                  Question("is_question", statement, tags=tags, ids=ids),
                  Question("is_question", asked, tags=tags, ids=ids)]
    found += [Question(op, named["word"], n=i, ids=_named_ids(lang, named))
              for i, named in enumerate(lang.words["named_for"]) for op in ("for_what", "called")]
    return found + alphabet_questions(lang, nouns) + fits(lang)


def _named_ids(lang: Language, named: dict) -> frozenset[str]:
    """What a `named_for` entry says besides its name, for its level: what
    the thing is for and what it is, where the language has them as
    objects ("For birds.", "a box"), and the ids its `says` adds where it
    has not ("para las monedas")."""
    nouns = {w[form].lower(): oid for oid, w in lang.objects.items()
             for form in ("nom", "pl") if w.get(form)}
    heads = (named["base"], named["what"].split()[-1])
    return frozenset({nouns[h.lower()] for h in heads if h.lower() in nouns}
                     | set(named.get("says", ())))


def alphabet_questions(lang: Language, nouns: dict[str, str]) -> list[Question]:
    """Every letter but the last by the one after it, every letter but
    the first by the one before; every letter but `neither` a vowel or
    not; the size of the alphabet; every noun of the alphabet's letters
    spelled, built from its letters, its vowels counted, and put in order
    with another noun drawn for it."""
    said = lang.words
    abc, neither = said["alphabet"], said.get("neither", "")
    found = [Question("after", c) for c in abc[:-1]] + [Question("before", c) for c in abc[1:]]
    found += [Question("vowel", c) for c in abc if c not in neither]
    found.append(Question("size", abc))
    words = sorted((w for w in nouns if spelled(lang, w)), key=lambda w: order(lang, w))
    found += [Question("vowels_in", w, nouns[w]) for w in words
              if not set(w) & set(neither) and vowels(lang, w)]
    found += [Question(op, w, nouns[w]) for w in words for op in ("spell", "spelled")]
    rng = random.Random(f"sooner:{lang.code}")
    others = words[:]
    rng.shuffle(others)
    for a, b in zip(words, others):
        if a != b:
            first, second = (a, b) if rng.random() < 0.5 else (b, a)
            found.append(Question("sooner", first, nouns[first], other=second,
                                  ids=frozenset({nouns[second]})))
    return found


def sentences(lang: Language, library: Library
              ) -> list[tuple[str, str, frozenset[str], frozenset[str]]]:
    """One scene of every scenario the language tells: its first plain
    sentence of WORDS words, its first plain question, the traits the
    scene shows — a green book held out of train is held out here too,
    whichever sentence says it — and the scene's world ids, so a record
    that quotes it is no lower a level than the scene."""
    found = []
    for name in sorted(library.scenarios):
        if not lang.supports(library.scenarios[name], library.actions):
            continue
        scene = generate(library, random.Random(f"words:{name}"), name)
        # its people named before a word is counted: «Gonzalo Pérez» is two
        text = lang.render(scene, rng=random.Random(f"words:{name}"))
        text = names.rename(lang, text, random.Random(f"words:{name}:names"), names.context(scene))
        story, *lines = text.split("\n")
        told = [s for s in _sentences(lang, story)
                if PLAIN.fullmatch(s) and s.endswith(".")
                and WORDS[0] <= len(s.split()) <= WORDS[1]]
        asked = [line[2:] for line in lines if line.startswith("> ") and PLAIN.fullmatch(line[2:])]
        if told and asked:
            found.append((told[0], asked[0], shown_traits(scene.props),
                          frozenset(world_ids(scene))))
    return found


def _sentences(lang: Language, story: str) -> list[str]:
    """The story's sentences: one does not end at a title's point («Mr.
    Jaynes»), so a sentence with one is not plain and is passed over."""
    titles = {t["name"] for ts in lang.naming.get("titles", {}).values() for t in ts}
    found: list[str] = []
    for part in re.split(r"(?<=[.?])\s+", story):
        if found and found[-1].rsplit(" ", 1)[-1] in titles:
            found[-1] += " " + part
        else:
            found.append(part)
    return found


def records(lang: Language, library: Library) -> list[tuple[Question, str]]:
    return [(q, render(lang, q)) for q in questions(lang, library)]


def render(lang: Language, q: Question) -> str:
    said = lang.words
    abc = said["alphabet"]
    if q.op == "fit":
        words = headwords(lang)
        # Vary distractor order without moving the correct option.
        group = list(choices()[q.n])
        position = group.index(q.key)
        group.remove(q.key)
        random.Random(f"fit/{q.key}").shuffle(group)
        group.insert(position, q.key)
        frame = random.Random(f"question/{q.key}").choice([said["fit"], *said["fit_also"]])
        question = frame.format(*[words[k] for k in group], clue=q.text)
        return f"> {question}\n< {capitalized(words[q.key])}."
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
    elif q.op in ("after", "before"):
        question = said[q.op].format(letter=q.text)
        answer = abc[abc.index(q.text) + (1 if q.op == "after" else -1)].upper()
    elif q.op == "vowel":
        question = said[q.op].format(letter=q.text)
        answer = said["sounds"]["vowel" if q.text in said["vowels"] else "consonant"]
    elif q.op == "vowels_in":
        question = said[q.op].format(word=q.text)
        answer = count(lang, vowels(lang, q.text))
    elif q.op == "spell":
        question = said[q.op].format(word=q.text)
        answer = spelled(lang, q.text)
    elif q.op == "spelled":
        question = said[q.op].format(letters=spelled(lang, q.text))
        answer = q.text
    elif q.op == "sooner":
        question = said[q.op].format(a=q.text, b=q.other)
        answer = min(q.text, q.other, key=lambda w: order(lang, w))
    elif q.op == "size":
        question = said[q.op]
        answer = count(lang, len(abc))
    elif q.op == "for_what":                # «Для чого цукорниця? — Для цукру.»
        named = said["named_for"][q.n]
        question = said[q.op].format(word=named["word"])
        answer = named["for"]
    elif q.op == "called":                  # «Як називається посудина для цукру? — Цукорниця.»
        named = said["named_for"][q.n]
        question = said[q.op].format(what=named["what"], **{"for": named["for"]})
        answer = named.get("name", named["word"])
    else:
        question = said[q.op].format(word=q.text)
        letters = [c for c in q.text if c.isalpha()]
        answer = (letters[0].upper() if q.op == "first_letter" else
                  letters[-1].upper() if q.op == "last_letter" else
                  count(lang, len(letters)) if q.op == "letters" else
                  said["kinds"]["thing" if q.thing else "action"])
    return f"> {capitalized(lang.fill(question))}\n< {capitalized(answer)}."


def order(lang: Language, word: str) -> tuple[int, ...]:
    """A word's place in a dictionary: its letters' places in the alphabet."""
    abc, same = lang.words["alphabet"], lang.words.get("same", {})
    return tuple(abc.index(same.get(c, c)) for c in word.lower())


def spelled(lang: Language, word: str) -> str:
    """«К-І-Т», or "" for a word with a sign the alphabet lacks («м'яч»);
    a capital only as its first letter, as German writes a noun: «B-A-L-L»."""
    abc, same = lang.words["alphabet"], lang.words.get("same", {})
    if word[1:] != word[1:].lower() or not all(same.get(c, c) in abc for c in word.lower()):
        return ""
    return "-".join(c.upper() for c in word)


def vowels(lang: Language, word: str) -> int:
    return sum(c in lang.words["vowels"] for c in word.lower())


def count(lang: Language, n: int) -> str:
    """How many letters: the numeral in the gender of the word for a
    letter — «дві», «dwie», «una»; «тридцять три», «trzydzieści dwie»."""
    said = arithmetic.number(lang, n)
    gender = lang.words.get("gender")
    if not gender:
        return said
    if str(n) in lang.numerals:
        return lang.numeral(n, gender, "nom")
    unit = n % 10
    if n > 20 and unit:
        plain, own = lang.numeral(unit, "m", "nom"), lang.numeral(unit, gender, "nom")
        if said.endswith(" " + plain):
            return said[: -len(plain)] + own
    return said
