"""Generate a corpus **without any LLM**, in any supported language.

Truth comes from the scene and the dictionary; no external dependencies.
Record types:

  stories  language-neutral scenes (`core/story.py`) rendered in a language
           (`core/realize.py`): chain of causes, state between sentences,
           questions about the final state; a title or a question before
           the text now and then (`core/forms.py`)
  arithmetic  `> Два і три — це скільки?`  `< П'ять.` — numbers to 100 on
           their own, the four operations, halves, even and odd; things
           counted within 10; the same in digits, `> 17 + 25` `< 42.`
           (`core/arithmetic.py`), every language
  clock    `> Зараз одинадцята. Котра година буде через три години?`
           `< Друга.` — hours later and earlier, half an hour on, hours
           between two times (`core/clock.py`), every language
  calendar `> Який день іде після понеділка?`  `< Вівторок.` — days of the
           week, months, seasons and their months (`core/calendar.py`),
           every language
  explain  `Взимку холодно. Коли холодно, вода стає льодом.` then why, is
           it true, when — general rules in the present and the chains
           between them (`core/explain.py`), every language
  science  `Кіт живий. М'яч неживий. Усе живе росте, а неживе не росте.`
           then why and is it true; what a thing is made of and what
           the material does (`core/science.py`), every language
  measure  `Стіл важчий за стілець. Книжка легша за стілець.` then which
           is heavier, the lightest, is it true; the corners of a circle,
           a triangle and a square (`core/measure.py`), every language
  geography `Варшава — столиця Польщі. Польща — країна в Європі.` then the
           continent and the language of a city, which city lies farther
           north, which country a river flows through
           (`core/geography.py`), every language
  history  `1989 року впав Берлінський мур. Оля народилася 1985 року.`
           then which event came first or last, how many years from one
           to another, what happened before the birth
           (`core/history.py`), every language
  grid     `На сітці позначено точки A(1; 4), B(4; 4) і C(4; 1).` or the
           points drawn, then a point's coordinates, which point lies
           farther right or higher, the steps between two, where a moved
           point ends up (`core/grid.py`), every language
  shape    a figure or angles drawn on a grid of 64 to 100 cells a side,
           then which figure it is, how many sides or corners, whether an
           angle is right, acute or obtuse, which of two is bigger,
           whether a point lies inside (`core/shape.py`), every language
  numbers  `Скільки буде 2⁷?`, a root, a fraction as a decimal, which is
           greater, or points on a number line drawn in characters, then
           which number a point marks (`core/numbers.py`), every language
  logic    `Кожен, хто має собаку, живе біля моря.`, a fact about each
           of a few people, then what follows of a person or of everyone:
           yes, no, or that it is not known (`core/logic.py`), every language
  relation `Оля — мама Петра.` `Петро — брат Івана.`: facts of who was born
           before whom or who is whose mother, brother, sister, then what
           two of them together tell: who was born first, how two are
           related (`core/relation.py`), every language
  sequence `3, 7, 11, 15, 19`, letters or symbols by one rule, then what
           comes next, at a later place, before the first, the rule; or
           which number breaks it and what it should be
           (`core/sequence.py`), every language
  mind     `Оля поклала м'яч у шухляду. Тарас вийшов із кімнати.`: who saw
           what happen in a room and who was told what, then where the
           thing is, where someone will look for it, whether they know,
           where one thinks another will look; or a box from under one
           thing that holds another (`core/mind.py`), every language
  episode  `Оля подумала: «Куплю яйця в крамниці. Якщо крамниця буде
           зачинена, попрошу в сусідки»`: a plan with one or two
           fallbacks, the ways tried until one works, then why the next
           way, what would have happened otherwise, what was planned for
           a failure; or someone else had solved it already
           (`core/episode.py`), every language
  predict  a row of dominoes and one pushed, gears meshed and one turned,
           a snail climbing by day and sliding by night, a lamp changing
           colors, then what it comes to, found by running it
           (`core/predict.py`), every language
  steps    a job's steps and what each needs done first, then what one
           can start with or do now, what must come before a step,
           whether one step can come before another; or someone who
           wants a job done and the tools they have, then which tool a
           step takes and what a tool is for; or two who share a job,
           each step so many minutes, then when all is done and who
           waits; or a check of shared work at the end, then what is
           left (`core/steps.py`), every language
  estimate a number rounded to tens, hundreds or thousands; three numbers
           added, one taken from another or two multiplied, rounded and
           estimated, then whether someone's result can be right and how
           far the estimate is from the exact value; prices in a shop and
           the parts of a trip estimated, then whether the money is
           enough, the change, when one gets there; which of four numbers
           is nearest (`core/estimate.py`), every language
  people   three people's works and ages, then who is the oldest, who is
           older and by how much, how old one will be, who does what;
           or four people and the languages they speak, then whether two
           can talk and who can help two who cannot (`core/people.py`),
           every language
  propername `У списку записано: «Ткач Олена».` then which word is the
           first name and which the surname; a parent and two children,
           then each child's surname (Пустовий → Пустова); someone who
           helped, then whom one thanked («Панові Ткачу»); a neighbour
           and a friend, then how one greets each («Добрий день, пане
           Ткачу!») (`core/propername.py`), every language, the cases
           in Polish and Ukrainian
  figure   a comparison, a metaphor, a personification or an
           exaggeration said («Сумка Марти була важка як камінь»), then
           what it means in plain words, why the image fits, yes or no,
           and what kind of figure it is (`core/figure.py`), every language
  game     a tic-tac-toe board drawn with its rules, then whose turn it
           is, whether the player can win at once and where, where to
           block, who won (`core/game.py`); or cities named in turn, each
           from the last letter of the one before, then whether the rules
           were kept, which city broke them, which can come next
           (`core/chain.py`); or pebbles taken one to three at a time,
           then how many are left, whether the one to move wins and how
           (`core/pebbles.py`), every language
  program  `ціна = 22` `кількість = 9` `print(ціна * кількість)` then what it
           prints, why a branch is taken, how many times a line runs or a
           function is called, what it computes; Python run to get the
           answers (`core/program.py`), every language
  words    `> Скільки літер у слові «груша»?`  `< П'ять.` — letters, one
           and many, thing or action, words of a sentence, a question or
           not; the alphabet, spelling, a dictionary's order
           (`core/words.py`), every language
  application Choose or quote one of two to four passages that fits a concept.
  vocabulary  A book word in a sentence of its definition's facts, asked about.
  access      Standalone questions about concepts, examples and connected facts.
  transfer    The same words in two situations, analogies, what carries over from
              one thing to another, what a few cases say of all (`core/transfer.py`).
  structured  A table, a list or a file of data in one of twelve formats, and
              questions of it (`core/structured/`).
  spelling `> Продиктуй по літерах прізвище «Федорчук».`  `< Ф-е-д-о-р-ч-у-к.`
           — a word as it is written: letter by letter and back, its
           letters by place and count, case, which Ukrainian and Latin
           letters look alike; in es and pl ASCII and the marked letters
           (`core/spelling.py`), every language
  unknown  facts about two people, then where one of them lives — which
           nothing says — answered «невідомо»; or a question with no
           text at all, answered so too (`core/chatfacts.py`)
  followup who has what, answered with a name, then a pronoun question
           about that person; or a yes-no question, then «А Мар'ям?» of
           the other one, or «А хто ще?» of three (`core/chatfacts.py`)
  form     an instruction about the answer's form (one word, a full
           sentence, так чи ні), then the question in that form
           (`core/chatfacts.py`)
  conversation  a chat that changes topic: a greeting, two or three
           records of other types, thanks or goodbye
           (`core/conversation.py`)
  known    a question with no text, answered from the geography world,
           or «Не знаю.» for what it does not hold (`core/known.py`)
  about    what it knows of a thing, a person or a country, asked with
           no text: the card's explication and what the worlds say of
           it; one fact of the worlds; a «why» the worlds answer, or
           «Не знаю.» (`core/about.py`)
  hello    the social turns of a chat: a greeting, how things are, who
           this is, what it can do, thanks, sorry, «добре», goodbye, and
           the replies; some a short chat with facts and a question
           (`core/chatfacts.py`)
  talk     two people meet: one tells why they feel good or bad, says
           sorry for a wrong, or asks for a thing; six layouts
           (`core/talk.py`), every language
  meaning  `> Що означає «радий»?`  `< Хтось відчуває щось добре…` and
           the definition back to its word: every concept card said in
           the language's own NSM (`core/meaning.py`), every language
  defrule  a molecule's definition as rule, case and conclusion (uk only)
  define   `> Що означає «X»?`            `< definition`          (uk)
  name     `> <definition> — яке це слово?` `< X.`                (uk)
  newword  `> Слово «X» означає …`        `< usage example`       (uk)

    python -m nsm --lang en --n 200
    python -m nsm --each 1 --print            # one text of every type
    python -m nsm --types stories --n 5 --print
    python -m nsm --lang pl --types hide_find --n 3 --print
    python -m nsm --lang es --types talk --n 3 --print

Output: `nsm/out/corpus-<lang>.yaml` and `nsm/out/corpus-<lang>.txt`.
Published datasets are built by `python -m nsm.release`.
Types that need an LLM live in `tiny_nsm_ua/`.
"""

from __future__ import annotations

import argparse
import importlib
import random
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

from nsm.concepts import IDS, level_of, sum_ids, word_ids, world_ids
from nsm.core import arithmetic, forms, meaning, talk, translate, typos
from nsm.core import names as naming
from nsm.core.kinds import ONE_PASS, RECORDS
from nsm.core.plan import PackError
from nsm.core import words as word_records
from nsm.core.story import Library, generate, pick, seeded, shown_traits
from nsm.core.corpus import Item, dump
from nsm.lexicon.examples import Examples, Shown, shown_words
from nsm.lexicon.model import Kind, Lexicon, Word
from nsm.core.realize import Language

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"


def dialog(*turns: tuple[str, str]) -> str:
    """(«u»|«a», text) pairs → lines marked `>` (user) and `<` (answer)."""
    return "\n".join(f"{'>' if who == 'u' else '<'} {text}" for who, text in turns)


def define(word: Word, examples: list[Shown]) -> str:
    """Meaning once, and — sometimes — a single sentence to ground it.

    `rule` is an infinitive phrase, so it follows «означає» directly.
    """
    answer = capitalized(word.rule) + "."
    if examples:
        answer += f" Наприклад: {examples[0].text}"
    return dialog(("u", f"Що означає «{word.lemma}»?"), ("a", answer))


def name(word: Word, examples: list[Shown]) -> str:
    return dialog(("u", f"{capitalized(word.rule)} — яке це слово?"),
                  ("a", word.lemma.capitalize() + "."))


def newword(word: Word, examples: list[Shown]) -> str:
    """Definition once, then as many generated examples as asked for.

    The examples come from the scene machinery, so each one draws new
    names and may switch tense — a fixed sentence taught nothing.
    «щось», not «речення»: the frame itself must stay inside the lexicon.
    """
    ask = "Скажи щось" if len(examples) < 2 else "Скажи ще щось"
    return dialog(("u", f"Слово «{word.lemma}» означає {word.rule}."),
                  ("u", f"{ask} зі словом «{word.lemma}»."),
                  ("a", " ".join(e.text for e in examples)))


def capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


def settled_layer(lex: Lexicon, text: str, word: Word,
                  also: frozenset[str] = frozenset()) -> tuple[int, list[str]]:
    """The lowest layer at which the record is closed, and what still escapes.

    A generated example may reach for a word one layer above the one
    being defined («їсти» is layer 1, «їжа» layer 2). The record then
    belongs to that higher layer, and the corpus keeps its order. `also`
    — the words an example may name besides the lexicon's (`shown_words`).
    """
    for layer in range(word.layer, max_layer_of(lex) + 1):
        outside = [w for w in lex.check(text, layer, also)
                   if not lex.by_form.get(w, set()) & {word.lemma}]
        if not outside:
            return layer, []
    return word.layer, outside


def max_layer_of(lex: Lexicon) -> int:
    return max((w.layer for w in lex.of_kind(Kind.MOLECULE)), default=0)


PER_WORD = {"define": define, "name": name, "newword": newword}
EXAMPLES_PER_WORD = [1, 1, 2, 2, 3]      # how many examples `newword` asks for
UK_ONLY = set(PER_WORD) | {"defrule"}


def placed(lang: Language, before: str, after: str, people: dict, known) -> list:
    """A module's marks of a marked text, in the text told of its people:
    a free span found again in its line, as the same occurrence of its
    words; a shortcut told of the same people, as later mentions. A mark
    that no longer matches is left out."""
    from dataclasses import replace
    told_lines, marked_lines = after.split("\n"), before.split("\n")
    answers = sum(line.startswith("< ") for line in told_lines)
    later = {slot: naming.Called(c.later, c.later) for slot, c in people.items()}
    out = []
    for m in known:
        if m.role == "free":
            if not 0 <= m.line < len(marked_lines) or marked_lines[m.line][m.at:m.at + len(m.text)] != m.text:
                continue
            nth, line = marked_lines[m.line][:m.at].count(m.text), told_lines[m.line]
            at = -1
            for _ in range(nth + 1):
                at = line.find(m.text, at + 1)
                if at < 0:
                    break
            if at >= 0:
                out.append(replace(m, at=at))
        elif 0 <= m.answer < answers:
            if not set(naming.slots(m.shortcut)) <= set(later):
                continue
            out.append(replace(m, shortcut=naming.told(lang, m.shortcut, later)))
    return out


def one_pass(kind: str, lang: Language, each: int) -> list[tuple[object, str]]:
    """Keep the original order, stopping expensive producers at the requested prefix."""
    module = importlib.import_module(f"nsm.core.{kind}")
    if each > 0 and hasattr(module, "iter_records"):
        return list(islice(module.iter_records(lang), each))
    return module.records(lang)[:each or None]


class SelectionError(ValueError):
    """The requested record types cannot be generated with this selection."""


def build(types: list[str], lang_code: str, n: int, max_layer: int,
          seed: int | None, each: int = 0, packs: list[str] | None = None,
          loaded: tuple[Language, Library, Lexicon | None] | None = None,
          marks: bool = False) -> list[Item]:
    """`each` texts of EVERY type; otherwise `n` scenes in total.
    `loaded` — the language, library and lexicon, for a caller that
    builds many times (`nsm.release`); loaded here otherwise. `marks` —
    each record also gets what the generator knows of its text
    (`Item.marks`): the names drawn, and the marks of a module's own
    `marks(lang, record, text)`; the texts are the same either way."""
    base = random.getrandbits(32) if seed is None else seed
    lang, library, lex = loaded or (Language.load(lang_code), Library.load(packs), None)
    # every text is written with a marker where a name goes, then told
    # of people of its own (core/names.py)
    marked = naming.marked(lang)
    items: list[Item] = []

    def told_of(item: Item, rng: random.Random, context: str = "", known=()) -> Item:
        item.plain = naming.plain(lang, item.text)
        if not marks:
            item.text = naming.rename(marked, item.text, rng, context)
            return item
        people = naming.cast(marked, item.text, rng, context)
        found: list = []
        text = naming.told(marked, item.text, people, found)
        item.marks = (*found, *placed(marked, item.text, text, people, known))
        item.text = text
        return item

    def known_of(module, r, text: str) -> tuple:
        """A module's own marks of a record, where it says any."""
        found = getattr(module, "marks", None) if marks else None
        return tuple(found(marked, r, text)) if found else ()

    for kind in types:
        if kind in library.unavailable:
            raise SelectionError(f"unavailable scenario: {library.unavailable[kind]}")
        if kind in library.scenarios and not lang.supports(library.scenarios[kind], library.actions):
            raise SelectionError(f"unavailable scenario for {lang_code}: {kind}")
    uk_types = [t for t in types if t in UK_ONLY]
    if uk_types and lang_code != "uk":
        raise SelectionError(f"types {', '.join(uk_types)} exist only for uk so far")
    unknown = set(types) - set(library.scenarios) - UK_ONLY - {"stories", *RECORDS}
    if unknown:
        raise SelectionError(f"unknown types: {', '.join(sorted(unknown))}")

    # `--n` is how many texts come out in total, not per type
    scene_types = [t for t in types if t in library.scenarios]
    if "stories" in types:
        scene_types = [name for name, s in library.scenarios.items()
                       if lang.supports(s, library.actions)]
    # each scene has its own draws, named by its scenario and its number:
    # a change to one scenario, or a scenario more, leaves the others' scenes
    plan = ([(kind, i) for kind in scene_types for i in range(each)] if each
            else [(pick(f"{base}/{i}", scene_types), i) for i in range(n)] if scene_types else [])
    for kind, i in plan:
        scene = generate(library, seeded(base, kind, i), kind)
        # what the release may hold out: a green book, a scenario's thing
        tags = shown_traits(scene.props) | {f"scene:{scene.pattern}"}
        # the telling has its own draws: a change in how one text is told
        # (one more variant, one join less) leaves the scene as it was;
        # one record in four has its questions typed (core/typos.py)
        told = seeded(base, kind, i, "told")
        # one in ten asked in two languages, told plain (core/translate.py)
        two = translate.crossed(marked, f"{base}/{kind}/{i}",
                                lambda l, rng, key: l.render(scene, rng=rng, parallel=key),
                                lambda code: not translate.owned(scene)
                                and Language.load(code).supports(library.scenarios[kind], library.actions))
        item = Item(type=scene.pattern,
                    layer=level_of(world_ids(scene) | ({"chat:translate"} if two else forms.ids(lang, scene))),
                    text=two or typos.typed(marked, forms.render(marked, scene, told),
                                            f"{base}/{kind}/{i}"),
                    tags=tags)
        items.append(told_of(item, seeded(base, kind, i, "names"), naming.context(scene)))

    if uk_types:
        lex = Lexicon.load() if lex is None else lex
        maker = Examples(marked, library)
        # a pear named in an example is a word the stories teach: allowed,
        # but the record is then no lower a level than the pear
        also = shown_words(lang)
        if "defrule" in uk_types:
            from nsm.lexicon import defrule
            words = defrule.candidates(lex, library)
            top = max_layer_of(lex)
            for i in range(each or n):
                word = words[i % len(words)]
                rng = seeded(base, "defrule", word.lemma, i // len(words))
                text, level = defrule.definition_rule(lex, library, marked, rng, word, maker)
                outside = lex.check(text, top, also)
                layer = max(settled_layer(lex, text, word, also)[0], level)
                items.append(told_of(Item(type="defrule", layer=layer,
                                          text=text, word=word.lemma, closed=not outside,
                                          outside=outside), seeded(base, "defrule", word.lemma, i, "names"),
                                     "child"))
        # word-bound types are one full pass over the dictionary, not a
        # sample: every molecule is defined exactly once, so `--n` is ignored
        molecules = [w for w in lex.of_kind(Kind.MOLECULE)
                     if w.definition and w.layer <= max_layer]
        if each:
            molecules = molecules[:each]
        for word in molecules:
            rng = seeded(base, "word", word.lemma)
            shown = maker.for_word(word, rng, rng.choice(EXAMPLES_PER_WORD))
            for kind in (t for t in uk_types if t in PER_WORD):
                text = PER_WORD[kind](word, shown)
                layer, outside = settled_layer(lex, text, word, also)
                # `name` says no example; `define` the first one
                said = [] if kind == "name" else shown[:1] if kind == "define" else shown
                layer = max([layer] + [s.level for s in said])
                items.append(told_of(Item(kind, layer, text, word.lemma, not outside, outside),
                                     seeded(base, "word", word.lemma, kind, "names"), "child"))

    # one full pass over the sums, like the dictionary
    if "arithmetic" in types:
        sums = arithmetic.records(marked, library, seeded(base, "arithmetic"), each)
        items += [told_of(Item(type="arithmetic", layer=level_of(sum_ids(s)), text=text,
                               tags=frozenset({arithmetic.family(s)} - {""})),
                          seeded(base, "arithmetic", j, "names"))
                  for j, (s, text) in enumerate(sums)]
    # one pass each, like the clock (which draws nothing); a record's layer
    # is the level of the concepts it says, as a story's. A record that
    # names its place in a release (`draw`) keeps it when the records
    # before it change; the others are placed by their number
    for kind in ONE_PASS:
        if kind in types:
            module = importlib.import_module(f"nsm.core.{kind}")
            items += [told_of(Item(type=kind, layer=level_of(IDS[kind](r)), text=text,
                                   draw=getattr(r, "draw", ""), tags=getattr(r, "tags", frozenset())),
                              seeded(base, kind, j, "names"), naming.KIN.get(kind, ""),
                              known_of(module, r, text))
                      for j, (r, text) in enumerate(one_pass(kind, marked, each))]
    if "words" in types:                     # one pass, with seeds of its own
        # placed in a release by its question, not by its number in the
        # list: a scenario more adds its sentence, and the others keep their place
        items += [told_of(Item(type="words", layer=level_of(word_ids(q)), text=text, tags=q.tags,
                               draw=f"words:{q.op}:{q.text}:{q.other}"),
                          seeded(base, "words", q.op, q.text, q.other, "names"))
                  for q, text in word_records.records(marked, library)[:each or None]]
    if "meaning" in types:                   # one pass; a card's layer is its level
        items += [told_of(Item(type="meaning", layer=e.level, text=text, word=word,
                               rank=e.rank),
                          seeded(base, "meaning", j, "names"))
                  for j, (e, word, text) in enumerate(meaning.records(marked)[:each or None])]

    # a talk is drawn and told with draws of its own, like a story
    if "talk" in types:
        for i in range(each or n):
            said = talk.draw(library, seeded(base, "talk", i))
            told = seeded(base, "talk", i, "told")
            two = translate.crossed(marked, f"{base}/talk/{i}",
                                    lambda l, rng, key, said=said: talk.render(l, said, rng),
                                    lambda code, said=said: not translate.owned(said))
            item = Item(type="talk", layer=level_of(world_ids(said) | ({"chat:translate"} if two else set())),
                        text=two or typos.typed(marked, talk.render(marked, said, told),
                                                f"{base}/talk/{i}"),
                        tags=shown_traits(said.props) | {f"scene:{said.pattern}"})
            items.append(told_of(item, seeded(base, "talk", i, "names"), "child"))

    return items


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="uk", choices=Language.available())
    ap.add_argument("--types", default="",
                    help=f"stories (every scene) or one scenario, {', '.join(RECORDS)}; "
                         "uk only: defrule, define, name, newword")
    ap.add_argument("--packs", default="",
                    help="scene packs to use, comma-separated; "
                         "all of core/packs by default")
    ap.add_argument("--n", type=int, default=500,
                    help="how many scenes to generate in total, and as many "
                         "talks and defrule records; define/name/newword are "
                         "one full pass over the dictionary, arithmetic over "
                         "the sums, and ignore --n")
    ap.add_argument("--each", type=int, default=0, metavar="K",
                    help="K texts of EVERY type (instead of --n)")
    ap.add_argument("--max-layer", type=int, default=99)
    ap.add_argument("--seed", type=int, help="without it, new texts every run")
    ap.add_argument("--print", dest="show", nargs="?", type=int, const=0,
                    metavar="K", help="print K records (all if omitted), write nothing")
    a = ap.parse_args()

    default = ",".join(("stories", *RECORDS, *(("defrule", "define", "name", "newword") if a.lang == "uk" else ())))
    try:
        items = build((a.types or default).split(","), a.lang, a.n, a.max_layer,
                      a.seed, a.each, a.packs.split(",") if a.packs else None)
    except (SelectionError, PackError) as error:
        raise SystemExit(str(error)) from None
    items.sort(key=lambda i: (i.layer, i.type, i.word))

    if a.show is not None:
        for item in items[:a.show or None]:
            mark = "" if item.closed else f"   [outside layer: {', '.join(item.outside)}]"
            print(f"— {item.type}, {a.lang}{mark}")
            print(item.text)
            print()
        return

    OUT.mkdir(exist_ok=True)
    dump(items, OUT / f"corpus-{a.lang}.yaml")
    text = "\n\n".join(i.text for i in items if i.closed)
    (OUT / f"corpus-{a.lang}.txt").write_text(text + "\n", encoding="utf-8",
                                              newline="\n")
    counts = Counter(i.type for i in items)
    print(f"{len(items)} records, {sum(i.closed for i in items)} closed, "
          f"{len(text):,} characters → {OUT}/corpus-{a.lang}.*")
    print("  " + ", ".join(f"{kind} {count}" for kind, count in counts.most_common()))


if __name__ == "__main__":
    main()
