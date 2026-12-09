"""Generate a corpus **without any LLM**, in any supported language.

Truth comes from the scene and the dictionary; no external dependencies.
Record types:

  stories  language-neutral scenes (`core/story.py`) rendered in a language
           (`core/realize.py`): chain of causes, state between sentences,
           questions about the final state; a title or a question before
           the text now and then (`core/forms.py`)
  arithmetic  `> Два і три — це скільки?`  `< П'ять.` — numbers to 100 on
           their own, the four operations, halves, even and odd; things
           counted within 10 (`core/arithmetic.py`), every language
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
  logic    `Кожен, хто має собаку, живе в цьому місті.`, a fact about each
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
import random
import sys
from collections import Counter
from pathlib import Path

from nsm.concepts import (calendar_ids, clock_ids, explain_ids, game_ids, geography_ids,
                          grid_ids, history_ids, level_of, logic_ids, measure_ids, mind_ids,
                          predict_ids, program_ids, steps_ids, estimate_ids, people_ids, figure_ids,
                          number_ids, relation_ids, science_ids, sequence_ids, shape_ids, sum_ids,
                          word_ids, world_ids)
from nsm.core import (arithmetic, calendar, clock, estimate, explain, figure, forms, game, geography, grid,
                      history, logic, meaning, measure, mind, numbers, people, predict, program,
                      relation, science, sequence, shape, steps, talk)
from nsm.core import words as word_records
from nsm.core.story import Library, generate, shown_traits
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


def build(types: list[str], lang_code: str, n: int, max_layer: int,
          seed: int | None, each: int = 0, packs: list[str] | None = None,
          loaded: tuple[Language, Library, Lexicon | None] | None = None) -> list[Item]:
    """`each` texts of EVERY type; otherwise `n` scenes in total.
    `loaded` — the language, library and lexicon, for a caller that
    builds many times (`nsm.release`); loaded here otherwise."""
    rng = random.Random(seed)
    lang, library, lex = loaded or (Language.load(lang_code), Library.load(packs), None)
    items: list[Item] = []

    # `--n` is how many texts come out in total, not per type
    scene_types = [t for t in types if t in library.scenarios]
    if "stories" in types:
        scene_types = [name for name, s in library.scenarios.items()
                       if lang.supports(s, library.actions)]
    plan = ([kind for kind in scene_types for _ in range(each)] if each
            else [rng.choice(scene_types) for _ in range(n)] if scene_types else [])
    for kind in plan:
        scene = generate(library, rng, kind)
        # what the release may hold out: a green book, a scenario's thing
        tags = shown_traits(scene.props) | {f"scene:{scene.pattern}"}
        # the telling has its own draws: a change in how one text is told
        # (one more variant, one join less) leaves the other scenes as they were
        told = random.Random(rng.getrandbits(64))
        items.append(Item(type=scene.pattern, layer=level_of(world_ids(scene) | forms.ids(scene)),
                          text=forms.render(lang, scene, told), tags=tags))

    uk_types = [t for t in types if t in UK_ONLY]
    if uk_types and lang_code != "uk":
        raise SystemExit(f"types {', '.join(uk_types)} exist only for uk so far")
    if uk_types:
        lex = Lexicon.load() if lex is None else lex
        maker = Examples(lang, library)
        # a pear named in an example is a word the stories teach: allowed,
        # but the record is then no lower a level than the pear
        also = shown_words(lang)
        if "defrule" in uk_types:
            from nsm.lexicon import defrule
            words = defrule.candidates(lex, library)
            top = max_layer_of(lex)
            for i in range(each or n):
                word = words[i % len(words)]
                text, level = defrule.definition_rule(lex, library, lang, rng, word, maker)
                outside = lex.check(text, top, also)
                layer = max(settled_layer(lex, text, word, also)[0], level)
                items.append(Item(type="defrule", layer=layer,
                                  text=text, word=word.lemma, closed=not outside,
                                  outside=outside))
        # word-bound types are one full pass over the dictionary, not a
        # sample: every molecule is defined exactly once, so `--n` is ignored
        molecules = [w for w in lex.of_kind(Kind.MOLECULE)
                     if w.definition and w.layer <= max_layer]
        if each:
            molecules = molecules[:each]
        for word in molecules:
            shown = maker.for_word(word, rng, rng.choice(EXAMPLES_PER_WORD))
            for kind in (t for t in uk_types if t in PER_WORD):
                text = PER_WORD[kind](word, shown)
                layer, outside = settled_layer(lex, text, word, also)
                # `name` says no example; `define` the first one
                said = [] if kind == "name" else shown[:1] if kind == "define" else shown
                layer = max([layer] + [s.level for s in said])
                items.append(Item(kind, layer, text, word.lemma,
                                  not outside, outside))

    # one full pass over the sums, like the dictionary; last, so the
    # draws of the other types do not depend on whether it is asked for
    if "arithmetic" in types:
        sums = arithmetic.records(lang, library, rng)[:each or None]
        items += [Item(type="arithmetic", layer=level_of(sum_ids(s)), text=text,
                       tags=frozenset({arithmetic.family(s)} - {""})) for s, text in sums]
    # one pass each, like the clock (which draws nothing); a record's layer
    # is the level of the concepts it says, as a story's
    for module, ids in ((clock, clock_ids), (calendar, calendar_ids), (explain, explain_ids),
                        (science, science_ids), (measure, measure_ids),
                        (geography, geography_ids), (history, history_ids),
                        (grid, grid_ids), (shape, shape_ids), (numbers, number_ids),
                        (logic, logic_ids), (relation, relation_ids),
                        (sequence, sequence_ids), (mind, mind_ids), (predict, predict_ids),
                        (steps, steps_ids), (estimate, estimate_ids), (people, people_ids),
                        (figure, figure_ids),
                        (game, game_ids),
                        (program, program_ids)):
        kind = module.__name__.rsplit(".", 1)[1]
        if kind in types:
            items += [Item(type=kind, layer=level_of(ids(r)), text=text)
                      for r, text in module.records(lang)[:each or None]]
    if "words" in types:                     # one pass, with seeds of its own
        items += [Item(type="words", layer=level_of(word_ids(q)), text=text, tags=q.tags)
                  for q, text in word_records.records(lang, library)[:each or None]]
    if "meaning" in types:                   # one pass; a card's layer is its level
        items += [Item(type="meaning", layer=e.level, text=text, word=word)
                  for e, word, text in meaning.records(lang)[:each or None]]

    # after the sums, for the same reason; a talk is told with draws of
    # its own, like a story
    if "talk" in types:
        for _ in range(each or n):
            said = talk.draw(library, rng)
            told = random.Random(rng.getrandbits(64))
            items.append(Item(type="talk", layer=level_of(world_ids(said)),
                              text=talk.render(lang, said, told),
                              tags=shown_traits(said.props) | {f"scene:{said.pattern}"}))

    unknown = set(types) - set(library.scenarios) - UK_ONLY - {"stories", "arithmetic", "clock", "calendar", "explain",
                                                                "science", "measure", "geography",
                                                                "history", "grid", "shape",
                                                                "numbers", "logic", "relation",
                                                                "sequence", "mind", "predict",
                                                                "steps", "estimate", "people", "figure",
                                                                "game",
                                                                "program",
                                                                "words", "talk", "meaning"}
    if unknown:
        raise SystemExit(f"unknown types: {', '.join(sorted(unknown))}")
    return items


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="uk", choices=Language.available())
    ap.add_argument("--types", default="",
                    help="stories (every scene) or one scenario, arithmetic, clock, calendar, explain, science, "
                         "measure, geography, history, grid, shape, numbers, logic, relation, "
                         "sequence, mind, predict, steps, estimate, people, figure, game, program, "
                         "words, "
                         "talk, meaning; "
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

    default = ("stories,arithmetic,clock,calendar,explain,science,measure,geography,history,"
               "grid,shape,numbers,logic,relation,sequence,mind,predict,steps,estimate,people,figure,game,"
               "program,words,"
               "talk,"
               "meaning,"
               "defrule,define,name,newword"
               if a.lang == "uk"
               else "stories,arithmetic,clock,calendar,explain,science,measure,geography,history,"
                    "grid,shape,numbers,logic,relation,sequence,mind,predict,steps,estimate,people,figure,"
                    "game,"
                    "program,"
                    "words,"
                    "talk,"
                    "meaning")
    items = build((a.types or default).split(","), a.lang, a.n, a.max_layer,
                  a.seed, a.each, a.packs.split(",") if a.packs else None)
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
