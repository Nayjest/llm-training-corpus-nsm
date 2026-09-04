"""Корпус — **без жодної LLM**, будь-якою з підтримуваних мов.

Істина береться зі сцени й словника; зовнішніх залежностей нема. Типи:

  stories  мовно-нейтральні сцени (`story.py`), реалізовані мовою
           (`realize.py`): ланцюг причин, стан між реченнями, питання
  defrule  означення молекули як правило, випадок, висновок — поки лише uk
  define   `> Що значить «X»?`            `< означення`          (uk)
  name     `> <означення> Яке це слово?`  `< X.`                 (uk)
  newword  `> Слово «X» значить: …`       `< приклад вживання`   (uk)

    python nsm/gen.py --lang en --n 200
    python nsm/gen.py --each 1 --print        # по одному тексту кожного типу
    python nsm/gen.py --types stories --n 5 --print
    python nsm/gen.py --lang pl --types hide_find --n 3 --print

Вихід: `out/corpus-<lang>.yaml` і `out/corpus-<lang>.txt`.
Типи, що потребують LLM, — у `../tiny_nsm_ua`.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

from nsm.core.story import Library, generate
from nsm.core.corpus import Item, dump
from nsm.lexicon.examples import Examples
from nsm.lexicon.model import Kind, Lexicon, Word
from nsm.core.realize import Language

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"


def dialog(*turns: tuple[str, str]) -> str:
    """(«u»|«a», текст) → рядки з маркерами `>` і `<`."""
    return "\n".join(f"{'>' if who == 'u' else '<'} {text}" for who, text in turns)


def define(word: Word, examples: list[str]) -> str:
    """Meaning once, and — sometimes — a single sentence to ground it.

    `rule` is an infinitive phrase, so it follows «значить» directly.
    """
    answer = capitalized(word.rule) + "."
    if examples:
        answer += f" Наприклад: {examples[0]}"
    return dialog(("u", f"Що значить «{word.lemma}»?"), ("a", answer))


def name(word: Word, examples: list[str]) -> str:
    return dialog(("u", f"{capitalized(word.rule)} — яке це слово?"),
                  ("a", word.lemma.capitalize() + "."))


def newword(word: Word, examples: list[str]) -> str:
    """Definition once, then as many generated examples as asked for.

    The examples come from the scene machinery, so each one draws new
    names and may switch tense — a fixed sentence taught nothing.
    «щось», not «речення»: the frame itself must stay inside the lexicon.
    """
    ask = "Скажи щось" if len(examples) < 2 else "Скажи ще щось"
    return dialog(("u", f"Слово «{word.lemma}» значить {word.rule}."),
                  ("u", f"{ask} зі словом «{word.lemma}»."),
                  ("a", " ".join(examples)))


def capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


def settled_layer(lex: Lexicon, text: str, word: Word) -> tuple[int, list[str]]:
    """The lowest layer at which the record is closed, and what still escapes.

    A generated example may reach for a word one layer above the one
    being defined («їсти» is layer 1, «їжа» layer 2). The record then
    belongs to that higher layer, and the corpus keeps its order.
    """
    for layer in range(word.layer, max_layer_of(lex) + 1):
        outside = [w for w in lex.check(text, layer)
                   if not lex.by_form.get(w, set()) & {word.lemma}]
        if not outside:
            return layer, []
    return word.layer, outside


def max_layer_of(lex: Lexicon) -> int:
    return max((w.layer for w in lex.of_kind(Kind.MOLECULE)), default=0)


PER_WORD = {"define": define, "name": name, "newword": newword}
EXAMPLES_PER_WORD = [1, 1, 2, 2, 3]      # скільки прикладів просити в `newword`
UK_ONLY = set(PER_WORD) | {"defrule"}


def build(types: list[str], lang_code: str, n: int, max_layer: int,
          seed: int | None, each: int = 0, packs: list[str] | None = None) -> list[Item]:
    """`each` — по стільки текстів КОЖНОГО типу; інакше `n` сцен разом."""
    rng = random.Random(seed)
    lang = Language.load(lang_code)
    library = Library.load(packs)
    items: list[Item] = []

    # `--n` — це скільки текстів вийде разом, а не на кожен тип
    scene_types = [t for t in types if t in library.scenarios]
    if "stories" in types:
        scene_types = [name for name, s in library.scenarios.items()
                       if lang.supports(s, library.actions)]
    plan = ([kind for kind in scene_types for _ in range(each)] if each
            else [rng.choice(scene_types) for _ in range(n)] if scene_types else [])
    for kind in plan:
        scene = generate(library, rng, kind)
        items.append(Item(type=scene.pattern,
                          text=lang.render(scene, rng=rng)))

    uk_types = [t for t in types if t in UK_ONLY]
    if uk_types and lang_code != "uk":
        raise SystemExit(f"типи {', '.join(uk_types)} поки лише для uk")
    if uk_types:
        lex = Lexicon.load()
        if "defrule" in uk_types:
            from nsm.lexicon import defrule
            words = defrule.candidates(lex, library)
            for i in range(each or n):
                text = defrule.definition_rule(lex, library, lang, rng,
                                               words[i % len(words)])
                items.append(Item(type="defrule", text=text))
        # типи, прив'язані до слова, — це повний прохід словником, а не
        # вибірка: кожну молекулу означуємо рівно раз, тож `--n` тут ні до чого
        molecules = [w for w in lex.of_kind(Kind.MOLECULE)
                     if w.definition and w.layer <= max_layer]
        if each:
            molecules = molecules[:each]
        maker = Examples(lang, library)
        for word in molecules:
            shown = maker.for_word(word, rng, rng.choice(EXAMPLES_PER_WORD))
            for kind in (t for t in uk_types if t in PER_WORD):
                text = PER_WORD[kind](word, shown)
                layer, outside = settled_layer(lex, text, word)
                items.append(Item(kind, layer, text, word.lemma,
                                  not outside, outside))

    unknown = set(types) - set(library.scenarios) - UK_ONLY - {"stories"}
    if unknown:
        raise SystemExit(f"невідомі типи: {', '.join(sorted(unknown))}")
    return items


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="uk", choices=Language.available())
    ap.add_argument("--types", default="",
                    help="stories (усі сцени) або окремий сюжет; "
                         "лише uk: defrule, define, name, newword")
    ap.add_argument("--packs", default="",
                    help="які набори схем узяти, через кому; "
                         "без нього — усі з core/packs")
    ap.add_argument("--n", type=int, default=500,
                    help="скільки сцен згенерувати разом; типи define/name/"
                         "newword — це повний прохід словником, вони від --n "
                         "не залежать")
    ap.add_argument("--each", type=int, default=0, metavar="K",
                    help="по K текстів КОЖНОГО типу (замість --n)")
    ap.add_argument("--max-layer", type=int, default=99)
    ap.add_argument("--seed", type=int, help="без нього — щоразу інші тексти")
    ap.add_argument("--print", dest="show", nargs="?", type=int, const=0,
                    metavar="K", help="надрукувати згенероване і нічого не записувати")
    a = ap.parse_args()

    default = "stories,defrule,define,name,newword" if a.lang == "uk" else "stories"
    items = build((a.types or default).split(","), a.lang, a.n, a.max_layer,
                  a.seed, a.each, a.packs.split(",") if a.packs else None)
    items.sort(key=lambda i: (i.layer, i.type, i.word))

    if a.show is not None:
        for item in items[:a.show or None]:
            mark = "" if item.closed else f"   [поза шаром: {', '.join(item.outside)}]"
            print(f"— {item.type}, {a.lang}{mark}")
            print(item.text)
            print()
        return

    OUT.mkdir(exist_ok=True)
    dump(items, OUT / f"corpus-{a.lang}.yaml")
    text = "\n\n".join(i.text for i in items if i.closed)
    (OUT / f"corpus-{a.lang}.txt").write_text(text + "\n", encoding="utf-8")
    counts = Counter(i.type for i in items)
    print(f"{len(items)} записів, замкнених {sum(i.closed for i in items)}, "
          f"{len(text):,} символів → {OUT}/corpus-{a.lang}.*")
    print("  " + ", ".join(f"{kind} {count}" for kind, count in counts.most_common()))


if __name__ == "__main__":
    main()
