"""«Слово X означає …» — a rule, a case, and what follows.

A definition is a rule, so the smallest complete piece of reasoning we can
build is: state the rule, show one case, draw the consequence. All three
parts already exist. The rule is the molecule's `rule` field; the case and
its consequence are one action executed by the scene machinery, which also
supplies the question.

This module used to carry its own Actor/Referent/Discourse classes and a
hand-written table of two rules. Both are gone: any molecule that names an
action with consequences now works, so adding a word adds a pattern.

    python -m nsm.lexicon.defrule --n 3 --check
"""

from __future__ import annotations

import argparse
import random
import sys

from nsm.concepts import level_of, world_ids
from nsm.core.realize import Language
from nsm.core.story import Library
from nsm.lexicon.examples import Examples, shown_words
from nsm.lexicon.model import Kind, Lexicon, Word


def capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


def candidates(lex: Lexicon, library: Library) -> list[Word]:
    """Words that name an action which entails something worth stating."""
    return [w for w in lex.of_kind(Kind.MOLECULE)
            if w.rule and (action := library.actions.get(w.action))
            and action.entails]


def definition_rule(lex: Lexicon, library: Library, lang: Language,
                    rng: random.Random, word: Word | None = None,
                    examples: Examples | None = None) -> tuple[str, int]:
    """Rule, case, consequence — plus the question the scene answers —
    and the level of what the scene says. Pass `examples` when drawing
    many."""
    word = word or rng.choice(candidates(lex, library))
    if examples is None:
        examples = Examples(lang, library)
    scene = examples.scene_for(word, rng, consequences=True)
    if scene is None:
        return "", 0
    # the questions in their first wording: a lead-in may say a word above
    # the dictionary's layer
    return (f"Слово «{word.lemma}» означає {word.rule}. "
            + lang.first_wordings().render(scene, rng=random.Random(rng.getrandbits(64))),
            level_of(world_ids(scene)))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--check", action="store_true", help="check closure")
    a = ap.parse_args()

    lex, library, lang = Lexicon.load(), Library.load(), Language.load("uk")
    rng = random.Random(a.seed)
    for _ in range(a.n):
        text, _ = definition_rule(lex, library, lang, rng)
        print(text)
        if a.check:
            bad = lex.check(text, max(w.layer for w in lex.of_kind(Kind.MOLECULE)),
                            shown_words(lang))
            print("  [closed]" if not bad
                  else f"  [outside the layer: {', '.join(bad)}]")
        print()


if __name__ == "__main__":
    main()
