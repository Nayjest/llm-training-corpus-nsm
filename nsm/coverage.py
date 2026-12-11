"""What a dataset covers, beyond how big it is.

  packs     stories per pack: how much of the data each concept family gets
  objects   how many of the world's objects the text names, and which never
  primes    (uk) how often the text says each NSM prime, and which never

Primes are counted by their Ukrainian exponents (`lexicon/sources/primes.tsv`)
over word forms, so a form with two senses counts for the prime either
way: «мала» is SMALL and also "she had", «до» BEFORE and also "to",
«що» SOMETHING and also "that". A zero is exact; a large count is an
upper bound.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from nsm.core.corpus import Item
from nsm.core.realize import Language
from nsm.core.story import Library
from nsm.lexicon.model import Lexicon

PRIMES = Path(__file__).resolve().parent / "lexicon" / "sources" / "primes.tsv"
WORD = re.compile(r"\w+(?:['’]\w+)*")
NOT_FORMS = {"object", "gender", "bare", "first", "there"}   # word data, not its forms


def packs(items: list[Item], library: Library) -> dict[str, int]:
    """Stories per pack, largest first, ties by name."""
    found = Counter(library.scenarios[i.type].pack for i in items
                    if i.type in library.scenarios)
    return dict(sorted(found.items(), key=lambda kv: (-kv[1], kv[0])))


def objects(lang: Language, library: Library, tokens: set[str]) -> dict:
    """Objects of `objects.yaml` the text names in any of their forms: a
    noun's cases, a skill's infinitive («читати»), a pet's name («Вусик»),
    a shop's name («Соняшник»)."""
    inventory = sorted({o for ids in library.objects.values() for o in ids})
    named = [o for o in inventory if any(
        all(t in tokens for t in WORD.findall(form.lower()))
        for key, form in (lang.objects.get(o) or lang.skills.get(o)
                          or lang.pet_names.get(o) or lang.org_names.get(o) or {}).items()
        if key not in NOT_FORMS and isinstance(form, str) and form)]
    return {"named": len(named), "of": len(inventory),
            "never": [o for o in inventory if o not in named]}


def primes(tokens: list[str], lex: Lexicon) -> dict[str, int]:
    """How many times each prime's exponents occur, by lemma: a one-word
    exponent in any of its forms, a two-word one as a pair of forms in a
    row («не хотів», «тієї самої»)."""
    forms = Counter(tokens)
    lemmas: Counter = Counter()
    for form, n in forms.items():
        for lemma in lex.by_form.get(form, {form}):
            lemmas[lemma] += n
    pairs = Counter(zip(tokens, tokens[1:]))

    def said(word: str, form: str) -> bool:
        return form == word or word in lex.by_form.get(form, ())

    found = {}
    for line in PRIMES.read_text(encoding="utf-8").splitlines()[1:]:
        prime, uk, allolexes, _ = line.split("\t")
        total = 0
        for exponent in [uk, *(a for a in allolexes.split("; ") if a)]:
            words = exponent.split()
            total += (lemmas[exponent] if len(words) == 1 else
                      sum(n for (a, b), n in pairs.items()
                          if said(words[0], a) and said(words[1], b)))
        found[prime] = total
    return found


def tokens_of(texts: list[str]) -> list[str]:
    return [w.lower() for text in texts for w in WORD.findall(text)]
