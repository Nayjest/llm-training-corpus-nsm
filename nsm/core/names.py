"""The names records draw people from: the first PEOPLE of names.yaml,
by index, a man's at an even one and a woman's at an odd one, so a
record that draws an index knows the gender. `nsm.audit` checks that
they alternate and that each has every form a record type takes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nsm.core.realize import Language

PEOPLE = 50               # names a record draws from (names.yaml, by index)


def gender(i: int) -> str:
    """m for a man's name, f for a woman's: by the index."""
    return "m" if i % 2 == 0 else "f"


def person(lang: Language, i: int) -> dict:
    """A name in its forms: `nom` and the cases names.yaml gives."""
    entry = lang.names[i % len(lang.names)]
    return {"nom": entry["name"], **{k: v for k, v in entry.items() if k not in ("name", "gender")}}
