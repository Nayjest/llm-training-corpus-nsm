"""The validator's reader of `text` as a source (§2.3, §5): the rows of a
people table told in sentences, read back by the templates of the
record types that say them — the `people` records' `profile` (a work
and an age) and the city sentence of the transform records.

A sentence is matched to a template with its slots open (a name, a work
in any of its forms, a number of years), the person and what it says
of them collected in the order the text first names them; a sentence of
no template, or a text whose sentences do not tell every person the
same columns, does not read. The rows are then told again from what was
read, by the same templates, and must give the text back.
"""

from __future__ import annotations

import re

from nsm import structured_read as sr
from nsm.core import people
from nsm.core.structured import read as R

SLOT = re.compile(r"\{(\w+)(?:\[(\w+)\])?\}")
SENTENCE = re.compile(r"(?<=\.) (?=\S)")


def _profile(lang) -> tuple[re.Pattern, dict]:
    """The profile template as a pattern, and every work form → (work, gender)."""
    p = lang.people
    works: dict[str, tuple[str, str]] = {}
    out, last = [], 0
    template = p["profile"]
    for m in SLOT.finditer(template):
        out.append(re.escape(template[last:m.start()]))
        name, case = m.groups()
        if name == "a":
            out.append(r"(?P<name>\S+)")
        elif name == "work":
            forms = {f[case]: (w, g) for w, by in p["works"].items() for g, f in by.items() if case in f}
            works.update(forms)
            out.append("(?P<work>" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + ")")
        elif name == "age":
            years = "|".join(map(re.escape, sorted(set(p["years"].values()), key=len, reverse=True)))
            out.append(rf"(?P<age>\d+) (?:{years})")
        else:                                    # a word that agrees with the person: «йому», «їй»
            alts = set(p.get("by_gender", {}).get(case, {}).values())
            out.append("(?:" + "|".join(map(re.escape, sorted(alts, key=len, reverse=True))) + ")")
        last = m.end()
    out.append(re.escape(template[last:]))
    return re.compile("".join(out)), works


def read_text(lang, lines: list[str]) -> sr.Data | None:
    """The rows a text tells, or None where it is no text of them."""
    if len(lines) != 1 or not lang.people.get("profile"):
        return None
    line = lines[0]
    pattern, works = _profile(lang)
    frame = lang.structured["transform"]["facts"]["city"]
    cities = lang.geography["cities"]
    persons: dict[str, dict] = {}
    for s in SENTENCE.split(line):
        m = pattern.fullmatch(s)
        if m and m.group("name") and R.say(lang, s) == s:
            work, g = works[m.group("work")]
            persons.setdefault(m.group("name"), {}).update(work=(work, g), age=int(m.group("age")))
            continue
        name = s.split(" ", 1)[0]
        city = next((c for c in cities.values() if "in" in c and
                     R.say(lang, frame.replace("{row}", name).replace("{value:in}", c["in"])) == s), None)
        if city is None:
            return None
        persons.setdefault(name, {})["city"] = city
    if not persons or len({tuple(sorted(p)) for p in persons.values()}) != 1:
        return None
    columns = sorted(next(iter(persons.values())), key=["age", "city", "work"].index)
    values = lang.structured["values"]["work"]
    rows = []
    for name, p in persons.items():
        row = [name]
        for c in columns:
            if c == "work":
                word = values[p["work"][0]]
                row.append(word[p["work"][1]] if isinstance(word, dict) else word)
            elif c == "city":
                row.append(p["city"]["nom"])
            else:
                row.append(p["age"])
        rows.append(row)
    if told(lang, persons) != line:
        return None
    return sr.Data("text", ["name", *columns], rows)


def told(lang, persons: dict[str, dict]) -> str:
    """The persons told again by the templates."""
    frame = lang.structured["transform"]["facts"]["city"]
    out = []
    for name, p in persons.items():
        if "work" in p:
            work, g = p["work"]
            forms = {"nom": name}
            out.append(R.say(lang, lang.people["profile"].format(
                a=forms, work=lang.people["works"][work][g], age=people.years(lang, p["age"]),
                ga=people.agreeing(lang, g))))
        if "city" in p:
            out.append(R.say(lang, frame.replace("{row}", name).replace("{value:in}", p["city"]["in"])))
    return " ".join(out)
