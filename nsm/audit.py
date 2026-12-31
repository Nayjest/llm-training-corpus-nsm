"""Audit: does every language have all the forms the templates ask for.

The vocabulary is tiny, so the requirement is strict: every name and
every concept must have all the cases that occur in templates at all,
and every verb all the genders for every tense used. Then no new pattern
will run into an empty slot. A counted slot («дві груші») asks only the
countable objects for its forms, and numerals for their genders; a spot
slot («під ліжком») asks the objects that afford the relation for the
case its frame names; a trait («червону книжку») asks its declension for
every gender and case a thing that carries it is said in; a link
(«вранці», «перед тим») asks for its frame, or the time word would go
silently missing. Arithmetic records need every operation, each
template saying both numbers. A question in English order needs a base
form of every verb that does not start with an auxiliary. A talk needs
words for everything people say in it, in every layout, and the forms a
teller tells a cause in: «я», «мені», «szukałem», "had looked". A
relative clause («яку дуже хотіла почитати Оля») pairs with its main
one variant by variant, a want that says what for among them. Spelling
records need every question and answer, each saying its slots, every
form of what a word is, of a place and of an alphabet they take, and
twins that are letters of two alphabets. The
definitions (`langs/<code>/definitions.yaml`) need every concept card,
line for line, in the language's own NSM, and frames to ask both ways.

    python -m nsm.audit            # all languages
    python -m nsm.audit --lang pl
"""

from __future__ import annotations

import argparse
import itertools
import random
import re
import sys
import unicodedata
from collections import Counter

from nsm.core import (arithmetic, calendar, chain, chatfacts, clock, episode, estimate, explain, figure, game,
                      geography, grounded,
                      grid, group, history, logic, meaning, measure, mind, numbers, pebbles,
                      people, predict, program, relation, science, sequence, shape, steps, talk)
from nsm.core import application, names, propername, spelling, symbolic
from nsm.core import access, structured, transfer
from nsm.core import words as word_records
from nsm.core.details import uses
from nsm.core.realize import AFTER_PREPOSITION, COUNTED, SPOTS, Language
from nsm.core.story import DAYS, FAMILY, NEIGHBOUR, RELATIONS, SIZES, WORK, Library

# roles always filled by a person; the rest by a thing or concept. «pair»:
# the two who talk, for a word that agrees with both («juntos»)
PERSON_ROLES = {"agent", "experiencer", "addressee", "recipient", "holder", "other", "near",
                "pair"}
PLACE_ROLES = {"place"}          # filled only by a place concept
# a game children play: its forms come from the grammar's `games`, not a
# noun's cases — «грати в м'яч», «в м'яч» (core/group.py)
GAME_ROLES = {"game", "game2"}
# what one learns to do: the grammar's `skills`, «навчила його читати»
SKILL_ROLES = {"skill"}
# a pet's name: the grammar's `pet_names`, «Вусик», «Вусику!» (pack naming)
NAME_ROLES = {"name"}
# a shop's or a workshop's name: the grammar's `org_names`, «Соняшник»,
# «у «Соняшнику»» (pack business)
ORG_ROLES = {"shop"}
# a word that agrees with several children («wyszli», «wyszły»): `group0`…
GROUP = "group"
SLOT = re.compile(r"\{(\w+):(\w+)(?::(\w+))?\}")
VERB = re.compile(r"\{V:(\w+):(\w+)\}")
# cases said only by a pronoun: relative «який» (rel…), clitic «la» (cl…)
PRONOUN_CASES = ("rel", "cl")
# what a talk part of a grammar must have, and the fields a frame fills
TALK = [(act,) for act in talk.ACTS] + [("reported", act) for act in talk.ACTS] + [
    ("mood", mood) for mood in sorted(set(talk.MOODS.values()))] + [
    ("lead",), ("said",), ("asked",), ("group_and",)]
FRAMES = {("prose", "open"): "s", ("prose", "stop"): "s tag", ("prose", "mark"): "s tag",
          ("prose", "more_stop"): "s tag rest", ("prose", "more_mark"): "s tag rest",
          ("quoted", "said"): "text", ("quoted", "asked"): "text",
          ("and",): "s", ("and_clause",): "s", ("reported", "told"): "told",
          ("group_lead",): "names"}


def name_forms(lang: Language, kind: str, used, everyone: bool = True) -> list[str]:
    """The first PEOPLE names alternate a man's and a woman's, as records
    take a gender by the index; every name a record type can draw (all
    of them, or the first PEOPLE) has every form its templates take."""
    gaps = []
    for i, entry in enumerate(lang.names if everyone else lang.names[:names.PEOPLE]):
        if i < names.PEOPLE and entry["gender"] != names.gender(i):
            gaps.append(f"{kind} names {entry['name']}: a "
                        f"{'man' if names.gender(i) == 'm' else 'woman'}'s place"
                        " (names alternate by gender)")
        have = names.person(lang, i)
        gaps += [f"{kind} names {entry['name']}: no {form}" for form in sorted(used)
                 if form not in have]
    return gaps


def naming(lang: Language) -> list[str]:
    """What the people of a record are named from (core/names.py): each
    style says only {first}, {surname}, {surname2} and {title}; a title
    of each gender where a style asks for one; a name or surname is one
    word; and train and the held-out names each have enough of each
    gender for a record's people to share no form."""
    gaps = []
    spec = lang.naming
    styles = spec.get("styles", [])
    for style in styles:
        for key in ("first", "later"):
            parts = set(re.findall(r"\{(\w+)\}", style.get(key, "")))
            if not parts or parts - {"first", "surname", "surname2", "title"}:
                gaps.append(f"naming: style «{style.get(key)}» ({key})")
    if any("{title}" in s["first"] + s["later"] for s in styles):
        gaps += [f"naming: no {g} title" for g in "mf" if not spec.get("titles", {}).get(g)]
    words = [*(n["name"] for g in "mf" for n in lang.first_names.get(g, ())),
             *(f[g]["name"] for f in lang.surnames for g in "mf")]
    gaps += [f"naming: «{w}» is not one word" for w in sorted(set(words))
             if not re.fullmatch(r"[^\W\d_]+(?:['’][^\W\d_]+)*", w)]
    # a record of train may name all PEOPLE slots; a probe story, a few
    for which, pool, most in zip(("train", "held-out"), names.pools(lang),
                                 (names.PEOPLE, names.CAST)):
        for g in "mf":
            have = len(pool.first[g]) + len(pool.rare[g])
            if lang.first_names.get(g) and have < most:
                gaps.append(f"naming: {which} has {have} {g} names")
        if lang.surnames and len(pool.families) < most:
            gaps.append(f"naming: {which} has {len(pool.families)} surnames")
    return gaps


def translating(lang: Language) -> list[str]:
    """What records with two languages need (core/translate.py): every
    language named, with `in`, and `into` where a request says it; each
    request with the slots it fills and no other; `latin` written in
    Latin letters; and enough first names this language and each other
    list alike for a record's people (`names.CAST` of each gender)."""
    spec = lang.translate
    gaps = []
    named = spec.get("languages", {})
    requests = {key: spec.get(key, []) for key in ("ask", "after", "say")}
    wanted = {"in"} | ({"into"} if any("{into}" in r for rs in requests.values() for r in rs) else set())
    for code in Language.available():
        gaps += [f"translate: languages: {code} has no `{w}`" for w in sorted(wanted)
                 if w not in named.get(code, {})]
    for key, found in requests.items():
        if not found:
            gaps.append(f"translate: no `{key}` request")
        allowed = {"in", "into", "s"} if key == "say" else {"in", "into"}
        for r in found:
            slots = set(re.findall(r"\{(\w+)\}", r))
            if slots - allowed or not slots & {"in", "into"} or (key == "say") != ("s" in slots):
                gaps.append(f"translate: {key}: «{r}»")
    for key, need, allowed in (("word", {"w"}, {"w", "in", "into"}), ("means", {"w"}, {"w", "in", "of"}),
                               ("which", {"s"}, {"s"})):
        for frame in spec.get(key, []) or [""]:
            slots = set(re.findall(r"\{(\w+)\}", frame))
            if not need <= slots <= allowed or (key != "which" and len(slots) < 2):
                gaps.append(f"translate: {key}: «{frame}»")
    for frame in spec.get("switch", []) or [""]:
        if set(re.findall(r"\{(\w+)\}", frame)) != {"in"}:
            gaps.append(f"translate: switch: «{frame}»")
    for reply in spec.get("agree", []) or ["{}"]:
        if "{" in reply:
            gaps.append(f"translate: agree: «{reply}»")
    for frame in spec.get("answer", []) or [""]:
        if set(re.findall(r"\{(\w+)\}", frame)) != {"q", "in"} or not frame.startswith("{q}"):
            gaps.append(f"translate: answer: «{frame}»")
    gaps += [f"translate: latin: {c} → {v!r}" for c, v in spec.get("latin", {}).items()
             if not re.fullmatch(r"[a-z]*", v)]
    for code in Language.available():
        if code != lang.code:
            pairs = names.same_names(lang, Language.load(code))
            gaps += [f"translate: {len(pairs[g])} {g} names alike in {lang.code} and {code}"
                     for g in "mf" if len(pairs[g]) < names.CAST]
    return gaps


# the kinds of proper-name records every language has; `case` only one that
# declines a name
PROPERNAME_KINDS = ("parts", "family", "address")


def propernaming(lang: Language) -> list[str]:
    """The `propername` section (core/propername.py): each
    kind every language has; a list's two orders, a question for each of
    them and one for each part they say; three frames or more of what is
    done, each said, asked and answered; a role, a style and a greeting
    of each register; and records of each kind that fill every slot."""
    gaps = [f"propername: no {kind}" for kind in PROPERNAME_KINDS if kind not in lang.propername]
    if gaps:
        return gaps
    parts = lang.propername["parts"]
    said = {p for order in parts["orders"] for p in re.findall(r"\{(\w+)\}", order)}
    if len(parts["orders"]) != 2 or len(parts.get("swap", ())) != 2:
        gaps.append("propername parts: not two orders, each asked for")
    gaps += [f"propername parts: asks of {key}, which no order says"
             for key in parts["asks"] if key != "gender" and key not in said]
    gaps += [f"propername parts: no question of {key}" for key in said - set(parts["asks"])]
    if "gender" in parts["asks"] and set(parts.get("genders", ())) != {"m", "f"}:
        gaps.append("propername parts: no answer of a gender")
    case = lang.propername.get("case")
    if case and (len(case["frames"]) < propername.FRAMES
                 or any(len(f) != 3 for f in case["frames"].values())):
        gaps.append("propername case: fewer frames than a record says, or one not said, asked and answered")
    address = lang.propername["address"]
    for key in ("roles", "styles", "greet"):
        gaps += [f"propername address: no {key} {role}" for role in propername.ROLES
                 if role not in address.get(key, {})]
    gaps += [f"propername address: no {role} role for {g}" for role in address.get("roles", {})
             for g in "mf" if g not in address["roles"][role]]
    if gaps:
        return gaps
    for kind in propername.kinds(lang):
        for i in range(16):
            try:
                text = propername.render(lang, propername.draw(lang, kind, i))
            except (KeyError, IndexError, ValueError) as missing:
                gaps.append(f"propername {kind}: no {missing}")
                break
            if "{" in text or "}" in text:
                gaps.append(f"propername {kind}: an unfilled slot — «{text}»")
                break
    return gaps


def _texts(lang: Language) -> list[str]:
    """Every template, question and answer, all a talk says, and how
    a story's sentences are put together (`compose`): all of them fill
    slots."""
    found = [*lang.templates.values(), *lang.questions.values(), *lang.answers.values(),
             *(v for op, v in lang.arithmetic.items() if op in arithmetic.OPERATIONS)]
    return ([v for f in found for v in ([f] if isinstance(f, str) else f)] + _leaves(lang.talk)
            + _leaves(lang.compose.get("more", {})) + _leaves(lang.compose.get("reported", {})))


def _leaves(found) -> list[str]:
    """The strings of a table, at any depth."""
    if isinstance(found, dict):
        return [s for v in found.values() for s in _leaves(v)]
    if isinstance(found, list):
        return [s for v in found for s in _leaves(v)]
    return [found] if isinstance(found, str) else []


def _told(lang: Language, preds: frozenset[str] = talk.TOLD) -> list[str]:
    """What a teller tells a cause by: `told_<pred>` where there is one,
    else the template a story says it with."""
    names = [n for pred in sorted(preds)
             for n in ([f"told_{pred}"] if f"told_{pred}" in lang.templates else
                       [pred, *(f"{pred}_{rel}" for rel in RELATIONS)])]
    return [v for n in names if n in lang.templates for v in _leaves(lang.templates[n])]


def needs(lang: Language) -> tuple[set[str], set[str], set[str], dict[str, set[str]], set[str]]:
    """What templates ask for: cases for persons, for things, for counted
    things, verb genders.

    Requirements come from roles, not "everything for everyone": a verb's
    subject is either a person (masculine and feminine) or a thing (the
    gender of the concept in this language), and we ask for nothing more.
    """
    person_cases, thing_cases, place_cases, counted_cases = set(), set(), set(), set()
    thing_genders = {word["gender"] for words in lang.nouns.values()
                     for word in words}
    verbs: dict[str, set[str]] = {}
    for template in _texts(lang):
        for role, case, mod in SLOT.findall(template):
            if (role in ("V", "A") or case.startswith(PRONOUN_CASES) or case in SPOTS
                    or mod == "pron" or role in GAME_ROLES | SKILL_ROLES | NAME_ROLES | ORG_ROLES):
                continue                                # see check, spatial, pronouns, games
            if mod == "adj":            # the adjective alone: its declension (`adjectives`)
                continue
            if mod in COUNTED:          # «дві груші»: the number picks the form
                counted_cases |= {case} | ({f for f in lang.counted.values() if f}
                                           if mod != "kind" else set())
                continue
            if role in PERSON_ROLES:
                person_cases.add(case)
            else:               # a noun after a preposition: its plain case
                (place_cases if role in PLACE_ROLES else thing_cases).add(
                    AFTER_PREPOSITION.get(case, case))
        for key, role in VERB.findall(template):
            genders = {"m", "f"} if role in PERSON_ROLES else thing_genders
            verbs.setdefault(key, set()).update(genders)
    person_cases.add(lang.answers.get("at_case", "nom"))
    return person_cases, thing_cases, place_cases, verbs, counted_cases


def counting(lang: Language, countable: list[str], counted_cases: set[str]) -> list[str]:
    """Counted slots need plural forms of the countable objects, numerals
    1–10 in every gender they have, and gender words (`agree`) likewise."""
    if not counted_cases:
        return []
    gaps = []
    for o in countable:
        word = lang.objects.get(o, {})
        missing = sorted(c for c in counted_cases if c not in word and c != "nom")
        if missing:
            gaps.append(f"word {word.get('nom', o)} (countable): missing {', '.join(missing)}")
    genders = {lang.objects[o]["gender"] for o in countable if o in lang.objects}
    for n in map(str, range(1, 11)):
        numeral = lang.numerals.get(n)
        tables = ([] if numeral is None or isinstance(numeral, str) else
                  [t for t in numeral.values() if isinstance(t, dict)] or [numeral])
        if numeral is None:
            gaps.append(f"numeral {n}: missing")
        for table in tables:
            if absent := sorted(genders - set(table)):
                gaps.append(f"numeral {n}: missing genders {', '.join(absent)}")
    return gaps


def _carriers(lang: Language, library: Library) -> set[str]:
    """Genders of the things a count or a trait is about: anything
    countable (it also has a size), anything with colours."""
    carriers = set(library.colors) | set(library.objects.get("countable", []))
    return {lang.objects[o]["gender"] for o in carriers if o in lang.objects}


def agreement(lang: Language, library: Library) -> list[str]:
    """Gender words (`agree`: «Скільки», «Який», «більша») need every
    gender of the things they are said about, and of a man and a woman
    where they are said about a person: «радий», «рада»."""
    things = _carriers(lang, library)
    roles: dict[str, set[str]] = {}
    for template in _texts(lang):
        for key, role in re.findall(r"\{A:(\w+):(\w+)\}", template):
            roles.setdefault(key, set()).add(role)
    return [f"agree {key}: missing genders {', '.join(absent)}" for key in sorted(roles)
            if (absent := sorted(set().union(*({"m", "f"} if r in PERSON_ROLES | {GROUP}
                                                else things
                                                for r in roles[key]))
                                 - set(lang.agree.get(key, {}))))]


def adjectives(lang: Language, library: Library, thing_cases: set[str]) -> list[str]:
    """Every trait has a word, and its declension an ending for each
    gender of the things that carry it, in each case a thing is said in
    or an `adj` slot asks for: «червону книжку» needs the feminine
    accusative."""
    cases = thing_cases | {case for template in _texts(lang)
                           for _, case, mod in SLOT.findall(template) if mod == "adj"}
    genders = _carriers(lang, library)
    values = {*SIZES, *(c for colors in library.colors.values() for c in colors)}
    gaps = set()
    for value in sorted(values):
        word = lang.properties.get(value)
        table = word and lang.declension.get(word["type"])
        if not table:
            gaps.add(f"property {value}: " + ("no declension " + word["type"] if word
                                              else "no word"))
            continue
        for gender in sorted(genders):
            if missing := sorted(cases - set(table.get(gender, {}))):
                gaps.add(f"declension {word['type']} ({gender}): missing {', '.join(missing)}")
    return sorted(gaps)


def links(lang: Language, library: Library) -> list[str]:
    """Every link an action, an entailment or a scenario line carries has
    its frame: without `link_morning` the text would lose «Вранці» and
    "when" would ask about a time the text never said. Every part of the
    day has its answer to «when»: «Наступного ранку»."""
    used = {a.link for a in library.actions.values()}
    used |= {e.link for a in library.actions.values() for e in a.entails}
    for scenario in library.scenarios.values():
        for line in (*scenario.steps, *scenario.opening):
            link = line.get("link", "")
            used |= set(link) if isinstance(link, list) else {link}
    return [f"link {link}: no frame link_{link}" for link in sorted(used - {""})
            if f"link_{link}" not in lang.templates] + [
        f"answer {day}: missing (a «when» answer)" for day in DAYS if day not in lang.answers]


def spatial(lang: Language, library: Library) -> list[str]:
    """A spot slot needs its frame for every relation («в {loc}», «під
    {ins}»), and every object that affords the relation needs the case
    the frame names: «під ліжком» needs the instrumental of «ліжко»."""
    frames = {case for template in _texts(lang)
              for _, case, _ in SLOT.findall(template) if case in SPOTS}
    gaps = []
    for frame in sorted(frames):
        for rel in RELATIONS:
            pattern = lang.spots.get(frame, {}).get(rel)
            if pattern is None:
                gaps.append(f"spot {frame}: missing {rel}")
                continue
            case = re.search(r"\{(\w+)\}", pattern).group(1)
            for o in library.objects.get(rel, []):
                word = lang.objects.get(o, {})
                if case != "nom" and case not in word:
                    gaps.append(f"word {word.get('nom', o)} ({rel}): missing {case}")
    return gaps


def unlisted(lang: Language) -> list[str]:
    """Roles a template uses a verb with that `combines` does not mention.

    A molecule's metadata must be true to its usage, or it goes stale
    silently: `say` with the role `other` came along with «чув, що
    сказала Оля», and no other check would have noticed.
    """
    gaps = set()
    for template in [*_leaves(lang.templates), *_leaves(lang.talk),
                     *_leaves(lang.compose.get("reported", {}))]:
        for key, role in VERB.findall(template):
            listed = {pair.partition(":")[0].strip()
                      for pair in lang.combines.get(key, "").split(",")}
            if role not in listed:
                gaps.add(f"{key} is used with role «{role}», "
                         "but combines does not list it")
    return sorted(gaps)


def asking(lang: Language, verbs: dict[str, set[str]]) -> list[str]:
    """A question in English order needs the verb's auxiliary, or a base
    form for «did»: «Why did Andrew hide it?» needs `base: hide`."""
    if lang.ask.get("order") != "auxiliary":
        return []
    gaps = []
    for key in sorted(k for k in verbs if k in lang.verbs):
        forms = lang.verbs[key]
        said = [f for tense, slot in forms.items() if tense != "base"
                for f in (slot.values() if isinstance(slot, dict) else [slot])]
        if "base" not in forms and any(f.split()[0] not in lang.ask["auxiliaries"]
                                       for f in said if f != "-"):
            gaps.append(f"verb {key}: missing base (a question takes «{lang.ask['do']['past']}»)")
    return gaps


def flashbacks(lang: Language, library: Library) -> list[str]:
    """A step told after what followed it («Before that he had put it…»)
    takes the pluperfect where the language has one: then every verb such
    a step says needs its `plup` form, or one flashback would read as the
    next event."""
    if not any("plup" in forms for forms in lang.verbs.values()):
        return []
    said = {library.actions[step["action"]].say
            for scenario in library.scenarios.values() for step in scenario.steps
            if step.get("link") == "before" and step["action"] in library.actions}
    keys = {key for pred in said for name, found in lang.templates.items()
            if name in {pred, *(f"{pred}_{rel}" for rel in RELATIONS)}
            for template in ([found] if isinstance(found, str) else found)
            for key in re.findall(r"\{V:(\w+)", template)}
    return [f"verb {key}: missing plup (a step told as what happened before)"
            for key in sorted(keys) if key in lang.verbs and "plup" not in lang.verbs[key]]


def paired(lang: Language) -> list[str]:
    """A relative clause stands for its main one variant by variant
    (`Language._main_of`): «книжка, яку дуже хотіла почитати Оля» is
    asked about as «Оля дуже хотіла почитати книжку». Two lists of
    different lengths pair nothing, and every one falls back to the
    first variant, silently. A want that says what for
    (`want_thing_<use>`, core/details.py) needs its relative clause
    too, or a want of a thing just named loses it: «…книжка. Оля дуже
    хотіла почитати її» where «…книжка, яку…» would do."""
    templates = lang.templates
    gaps = [f"template rel_{key}: {len(rel)} variants, {key} has {len(templates[key])}"
            for key, rel in ((k[4:], v) for k, v in templates.items() if k.startswith("rel_"))
            if isinstance(rel, list) and isinstance(templates.get(key), list)
            and len(rel) != len(templates[key])]
    gaps += [f"template rel_{key}: missing, as {pred} and rel_{pred} are there"
             for pred in templates if f"rel_{pred}" in templates
             for use in sorted(set(uses().values())) if (key := f"{pred}_{use}") in templates
             and f"rel_{key}" not in templates]
    return gaps


def pronouns(lang: Language) -> list[str]:
    """A slot of a story may become a pronoun once its person or thing
    is known («розсердилася на неї»), a `pron` slot always is («як у
    нього справи»), and reported speech says the teller by one («що
    Петро не дав йому груші»): the pronoun table needs the case, for a
    man and a woman or for every gender of the things. A table that is
    not there falls back to another case, silently: «на її»."""
    things = {word["gender"] for words in lang.nouns.values() for word in words}
    wanted: dict[str, set[str]] = {}
    for template in _leaves(lang.templates):
        for role, case, mod in SLOT.findall(template):
            if (role in ("V", "A") or role in PLACE_ROLES or mod in ("full", "cap", "pron")
                    or mod in COUNTED or case.startswith(PRONOUN_CASES) or case in SPOTS
                    or role in GAME_ROLES | SKILL_ROLES | NAME_ROLES | ORG_ROLES):
                continue
            wanted.setdefault(case, set()).update({"m", "f"} if role in PERSON_ROLES
                                                  else things)
    for template in _texts(lang):
        for role, case, mod in SLOT.findall(template):
            if mod == "pron" and not case.startswith(PRONOUN_CASES):
                wanted.setdefault(case, set()).update({"m", "f"} if role in PERSON_ROLES
                                                      else things)
    for template in _told(lang):
        for role, case, mod in SLOT.findall(template):
            if (role in PERSON_ROLES and mod != "pron" and not case.startswith(PRONOUN_CASES)
                    and not (case == "nom" and lang.prodrop)):
                wanted.setdefault(case, set()).update({"m", "f"})
    gaps = []
    for case, genders in sorted(wanted.items()):
        table = lang.pronouns.get("subj" if case == "nom" else case)
        if table is None:
            gaps.append(f"pronoun {case}: missing")
        elif absent := sorted(genders - set(table)):
            gaps.append(f"pronoun {case}: missing genders {', '.join(absent)}")
    return gaps


def talking(lang: Language) -> list[str]:
    """A talk needs words for every act in it, said and reported, and the
    frames of each layout with the fields they fill. The one who tells a
    cause says it in the first person: the `persons` table needs every
    case the teller may stand in, and a verb the teller says needs the
    form of its own for «я» where the language has one (`past1`:
    «szukałem»), and the tense reported speech puts it in ("had looked").
    One who says sorry tells the wrong to the one it was done to: the
    `persons` table needs «ти» in every case that one stands in («Я не
    дав тобі груші»)."""
    gaps = []
    for path in [*TALK, *FRAMES]:
        found = lang.talk
        for key in path:
            found = found.get(key) if isinstance(found, dict) else None
        if found is None:
            gaps.append(f"talk {'.'.join(path)}: missing")
            continue
        for field in FRAMES.get(path, "").split():
            gaps += [f"talk {'.'.join(path)}: «{v}» does not say {{{field}}}"
                     for v in _leaves(found) if f"{{{field}}}" not in v]
    if "and_comma" in lang.talk and "{s}" not in lang.talk["and_comma"]:
        gaps.append("talk and_comma: does not say {s}")
    first = lang.persons.get("1", {})
    own = any("past1" in forms for forms in lang.verbs.values())
    reported = lang.talk.get("reported_tense")
    second = lang.persons.get("2", {})
    for template in _told(lang, talk.WRONGS):
        for role, case, mod in SLOT.findall(template):
            if role in PERSON_ROLES and role != "agent" and mod != "pron" and case not in second:
                gaps.append(f"persons 2: missing {case} (the wronged as {role}: «{template}»)")
    for template in _told(lang):
        for role, case, mod in SLOT.findall(template):
            if role in PERSON_ROLES and mod != "pron" and case not in first:
                gaps.append(f"persons 1: missing {case} (the teller as {role}: «{template}»)")
        for key, role in VERB.findall(template):
            forms = lang.verbs.get(key, {})
            for tense in (["past1"] if own and role in PERSON_ROLES else []) + (
                    [reported] if reported else []):
                slot = forms.get(tense)
                if slot is None:
                    gaps.append(f"verb {key}: missing {tense} (a cause told in a talk)")
                elif isinstance(slot, dict) and (absent := {"m", "f"} - set(slot)):
                    gaps.append(f"verb {key} ({tense}): missing genders "
                                f"{', '.join(sorted(absent))}")
    return sorted(set(gaps))


def games(lang: Language) -> list[str]:
    """Every game children choose has every form a slot asks for:
    `{game:inf}` «грати в м'яч», `{game2:bare}` «у хованки»."""
    forms = {form for template in _texts(lang)
             for role, form, _ in SLOT.findall(template) if role in GAME_ROLES}
    return [f"game {game}: missing {', '.join(absent)}" for game in group.GAMES
            if (absent := sorted(forms - set(lang.games.get(game, {}))))]


def skills(lang: Language, library: Library) -> list[str]:
    """Every skill of the world has every form a slot asks for:
    `{skill:inf}` «читати»."""
    forms = {form or "inf" for template in _texts(lang)
             for role, form, _ in SLOT.findall(template) if role in SKILL_ROLES}
    return [f"skill {skill}: missing {', '.join(absent)}"
            for skill in library.objects.get("skill", [])
            if (absent := sorted(forms - set(lang.skills.get(skill, {}))))]


def pet_names(lang: Language, library: Library) -> list[str]:
    """Every pet's name of the world has every form a slot asks for:
    `{name:nom}` «Вусик», `{name:voc}` «Вусику!»."""
    forms = {form or "nom" for template in _texts(lang)
             for role, form, _ in SLOT.findall(template) if role in NAME_ROLES}
    return [f"pet name {name}: missing {', '.join(absent)}"
            for name in library.objects.get("name", [])
            if (absent := sorted(forms - set(lang.pet_names.get(name, {}))))]


def org_names(lang: Language, library: Library) -> list[str]:
    """Every shop's name of the world has every form a slot asks for:
    `{shop:nom}` «Соняшник», `{shop:loc}` «у «Соняшнику»»."""
    forms = {form or "nom" for template in _texts(lang)
             for role, form, _ in SLOT.findall(template) if role in ORG_ROLES}
    return [f"organization name {name}: missing {', '.join(absent)}"
            for name in library.objects.get("org", [])
            if (absent := sorted(forms - set(lang.org_names.get(name, {}))))]


def _written(lang: Language) -> list[str]:
    """The same in digits: a sign of each operation written with one,
    questions that write the expression, a wording of each other
    operation with its numbers, a wording for each time a sum is seen
    again, and what the steps give, with its number."""
    g = lang.arithmetic.get("digits")
    if not g:
        return ["arithmetic digits: missing"]

    def variants(found) -> list[str]:
        return [found] if isinstance(found, str) else list(found or [])

    gaps = [f"arithmetic digits {op}: no sign" for op in sorted(arithmetic.SIGNED)
            if not g.get("signs", {}).get(op)]
    gaps += [f"arithmetic digits ask: «{v}» does not write {{expr}}" for v in variants(g.get("ask"))
             if "{expr}" not in v] or ([] if g.get("ask") else ["arithmetic digits ask: missing"])
    for op in (op for op in arithmetic.DIGITS if op not in arithmetic.SIGNED):
        one = op in arithmetic.ONE_NUMBER
        if not variants(g.get(op)):
            gaps.append(f"arithmetic digits {op}: missing")
        gaps += [f"arithmetic digits {op}: «{v}» does not say {'{a} alone' if one else 'both numbers'}"
                 for v in variants(g.get(op)) if "{a}" not in v or ("{b}" in v) == one]
    if len(arithmetic.asks(lang)) < arithmetic.ASKS:
        gaps.append(f"arithmetic digits ask and typed: fewer than {arithmetic.ASKS} wordings")
    gaps += [f"arithmetic digits typed: «{v}» does not write {{expr}}" for v in variants(g.get("typed"))
             if "{expr}" not in v]
    gaps += [f"arithmetic typed {op}: «{v}» does not say both numbers"
             for op, found in lang.arithmetic.get("typed", {}).items() for v in variants(found)
             if "{a}" not in v or "{b}" not in v or op not in arithmetic.SIGNED]
    gaps += [f"arithmetic digits so: «{v}» does not say {{n}}" for v in variants(g.get("so"))
             if "{n}" not in v]
    return gaps + ([] if variants(g.get("so")) else ["arithmetic digits so: missing"])


def sums(lang: Language) -> list[str]:
    """Every operation, and every template of it says its numbers: both,
    or {a} alone for a half, a quarter, even or odd; every number to a
    hundred can be said, each in words of its own; even and odd have
    their answers."""
    gaps = [f"arithmetic {op}: missing" for op in arithmetic.OPERATIONS
            if op not in lang.arithmetic]
    for op in (op for op in arithmetic.OPERATIONS if op in lang.arithmetic):
        one = op in arithmetic.ONE_NUMBER
        for template in {*arithmetic.templates(lang, op), *arithmetic.templates(lang, op, True)}:
            if "{a}" not in template or ("{b}" in template) == one:
                gaps.append(f"arithmetic {op}: «{template}» does not say "
                            f"{'{a} alone' if one else 'both numbers'}")
    # «ochenta y seis y diez»: «y» joins a compound, so two numbers past
    # ten cannot be joined by it — the sum reads as one number
    joiner = lang.arithmetic.get("words", {}).get("compound", "").partition(
        "{tens}")[2].partition("{units}")[0].strip()
    for op in (op for op in arithmetic.OPERATIONS
               if op in lang.arithmetic and op not in arithmetic.COUNTED):
        for template in arithmetic.templates(lang, op, True):
            between = template.partition("{a}")[2].partition("{b}")[0].strip()
            if joiner and between == joiner:
                gaps.append(f"arithmetic {op}: «{template}» joins two numbers by «{joiner}», "
                            f"as a compound: say it otherwise in `past_ten`")
    said = {}
    for n in range(1, arithmetic.BIG + 1):
        try:
            said.setdefault(arithmetic.number(lang, n), []).append(n)
        except KeyError as e:
            gaps.append(f"arithmetic: {n} cannot be said, missing {e}")
    gaps += [f"arithmetic: {' and '.join(map(str, ns))} are both «{words}»"
             for words, ns in said.items() if len(ns) > 1]
    gaps += _written(lang)
    # «Парне.» answers «… парне чи непарне число?»: the question offers it
    answers = lang.arithmetic.get("parity_answers", {})
    offered = ({w.lower() for t in arithmetic.templates(lang, "parity")
                for w in re.findall(r"\w+", t)} if "parity" in lang.arithmetic else set())
    return gaps + [f"arithmetic parity: missing the answer {key}" if key not in answers
                   else f"arithmetic parity: the answer «{answers[key]}» is not offered"
                   for key in ("even", "odd")
                   if key not in answers or answers[key].lower() not in offered]


CLOCK_SLOTS = {"later": {"now", "n"}, "earlier": {"now", "n"},
               "half_later": {"now", "half_hour"}, "between": {"a", "b"}}


def clocks(lang: Language) -> list[str]:
    """Every clock question can be said and says its slots; twelve hours
    in each case, each case form of an hour starting as its nominative
    does («третя», «третю», «третьої») and no two hours alike; times and
    hours of a question each said once."""
    table = lang.clock.get("hours", {})
    gaps = [f"clock {op}: missing" for op in clock.OPERATIONS if op not in lang.clock]
    gaps += [f"clock {op}: «{lang.clock[op]}» does not say {', '.join(sorted(want - said))}"
             for op, want in CLOCK_SLOTS.items() if op in lang.clock
             if not want <= (said := set(re.findall(r"\{(\w+)", lang.clock[op])))]
    for case, words in table.items():
        if len(words) != clock.DIAL:
            gaps.append(f"clock hours {case}: {len(words)} words, not {clock.DIAL}")
        elif len(set(words)) != clock.DIAL:
            gaps.append(f"clock hours {case}: two hours alike")
        elif case != "nom" and "nom" in table:
            gaps += [f"clock hours {case}: «{w}» is not a form of «{n}»"
                     for w, n in zip(words, table["nom"]) if w[:3] != n[:3]]
    try:
        records = clock.records(lang)
    except (KeyError, IndexError) as e:
        return gaps + [f"clock: a question cannot be said: {e!r}"]
    times = {clock.time(lang, clock.Time(h, half), case) for case in table
             for h in range(1, clock.DIAL + 1) for half in (False, True)}
    return gaps + [f"clock: «{text}» is said twice" for text, n in
                   Counter(t for _, t in records).items() if n > 1] + (
        [] if len(times) >= 2 * clock.DIAL else ["clock: two times alike"])


WORD_SLOTS = {"first_letter": {"word"}, "last_letter": {"word"}, "letters": {"word"},
              "kind": {"word"}, "many": {"one", "n"}, "sentence_words": {"sentence"},
              "is_question": {"sentence"}, "after": {"letter"}, "before": {"letter"},
              "vowel": {"letter"}, "vowels_in": {"word"}, "spell": {"word"},
              "spelled": {"letters"}, "sooner": {"a", "b"},
              "for_what": {"word"}, "called": {"what", "for"},
              "fit": {"clue", "0", "1", "2", "3"}}
VERBS_ASKED = 5           # verbs with `inf`, at least: «thing or action» needs both
NAMED_FOR = 5             # names that say what a thing is for, at least


def wordings(lang: Language) -> list[str]:
    """Every word question exists and says its slots; the question about
    a thing or an action offers both answers; enough verbs have an `inf`,
    each one word."""
    said = lang.words
    gaps = [f"words {op}: missing" for op in word_records.OPERATIONS if op not in said]
    gaps += [f"words {op}: «{said[op]}» does not say {', '.join(sorted(want - got))}"
             for op, want in WORD_SLOTS.items() if op in said
             if not want <= (got := set(re.findall(r"\{(\w+)", said[op])))]
    kinds = said.get("kinds", {})
    gaps += [f"words kinds: missing {key}" for key in ("thing", "action") if key not in kinds]
    gaps += [f"words kinds: «{kinds[key]}» is not offered in «{said['kind']}»"
             for key in ("thing", "action") if key in kinds and "kind" in said
             and kinds[key].split()[-1].lower() not in said["kind"].lower()]
    gaps += alphabet(said)
    clues = said.get("clues", {})
    terms = [key for group in word_records.choices() for key in group]
    cards = word_records.headwords(lang)
    gaps += [f"words fit: missing clue or headword for {key}" for key in terms
             if not clues.get(key) or key not in cards]
    if len(set(terms)) != len(terms) or any(len(group) != 4 for group in word_records.choices()):
        gaps.append("words fit: expected groups of four distinct headwords")
    for bank in word_records.choices():
        if len({cards.get(k) for k in bank}) != len(bank):
            gaps.append(f"words fit: ambiguous alternatives {bank}")
    if len(set(clues.values())) != len(clues) or set(clues) - set(terms):
        gaps.append("words fit: duplicate or unused clue")
    infs = [forms["inf"] for forms in lang.verbs.values() if "inf" in forms]
    gaps += [f"verb inf «{inf}»: not one word" for inf in infs
             if not word_records.ONE_WORD.fullmatch(inf)]
    if len(infs) < VERBS_ASKED:
        gaps.append(f"words: {len(infs)} verbs with `inf`, fewer than {VERBS_ASKED}")
    return gaps + named_for(said.get("named_for", []))


# what each spelling question and answer must say
SPELLING_SLOTS = {"spell": {"what", "word"}, "join": {"what", "letters"},
                  "first": {"what", "word"}, "first_is": {"letter"},
                  "last": {"what", "word"}, "last_is": {"letter"},
                  "nth": {"nth", "what", "word"}, "nth_is": {"nth", "letter"},
                  "length": {"what", "word"}, "count": {"letter", "what", "word"},
                  "upper": {"what", "word"}, "lower": {"what", "word"}, "capital": {"what", "word"},
                  "twin": {"a", "b", "letter"}, "twin_is": {"b", "letter"}}
# where the language marks letters (`plain`)
MARKED_SLOTS = {"marked": {"what", "word"}, "item": {"letter"}, "strip": {"what", "word"}}
# where it asks whether a word is in ASCII (`ascii`)
ASCII_SLOTS = {"ascii": {"what", "word"}, "ascii_no": {"nth", "letter"}}
PLACES = 10               # places a spelling record can ask about, at least


def instructing(lang: Language) -> list[str]:
    """The `instruct` section (core/instruct.py) has every wording the
    English one has, each with the slots it fills: a key missing, or a
    wording that leaves out or adds a slot, is a turn the language cannot
    ask or the validator cannot read."""
    if not lang.instruct:
        return ["instruct: missing"]
    model = Language.load("en").instruct

    def walk(mine, theirs, at: str) -> list[str]:
        if isinstance(theirs, dict):
            if not isinstance(mine, dict):
                return [f"instruct {at}: not a section"]
            return [g for k in theirs for g in (walk(mine[k], theirs[k], f"{at}.{k}") if k in mine
                                               else [f"instruct {at}.{k}: missing"])]
        if at.endswith(".nth"):
            return [] if len(mine) >= len(theirs) else [f"instruct {at}: fewer places than English"]
        mine_list = mine if isinstance(mine, list) else [mine]
        their_list = theirs if isinstance(theirs, list) else [theirs]
        if at.endswith("text.keep"):
            return ([] if len(mine_list) == len(their_list) else [f"instruct {at}: not one list per count"])
        want = {frozenset(re.findall(r"\{(\w+)\}", str(t))) for t in their_list}
        return [f"instruct {at}: «{t}» fills other slots than English"
                for t in mine_list if frozenset(re.findall(r"\{(\w+)\}", str(t))) not in want]

    return walk(lang.instruct, model, "")


def applications(lang: Language) -> list[str]:
    """Every role can be asked about and read back unambiguously."""
    roles = [role for family in application.families() for role in family["roles"]]
    gaps = [f"application: repeated role {role}" for role, n in Counter(roles).items() if n > 1]
    gaps += [f"application: unexpected role {role}" for role in set(lang.application) - set(roles)]
    seen = set()
    for role in roles:
        row = lang.application.get(role, {})
        ask, scenes = row.get("ask", ""), row.get("scenes", [])
        if not ask.endswith("?") or len(scenes) != 2:
            gaps.append(f"application: {role} needs a question and two scenes")
        for line in (ask, *scenes):
            if not line.strip() or "\n" in line or line in seen:
                gaps.append(f"application: missing or ambiguous wording for {role}: «{line}»")
            seen.add(line)
    labels = word_records.headwords(lang)
    for source in ("clues", "practice", "unseen"):
        groups = application.groups(source)
        if set(lang.words[source]) != {k for group in groups for k in group}:
            gaps.append(f"application: incomplete or unused {source}")
        for bank in groups:
            if len({labels.get(k) for k in bank}) != len(bank):
                gaps.append(f"application: ambiguous headwords in {bank}")
        for key, line in lang.words[source].items():
            if not line.strip() or "\n" in line or line in seen:
                gaps.append(f"application: missing or reused passage {source}:{key}")
            seen.add(line)
    return gaps


def spellings(lang: Language) -> list[str]:
    """Every spelling question and answer exists and says its slots; each
    `{name:form}` it takes is in its table: `what` for every kind of word,
    `ordinals` (as many forms in each case, PLACES at least), `scripts`
    for both alphabets; each twin is a letter of the alphabet and its
    twin none, no twin twice; each marked letter of `plain` the
    alphabet's, and the letter without its mark one of ASCII."""
    table = lang.spelling
    if not table:
        return ["spelling: missing"]
    slots = (SPELLING_SLOTS | (MARKED_SLOTS if table.get("plain") else {})
             | (ASCII_SLOTS if "ascii" in table else {}))
    gaps = [f"spelling {key}: missing" for key in slots if key not in table]
    gaps += [f"spelling {key}: «{table[key]}» does not say {', '.join(sorted(want - got))}"
             for key, want in slots.items() if key in table
             if not want <= (got := set(re.findall(r"\{(\w+)", table[key])))]
    if table.get("plain"):
        gaps += [f"spelling {key}: missing" for key in ("and", "none") if key not in table]
    places = table.get("ordinals", {})
    sizes = {len(forms) for forms in places.values()}
    if len(sizes) != 1 or min(sizes) < PLACES:
        gaps.append(f"spelling ordinals: not {PLACES} or more in every case")
    kinds = table.get("what", {})
    gaps += [f"spelling what: missing {kind}" for kind in spelling.WHATS if kind not in kinds]
    scripts = table.get("scripts", {})
    gaps += [f"spelling scripts: missing {s}" for s in ("own", "other") if s not in scripts]
    for key in slots:
        for name, form in spelling.SLOT.findall(str(table.get(key, ""))):
            forms = ([kinds.get(k, {}) for k in spelling.WHATS] if name == "what"
                     else [places] if name == "nth" else [scripts.get(s, {}) for s in ("own", "other")])
            if any(form not in f for f in forms):
                gaps.append(f"spelling {key}: no form «{form}» of {name}")
    said = lang.words
    abc = said.get("alphabet", "")
    twins = table.get("twins", {})
    gaps += [f"spelling twins: «{a}» is no letter of the alphabet" for a in twins
             if a.lower() not in abc]
    gaps += [f"spelling twins: «{b}», the twin of «{a}», is a letter of the alphabet"
             for a, b in twins.items() if b.lower() in abc or len(b) != 1]
    gaps += [f"spelling twins: «{b}» twice" for b, n in Counter(twins.values()).items() if n > 1]
    gaps += [f"spelling plain: «{a}» is no letter of the alphabet" for a in table.get("plain", {})
             if said.get("same", {}).get(a, a) not in abc]
    gaps += [f"spelling plain: «{b}» is no ASCII letter" for b in table.get("plain", {}).values()
             if not (b.isascii() and b.isalpha())]
    return gaps


def symbolics(lang: Language) -> list[str]:
    """Every symbolic kind has its clauses, every intent its frames, a
    kind told a move a turn its later questions, and every template
    formats with the slots a record fills (the canonical data a question
    prints: a sequence, an expression, n=/target=/ins=/k=/pos=/moves=);
    no clause is left of a kind that is gone."""
    table = lang.symbolic
    if not table:
        return ["symbolic: missing"]
    asks, clauses = table.get("asks", {}), table.get("clauses", {})
    turns = table.get("turns", {})
    dummy = symbolic.fields_of(symbolic.Record("copy_digits", seq=(1, 2), moves=(1,)))
    gaps = [f"symbolic {kind}: clauses of no kind" for kind in clauses if kind not in symbolic.KINDS]
    gaps += symbolic_words(lang)
    for kind, spec in symbolic.KINDS.items():
        if spec.sibling:
            continue
        if kind not in clauses:
            gaps.append(f"symbolic {kind}: missing clauses")
        if spec.intent not in asks:
            gaps.append(f"symbolic {kind}: missing intent «{spec.intent}»")
        if spec.turns and not turns.get(kind):
            gaps.append(f"symbolic {kind}: missing turns")
        for tmpl in clauses.get(kind, []) + turns.get(kind, []):
            try:
                tmpl.format(**dummy)
            except (KeyError, IndexError) as e:
                gaps.append(f"symbolic {kind}: «{tmpl}» does not fill: {e}")
    for intent, frames in asks.items():
        for frame in frames:
            if "{data}" not in frame:
                gaps.append(f"symbolic ask {intent}: «{frame}» says no data")
    return gaps


def number_words(lang: Language) -> list[str]:
    """Every word a number to 999 999 needs (core/number_words.py): zero,
    the hundreds, a thousand by count and alone, and in each case the
    language declines its numerals in, every number from 0 to 19, the
    tens and the hundreds."""
    w = lang.arithmetic.get("words", {})
    gaps = [f"number words: missing {key}" for key in ("zero", "hundreds", "hundred", "thousand")
            if key not in w]
    gaps += [f"number words: no hundreds {n}" for n in range(100, 1000, 100)
             if str(n) not in w.get("hundreds", {})]
    thousand = w.get("thousand", {})
    gaps += [f"number words: thousand without {key}" for key in ("forms", "lone", "said", "rest")
             if key not in thousand]
    if "other" not in thousand.get("forms", {}):
        gaps.append("number words: thousand has no form for any other count")
    needed = [*range(0, 20), *range(20, 100, 10), *range(100, 1000, 100)]
    for case, forms in w.get("cases", {}).items():
        if "numbers" in forms:          # else the numbers are the nominative's
            gaps += [f"number words {case}: no {n}" for n in needed if str(n) not in forms["numbers"]]
        if not {"forms", "lone"} <= set(forms.get("thousand", {})):
            gaps.append(f"number words {case}: no thousand")
    return gaps


def symbolic_words(lang: Language) -> list[str]:
    """The symbolic kinds in words (core/symbolic/words.py): the number
    words, the sentence that asks for digits, the joints, the answers;
    each kind's questions in words, and in digits where it is asked so;
    every template's slots the ones its kind fills, every case named one
    the language declines (or none at all)."""
    from nsm.core.symbolic import words
    table = lang.symbolic.get("words")
    if not table:
        return ["symbolic words: missing"]
    gaps = number_words(lang)
    gaps += [f"symbolic words: missing {key}" for key in ("digits", "terms", "list", "steps", "answers")
             if not table.get(key)]
    cases = {"nom", *lang.arithmetic.get("words", {}).get("cases", {})}
    declines = len(cases) > 1
    for name in ("remainder", "plus", "minus"):
        if name not in table.get("answers", {}):
            gaps.append(f"symbolic words: no answer «{name}»")
    asks = table.get("asks", {})
    gaps += [f"symbolic words {kind}: asks of no kind" for kind in asks if kind not in words.SPECS]
    for kind, spec in words.SPECS.items():
        r = symbolic.draw(kind, random.Random(0), lang).record
        named = {**spec.numbers(r), "expr": 0, "seq": 0, "n": 0}
        wanted = ["words"] + (["digits"] if "from_digits" in spec.forms else [])
        for form in wanted:
            templates = asks.get(kind, {}).get(form, [])
            if not templates:
                gaps.append(f"symbolic words {kind}: no questions {form}")
            for template in templates:
                for slot, case in words.SLOT.findall(template):
                    if slot not in named or (form == "digits" and slot == "terms"):
                        gaps.append(f"symbolic words {kind}: «{template}» says no {slot}")
                    if case and declines and case not in cases:
                        gaps.append(f"symbolic words {kind}: «{template}»: no case {case}")
    return gaps


def named_for(entries: list[dict]) -> list[str]:
    """Names that say what a thing is for: enough of them, each with all
    its fields, none said twice, and each name made from its `base` — its
    first three letters (all of a shorter one), accents aside, are in the
    name: «сільниця» from «сіль», «jabonera» from «jabón», "teapot" from
    "tea"."""
    def plain(text: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFD", text.lower())
                       if not unicodedata.combining(c))

    gaps = [] if len(entries) >= NAMED_FOR else [
        f"words named_for: {len(entries)} names, fewer than {NAMED_FOR}"]
    for named in entries:
        missing = {"word", "what", "for", "base"} - named.keys()
        if missing:
            gaps.append(f"words named_for {named}: missing {', '.join(sorted(missing))}")
        elif plain(named["base"])[:3] not in plain(named.get("name", named["word"])):
            gaps.append(f"words named_for «{named['word']}»: does not show «{named['base']}»")
    for key in ("word", "for"):
        gaps += [f"words named_for: «{said}» twice" for said, n in
                 Counter(named.get(key) for named in entries).items() if n > 1]
    return gaps


def alphabet(said: dict) -> list[str]:
    """The alphabet: lower-case letters, none twice; vowels and `neither`
    among them (an accented vowel sorted as one of them by `same`); both
    kinds of letter named, and offered in the question about a letter."""
    abc, same = said.get("alphabet", ""), said.get("same", {})
    gaps = [] if abc and abc == abc.lower() and len(set(abc)) == len(abc) else [
        f"words alphabet: «{abc}» is not lower-case letters, each once"]
    gaps += [f"words vowels: «{c}» is not in the alphabet" for c in said.get("vowels", "")
             if same.get(c, c) not in abc]
    gaps += [f"words neither: «{c}» is not in the alphabet" for c in said.get("neither", "")
             if c not in abc]
    gaps += [f"words same: «{c}» sorts as «{to}», not a letter" for c, to in same.items()
             if to not in abc]
    sounds = said.get("sounds", {})
    gaps += [f"words sounds: missing {key}" for key in ("vowel", "consonant") if key not in sounds]
    gaps += [f"words sounds: «{sounds[key]}» is not offered in «{said['vowel']}»"
             for key in ("vowel", "consonant") if key in sounds and "vowel" in said
             and sounds[key].split()[-1].lower() not in said["vowel"].lower()]
    return gaps


def _closest(form: str, names: list[str]) -> int:
    """Which name a form shares the longest start with, by last words
    («del lunes» is «lunes»); -1 if two share as much."""
    def shared(a: str, b: str) -> int:
        # by last words, an elided article off: «l'hiver» is «hiver»
        a, b = (re.split(r"['’]", w.lower().split()[-1])[-1] for w in (a, b))
        return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    scores = [shared(form, n) for n in names]
    best = max(scores)
    return scores.index(best) if scores.count(best) == 1 else -1


def calendars(lang: Language) -> list[str]:
    """Every calendar question can be said; seven days, twelve months
    and four seasons in each case, none two alike, each form closest to
    its own nominative («середою» to «середа», not to «субота»), so a
    list out of order shows; no record said twice."""
    table = lang.calendar
    gaps = [f"calendar {op}: missing" for op in (*calendar.OPERATIONS, "three", "day", "and")
            if op not in table]
    if len(table.get("how_many", [])) != len(calendar.COUNTED):
        gaps.append(f"calendar how_many: not {len(calendar.COUNTED)} questions")
    if len(table.get("which", [])) != calendar.WHICH:
        gaps.append(f"calendar which: not {calendar.WHICH} follow-ups")
    for kind, size in (("days", calendar.WEEK), ("months", calendar.YEAR),
                       ("seasons", calendar.SEASONS)):
        for case, words in table.get(kind, {}).items():
            if len(words) != size:
                gaps.append(f"calendar {kind} {case}: {len(words)} words, not {size}")
            elif len(set(words)) != size:
                gaps.append(f"calendar {kind} {case}: two alike")
            elif case != "nom" and "nom" in table[kind]:
                gaps += [f"calendar {kind} {case}: «{w}» is not a form of «{table[kind]['nom'][i]}»"
                         for i, w in enumerate(words) if _closest(w, table[kind]["nom"]) != i]
    if gaps:
        return gaps
    try:
        records = calendar.records(lang)
    except (KeyError, IndexError) as e:
        return [f"calendar: a question cannot be said: {e!r}"]
    return [f"calendar: «{text}» is said twice"
            for text, n in Counter(t for _, t in records).items() if n > 1]


def explaining(lang: Language) -> list[str]:
    """Every time and state of the rules can start a sentence, every
    state and effect can be said; the frames are there; no two rules
    said alike."""
    table = lang.explain
    gaps = [f"explain {key}: missing" for key in
            ("starts", "clauses", "rule", "rule_when", "why", "because", "yesno", "when")
            if key not in table]
    if gaps:
        return gaps
    starts = {t for t, _ in explain.RULES}
    clauses = {c for _, c in explain.RULES}
    gaps += [f"explain starts: missing {k}" for k in sorted(starts - set(table["starts"]))]
    gaps += [f"explain clauses: missing {k}" for k in sorted(clauses - set(table["clauses"]))]
    if gaps:
        return gaps
    said = [explain.sentence(lang, r) for r in explain.RULES]
    return [f"explain: «{s}» is said for two rules" for s, n in Counter(said).items() if n > 1]


def sciencing(lang: Language) -> list[str]:
    """Every thing of core/science.py has its forms, and the words that
    agree with it its gender; every trait, material and behaviour is
    said with its frames; no two facts said alike."""
    table = lang.science
    gaps = [f"science {key}: missing" for key in
            ("alive", "not_alive", "made_of", "traits", "materials", "behaves",
             "why", "because", "yesno", "what", "what_answer") if key not in table]
    if gaps:
        return gaps
    things = set(science.ALIVE + science.NOT_ALIVE) | set(science.MADE_OF)
    gaps += [f"science: no object «{t}»" for t in sorted(things - set(lang.objects))]
    gaps += [f"science {key}: no {g} form" for t in sorted(things & set(lang.objects))
             for g in [lang.objects[t]["gender"]]
             for key, forms in [*table.get("agree", {}).items(),
                                *([("article", table["article"])] if "article" in table else [])]
             if g not in forms]
    gaps += [f"science traits {t}: missing {k}" for t in science.TRAITS
             for k in ("rule", "yes", "clause", "ask") if k not in table["traits"].get(t, {})]
    gaps += [f"science materials {m}: missing {k}" for m in science.BEHAVES
             for k in ("name", "from") if k not in table["materials"].get(m, {})]
    gaps += [f"science behaves {b}: missing {k}" for b in set(science.BEHAVES.values())
             for k in ("rule", "clause", "ask") if k not in table["behaves"].get(b, {})]
    if gaps:
        return gaps
    said: dict[str, set] = {}
    for r in science.made():
        for f in r.facts:
            said.setdefault(science.sentence(lang, f), set()).add(f)
    return [f"science: «{s}» is said for two facts" for s, fs in said.items() if len(fs) > 1]


def measuring(lang: Language) -> list[str]:
    """Every thing of core/measure.py has its forms and its gender's
    comparatives; every frame, dimension word and shape is there; no
    two facts said alike."""
    table = lang.measure
    gaps = [f"measure {key}: missing" for key in
            ("agree", "fact", "words", "which", "most", "yesno", "answer", "shapes")
            if key not in table]
    if gaps:
        return gaps
    words = [*measure.LESS, *measure.LESS.values()]
    things = {t for order in measure.ORDERS.values() for t in order}
    gaps += [f"measure: no object «{t}»" for t in sorted(things - set(lang.objects))]
    gaps += [f"measure: «{t}» has no {table.get('case', 'nom')} form" for t in sorted(things)
             if t in lang.objects and table.get("case", "nom") not in lang.objects[t]]
    genders = {lang.objects[t]["gender"] for t in things if t in lang.objects}
    gaps += [f"measure agree {w}: no {g} form" for w in words for g in sorted(genders)
             if g not in table["agree"].get(w, {})]
    gaps += [f"measure article: no {g} form" for g in sorted(genders)
             if "article" in table and g not in table["article"]]
    gaps += [f"measure words {k}: missing {w}" for k in ("which", "most") for w in words
             if w not in table["words"].get(k, {})]
    gaps += [f"measure shapes {s}: missing {k}" for s, n in measure.SHAPES.items()
             for k in ("fact", "name", "has") + (("corners", "shape") if n else ())
             if k not in table["shapes"].get(s, {})]
    if gaps:
        return gaps
    said: dict[str, set] = {}
    for r in measure.made():
        for f in r.facts:
            said.setdefault(measure.sentence(lang, f), set()).add(f)
    return [f"measure: «{s}» is said for two facts" for s, fs in said.items() if len(fs) > 1]


def placing(lang: Language) -> list[str]:
    """Every template of core/geography.py is there, and every place has
    each form a template asks of it, in every form of every template;
    no two facts said alike."""
    table = lang.geography
    templates = ("capital", "continent", "speaks", "direction", "river", "ask_continent",
                 "ask_language", "ask_capital", "ask_capital_of", "capital_of_answer",
                 "ask_country", "in_continent", "choice", "then", "farther", "ask_direction",
                 "through", "through_answer", "into", "which_river", "tail", "frames", "line")
    gaps = [f"geography {key}: missing" for key in
            templates + ("places", "dirs", "cities", "countries", "continents", "languages",
                         "rivers", "seas") if key not in table]
    if gaps:
        return gaps
    gaps += [f"geography {key}: no {kind}" for key in ("choice", "then")
             for kind in geography.OF_CITY if kind not in table[key]]
    if len(geography.forms(table["tail"])) != len(geography.forms(table["direction"])):
        gaps.append("geography tail: not one for each form of direction")
    # the facts of one city are drawn in the first JOINED forms, which join
    gaps += [f"geography tail: form {k} must join" for k in range(geography.JOINED)
             if not geography.form(table["tail"], k)]
    needed = {"cities": set(geography.COORDS), "countries": set(geography.CAPITAL),
              "continents": set(geography.CONTINENT.values()),
              "languages": set(geography.LANGUAGE.values()), "rivers": set(geography.RIVERS),
              "seas": {sea for _, sea in geography.RIVERS.values()}, "dirs": set(geography.AXES)}
    gaps += [f"geography {t}: no «{k}»" for t, keys in needed.items()
             for k in sorted(keys - set(table[t]))]
    slots = {"city": "cities", "a": "cities", "b": "cities", "country": "countries",
             "continent": "continents", "river": "rivers"}
    cases = {"cities": {"nom"}, "countries": {"nom"}, "continents": {"in"}, "rivers": set()}

    def said(entry) -> list[str]:
        """Every template string of an entry: its forms, a form's own
        answer, the forms of each kind of a choice or a follow-up."""
        if isinstance(entry, dict):
            return [t for value in entry.values() for t in said(value)]
        if isinstance(entry, list):
            return [t for value in entry for t in said(value)]
        return [entry]

    for key in templates:
        for template in said(table[key]):
            for name, case in geography.SLOT.findall(template):
                if name in slots and (case or slots[name] != "rivers"):
                    cases[slots[name]].add(case or "nom")
    # a choice offers two answers of the kind it asks
    for kind, values in (("continent", "continents"), ("capital_of", "countries")):
        for template in said(table["choice"].get(kind, [])):
            cases[values] |= {case or "nom" for name, case in geography.SLOT.findall(template)
                              if name in ("x", "y")}
    gaps += [f"geography {t} {k}: no {c} form" for t, wanted in cases.items()
             for k in sorted(needed[t] & set(table[t])) for c in sorted(wanted)
             if c not in (table[t][k] if isinstance(table[t][k], dict) else {"nom": table[t][k]})]
    if gaps:
        return gaps
    said_of: dict[str, set] = {}
    for r in geography.made():
        for f in r.facts:
            said_of.setdefault(geography.sentence(lang, f), set()).add(geography.means(f))
    return [f"geography: «{s}» is said for two facts" for s, fs in said_of.items() if len(fs) > 1]


def gridding(lang: Language) -> list[str]:
    """Every template of core/grid.py is there with the slots it fills,
    every way a point moves has its words, and the word for steps each
    plural category a number of steps on the grid takes."""
    table = lang.grid
    slots = {"xy": "{x} {y}", "point": "{p} {xy}", "numbers": "{list}", "picture": "{list}",
             "coords": "{p}", "at": "{xy}", "distance": "{a} {b}", "move": "{p} {moves}",
             "move_part": "{n} {dir}", **{side: "{a} {b}" for side in grid.SIDES}}
    gaps = [f"grid {key}: missing" for key in (*slots, "and", "rule", "dirs", "steps")
            if key not in table]
    if gaps:
        return gaps
    gaps += [f"grid {key}: no {slot}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    labels = table.get("map", {})
    places = labels.get("places", {})
    if set(places) != set(grid.LANDMARKS) or len(set(places.values())) != len(grid.LANDMARKS):
        gaps.append("grid map: missing or duplicate landmark")
    if set(labels.get("directions", {})) != set(grid.SIDES):
        gaps.append("grid map: missing direction")
    for key, wanted in {"orientation": "", "at": "{xy}", "coords": "{p}", "compare": "{a} {b} {dir}"}.items():
        if not labels.get(key) or any(slot not in labels[key] for slot in wanted.split()):
            gaps.append(f"grid map: incomplete {key}")
    gaps += [f"grid dirs: no {d}" for d in grid.DIRS if d not in table["dirs"]]
    gaps += [f"grid steps: no {c}" for c in sorted({lang.plural(n)
                                                           for n in range(1, grid.SIZE)})
             if c not in table["steps"]]
    return gaps


def shaping(lang: Language) -> list[str]:
    """Every template of core/shape.py is there with the slots it fills,
    every figure has its name, every kind of angle its word, and both
    questions of where a point lies what they answer."""
    table = lang.shape
    slots = {"figure": "{p}", "angle": "{a} {p}", "angles": "{a} {b}", "what": "",
             "sides": "", "corners": "", "vertex": "{a}", "bigger": "{a} {b}"}
    gaps = [f"shape {key}: missing" for key in (*slots, "names", "none", "kinds", "inside",
                                                "inside_angle") if key not in table]
    if gaps:
        return gaps
    gaps += [f"shape {key}: no {slot}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    gaps += [f"shape names: no {k}" for k in shape.KINDS if k not in table["names"]]
    gaps += [f"shape kinds: no {k}" for k in shape.TRIANGLES if k not in table["kinds"]]
    for key, wanted in (("inside", "{p}"), ("inside_angle", "{p} {a}")):
        gaps += [f"shape {key}: no {part}" for part in ("ask", "inside", "outside")
                 if part not in table[key]]
        gaps += [f"shape {key}: no {slot}" for slot in wanted.split()
                 if slot not in table[key].get("ask", "")]
    return gaps


def numbering(lang: Language) -> list[str]:
    """Every template of core/numbers.py is there with the slots it
    fills, a rule for every kind, how the numbers are written, a name
    for every function."""
    table = lang.numbers
    slots = {"line": "{list}", "value": "{a}", "square": "{a}", "cube": "{a}", "zeros": "{a}",
             "more": "{a} {b}", "between": "{a}", "between_answer": "{a} {b}",
             "to_decimal": "{a}", "to_fraction": "{a}", "reduce": "{a}", "at": "{p}",
             "right": "{a} {b}", "nearer": "{a} {b}", "distance": "{a} {b}",
             "triangle": "{a} {b} {c}", "hypotenuse": "{a} {b}", "leg": "{a} {b}",
             "diagonal": "{a} {b}", "is_right": "{a} {b} {c}", "ratio": "{f} {p}",
             "table": "{a}", "angle": "{f} {a}"}
    rules = [f"{kind}_rule" for kind in numbers.KINDS]
    gaps = [f"numbers {key}: missing" for key in (*slots, *rules, "decimal", "group", "and",
                                                  "functions") if key not in table]
    if gaps:
        return gaps
    gaps += [f"numbers {key}: no {slot}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    gaps += [f"numbers group: no {k}" for k in ("mark", "from") if k not in table["group"]]
    gaps += [f"numbers functions: no {f}" for f in numbers.FUNCTIONS if f not in table["functions"]]
    return gaps


def reasoning(lang: Language) -> list[str]:
    """Every template of core/logic.py is there with the slots it fills
    (a predicate's in any of its forms), and every predicate in every
    form the templates take."""
    table = lang.logic
    slots = {"rule": "", "all": "{p[ {q[", "none": "{p[ {q[", "some": "{p[ {q[",
             "some_not": "{p[ {q[", "is": "{name} {p[", "is_not": "{name} {p[",
             "everyone": "{s}"}
    gaps = [f"logic {key}: missing" for key in (*slots, "predicates") if key not in table]
    if gaps:
        return gaps
    gaps += [f"logic {key}: no {slot.rstrip('[')}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    for p in logic.PREDICATES + grounded.EXTRA:
        forms = table["predicates"].get(p)
        if not isinstance(forms, dict):
            gaps.append(f"logic predicates: no {p}")
            continue
        required = ("sg",) if p in grounded.EXTRA else logic.SAID
        gaps += [f"logic {p}: no {form}" for form in required if form not in forms]
        if "ask" in required and "{name}" not in forms.get("ask", ""):
            gaps.append(f"logic {p} ask: no {{name}}")
        if p in grounded.PREDICATES and forms.get("sg") and len(grounded.distinct(lang, p)) < 2:
            gaps.append(f"logic {p}: need two joinable forms for fresh questions")
    return gaps


def chatting(lang: Language) -> list[str]:
    """Every template of core/chatfacts.py is there with the slots it fills:
    the system wordings in every section, where a person lives, who has a
    predicate, and the instructions and questions of each form."""
    gaps = [f"chat {s}: missing" for s in chatfacts.SYSTEM_SECTIONS if s not in lang.chat]
    gaps += [f"chat {s}: not 2 wordings" for s, variants in lang.chat.items()
             if not isinstance(variants, list) or len(variants) != 2]
    slots = [(lang.unknown, "unknown where", "{name}"), (lang.followup, "followup who", "{p}")]
    slots += [(lang.form, f"form {k}", "") for k in chatfacts.FORMS]
    slots += [(lang.form, "form who", "{p}"), (lang.form, "form true_ask", "{name}")]
    for table, label, slot in slots:
        key = label.split()[-1]
        if key not in table:
            gaps.append(f"{label}: missing")
        elif slot and any(slot not in v for v in chatfacts.variant_list(table[key])):
            gaps.append(f"{label}: no {slot}")
    for key in ("find", "repeat", "name", "number", "letter", "fact", "ask"):
        lines = lang.choices.get(key)
        if not isinstance(lines, list) or not lines or len(set(lines)) != len(lines):
            gaps.append(f"choices {key}: need distinct wordings")
        elif key in ("find", "repeat", "fact") and any(t.count("{x}") != 1 for t in lines):
            gaps.append(f"choices {key}: need one slot")
    if len(lang.choices.get("fact", ())) != len(lang.choices.get("ask", ())) or any(
            not t.startswith("{x}") or not t.endswith(".") for t in lang.choices.get("fact", ())):
        gaps.append("choices: each fact needs a leading name, a period and its own question")
    # `hello`: the openings, what the corpus teaches and the invitation,
    # the closers and their replies
    gaps += [f"hello {key}: missing" for key in (
                "greetings", *[o for o in chatfacts.OPENERS if o], *chatfacts.REPLIES, "asks",
                *chatfacts.CLOSERS, *{c for c in chatfacts.CLOSINGS.values() if c != "bye"})
             if not lang.hello.get(key)]
    # «Я говорю …»: every language of the corpus named, and `and` to join them
    gaps += [f"hello tongues: no {code}" for code in Language.available()
             if lang.hello and code not in lang.hello.get("tongues", {})]
    gaps += ["hello speaks: no {list}" for v in chatfacts.variant_list(lang.hello.get("speaks", []))
             if "{list}" not in v]
    gaps += ["hello and: missing"] if lang.hello and not lang.hello.get("and") else []
    # one draw picks both «У мене немає імені…» and what the corpus teaches
    gaps += [f"hello {key}: not as many wordings as does" for key in ("no_name", "not_human")
             if lang.hello.get(key) and len(chatfacts.variant_list(lang.hello[key]))
             != len(chatfacts.variant_list(lang.hello.get("does", [])))]
    # the shapes of `followup` that refer back: «А Мар'ям?», «А хто ще?»;
    # `and` may take the name in the dative: «Und was ist mit Herrn Fuchs?»
    g = lang.followup
    for key, slot in (("and", "{name}|{dat}"), ("else", ""), ("again", ""), ("nobody_else", ""),
                      ("too", "{name}"), ("too_not", "{name}")):
        variants = g.get(key)
        if not variants:
            gaps.append(f"followup {key}: missing")
        elif slot and any(not any(s in v for s in slot.split("|"))
                          for v in ([variants] if isinstance(variants, str) else variants)):
            gaps.append(f"followup {key}: no {slot.replace('|', ' or ')}")
    # two people's facts in one sentence, and a yes-no with no «чи»: a
    # language says all four or none
    shared = ("both", "both_not", "contrast", "contrast_not")
    if any(k in g for k in shared):
        for key, slots in zip(shared, (("{a}", "{b}"), ("{a}", "{b}"), ("{a}", "{name}"), ("{a}", "{name}"))):
            gaps += [f"followup {key}: «{v}» has no {slot}" for v in chatfacts.variant_list(g.get(key, []))
                     for slot in slots if slot not in v] or ([] if g.get(key) else [f"followup {key}: missing"])
    # questions about the chat itself, each with the slots its answer fills
    from nsm.core import conversation
    slotted = {"asked": ("{q}",), "repeat": ("{a}",), "first": ("{q}",), "talked": ("{q}", "{last}"),
               "before": ("{q}",), "said": ("{q}",), "count": ("{n}",)}
    for kind in conversation.RECALLS:
        slots = slotted[kind]
        pairs = lang.conversation.get(kind)
        if not pairs:
            gaps.append(f"conversation {kind}: missing")
        gaps += [f"conversation {kind}: «{reply}» has no {slot}" for _, reply in pairs or []
                 for slot in slots if slot not in reply]
    # the same number of wordings of each kind in every language
    from nsm.core.conversation import WORDINGS
    gaps += [f"conversation {kind}: {len(lang.conversation.get(kind, []))} wordings, not {n}"
             for kind, n in WORDINGS.items() if len(lang.conversation.get(kind, [])) != n]
    if "yesno" in g and "{name}" not in g["yesno"]:
        gaps.append("followup yesno: no {name}")
    for p, forms in lang.logic["predicates"].items():
        gaps += [f"logic {p} who: «{ask}» answers with no name" for ask, answer in forms.get("who", [])
                 if "{name}" not in answer and "{gen}" not in answer]
    return gaps


def abouting(lang: Language) -> list[str]:
    """Every template of core/about.py is there with the slots it fills:
    the ways to ask of a thing, each with {about}, and for a fact, as
    many as the records draw from, and the «why» no world answers; a country's reply and the form a
    country takes in a question; what the worlds say of a thing — alive
    or not with every trait, made of what — and how two traits join."""
    from nsm.core import about, science
    g = lang.about
    gaps = [f"about {key}: missing" for key in ("ask", "country_case", "country", "living", "does",
                                                "not_does", "and", "made", "fact", "why_unknown")
            if key not in g]
    if gaps:
        return gaps
    asks, facts = about.variant_list(g["ask"]), about.variant_list(g["fact"])
    gaps += [f"about ask: «{t}» does not say {{about}}" for t in asks if "{about}" not in t]
    gaps += ([f"about ask: {len(asks)} wordings, not {about.ASKS}"] if len(asks) != about.ASKS else [])
    gaps += ([f"about fact: {len(facts)} wordings, not {about.FACT_WORDINGS}"]
             if len(facts) != about.FACT_WORDINGS else [])
    unknown = about.variant_list(g["why_unknown"])
    gaps += ([f"about why_unknown: {len(unknown)} questions, not {about.WHY_UNKNOWN}"]
             if len(unknown) != about.WHY_UNKNOWN else [])
    gaps += [f"about {key}: no {t}" for key in ("does", "not_does") for t in science.TRAITS
             if t not in g[key]]
    gaps += [f"about country: «{form}» does not say {{{slot}" for form in about.variant_list(g["country"])
             for slot in ("country", "continent", "city", "language") if "{" + slot not in form]
    gaps += [f"geography countries {c}: no {g['country_case']} form" for c, forms in
             lang.geography.get("countries", {}).items() if g["country_case"] not in forms]
    return gaps


def knowing(lang: Language) -> list[str]:
    """Every template of core/known.py is there with the slots it fills:
    a country's capital, the country of a capital and its answer, every
    fact offered for a yes or no with its place and value and the no
    with the right one, every follow-up by the place alone and what it
    asks after, every country the world does not hold in the forms the
    templates take, every «now», and «I don't know»."""
    from nsm.core import known
    g = lang.known
    if not g:
        return ["known: missing"]
    gaps = [f"known {key}: missing" for key in ("capital", "capital_of", "capital_of_answer",
                                                "check", "check_no", "follow", "then",
                                                "elsewhere", "now", "dont_know") if key not in g]
    if gaps:
        return gaps
    slots = {"capital": ("{country", "{city"), "continent": ("{city", "{continent"),
             "language": ("{city", "{language")}
    for rel in known.CHECKS:
        gaps += [f"known check {rel}: «{t}» does not say {s}}}"
                 for t in known.variant_list(g["check"].get(rel, [])) or [""]
                 for s in slots[rel] if s not in t]
        if "{right}" not in g["check_no"].get(rel, ""):
            gaps.append(f"known check_no {rel}: does not say {{right}}")
    for rel in known.FACTS:
        slot = "{country" if rel == "capital" else "{city"
        if slot not in g["follow"].get(rel, ""):
            gaps.append(f"known follow {rel}: does not say {slot}}}")
    gaps += [f"known then {rel}: missing" for rel in {r for rs in known.THEN.values() for r in rs}
             if not g["then"].get(rel)]
    gaps += [f"known capital: «{t}» does not say {{country}}" for t in known.variant_list(g["capital"])
             if "{country" not in t]
    gaps += [f"known capital_of: «{t}» does not say {{city}}" for t in known.variant_list(g["capital_of"])
             if "{city" not in t]
    cases = {c for t in known.variant_list(g["capital"]) for c in re.findall(r"\{country:?(\w*)\}", t)}
    for key in known.ELSEWHERE:
        forms = g["elsewhere"].get(key)
        if not forms:
            gaps.append(f"known elsewhere {key}: missing")
        else:
            gaps += [f"known elsewhere {key}: no {case}" for case in cases if (case or "nom") not in forms]
    return gaps + [f"known now {what}: missing" for what in known.NOW if what not in g["now"]]


def relating(lang: Language) -> list[str]:
    """Every template of core/relation.py is there with the slots it
    fills; the verb by both genders; every relation by both genders (and
    by the gender of the one between, where the language tells them
    apart) in every form the templates take; every name in every form."""
    table = lang.relation
    slots = {"rule": "", "before": "{a[ {b[", "after": "{a[ {b[", "earlier": "{a[ {b[",
             "first": "", "last": "", "was_before": "{a[ {b[", "kin_is": "{a[ {b[ {kin[",
             "kin_ask": "{a[ {b[", "kin_answer": "{kin[", "kin_yesno": "{a[ {b[ {kin["}
    gaps = [f"relation {key}: missing" for key in (*slots, "born", "kin") if key not in table]
    if gaps:
        return gaps
    # a template may be a list of forms, a question's form with its own
    # answer: each slot is in some form of it
    def said(entry) -> str:
        return " ".join(said(x) for x in entry) if isinstance(entry, list) else entry

    gaps += [f"relation {key}: no {slot.rstrip('[')}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in said(table[key])]
    gaps += [f"relation born: no {g}" for g in "mf" if g not in table["born"]]
    used: dict[str, set[str]] = {}
    for key in (*slots, "before_tail", "after_tail", "kin_tail"):
        for m in re.finditer(r"\{(\w+)\[(\w+)\]", said(table.get(key, ""))):
            used.setdefault(m.group(1), set()).add(m.group(2))
        # a person's facts share a form, so each form has its tail
        if key.endswith("_tail") and key in table:
            whole = table[key.removesuffix("_tail") if key != "kin_tail" else "kin_is"]
            if len(relation.forms(table[key])) != len(relation.forms(whole)):
                gaps.append(f"relation {key}: not one for each form")
            gaps += [f"relation {key}: form {k} must join" for k in range(relation.JOINED)
                     if not relation.form(table[key], k)]
    gaps += [f"relation {word}: no {g}" for key in slots for word in ("older", "younger")
             if "{" + word + "}" in said(table[key]) for g in "mf" if g not in table.get(word, {})]
    for what in relation.RELATIONS:
        for g in "mf":
            forms = table["kin"].get(what, {}).get(g)
            if not isinstance(forms, dict):
                gaps.append(f"relation kin {what}: no {g}")
                continue
            for via, known_forms in ([(v, forms.get(f"via_{v}")) for v in "mf"] if "via_m" in forms
                                     else [("", forms)]):
                gaps += [f"relation kin {what} {g}{' via ' + via if via else ''}: no {form}"
                         for form in sorted(used.get("kin", ()) | used.get("inv", ()))
                         if form not in (known_forms or {})]
    gaps += name_forms(lang, "relation", used.get("a", set()) | used.get("b", set()))
    return gaps


def sequencing(lang: Language) -> list[str]:
    """Every template of core/sequence.py is there with the slots it
    fills: the openings, the questions, a rule for every family and
    every letter step, the groups of a pattern; and the alphabet."""
    table = lang.sequence
    slots = {"numbers": "{list}", "breaks": "{list}", "letters": "{list}", "signs": "{list}",
             "next": "", "at": "{n}", "before": "", "rule": "", "odd": "", "fixed": "",
             "broken_rule": "", "letter_next": "", "letter_before": "", "letter_rule": "",
             "sign_next": "", "sign_at": "{n}", "sign_rule": "", "groups": "{n} {unit}"}
    gaps = [f"sequence {key}: missing" for key in (*slots, "rules", "letter_rules")
            if key not in table]
    if gaps:
        return gaps
    gaps += [f"sequence {key}: no {slot}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    wanted = {"add": "{d}", "sub": "{d}", "growing": "{a} {b} {c}", "squares": "{a} {b} {c}",
              "alternate": "{a} {b}"}
    for family in sequence.FAMILIES:
        if family not in table["rules"]:
            gaps.append(f"sequence rules: no {family}")
            continue
        gaps += [f"sequence rules {family}: no {slot}" for slot in wanted.get(family, "").split()
                 if slot not in table["rules"][family]]
    gaps += [f"sequence letter_rules: no {way}{n}" for way in ("after", "before")
             for n in (1, 2, 3) if f"{way}{n}" not in table["letter_rules"]]
    if not lang.words.get("alphabet"):
        gaps.append("sequence: no words alphabet")
    return gaps


def minding(lang: Language) -> list[str]:
    """Every template of core/mind.py is there with the slots it fills;
    each event, and what one thought or knew was there, by both genders;
    a question of surprise as one string or by both genders; every
    thing, place, label and contents in every form the templates take;
    every name in every form."""
    table = lang.mind
    slots = {"rule": "", "and": "", "together": "{list}", "box": "{label[",
             "where": "{thing[", "look": "{a[ {thing[", "knows": "{a[ {thing[",
             "thinks": "{a[ {b[ {thing[", "real": "", "believes": "{a[", "knows_box": "{a[",
             "thinks_box": "{a[ {b[", "because": "{clause}", "yes_because": "{clause}",
             "no_because": "{clause}"}
    asks = {"surprised": "{a[ {thing[", "was_surprised": "{a[ {thing[",
            "surprised_box": "{a[", "was_surprised_box": "{a["}
    events = {"put": "{a[ {thing[", "leave": "{a[", "back": "{a[", "move": "{a[ {thing[",
              "tell": "{a[ {b[ {thing[ {in}", "open": "{a[ {inside[", "show": "{a[ {inside[",
              "tell_box": "{a[ {b[ {said[", "search": "{a[ {thing[", "back_search": "{a[ {thing[",
              "thought": "{thing[ {in}", "knew": "{thing[ {in}", "thought_box": "{said[",
              "knew_box": "{said["}
    words = {"things": mind.THINGS, "places": mind.PLACES, "labels": mind.LABELS,
             "inside": mind.INSIDE}
    gaps = [f"mind {key}: missing" for key in (*slots, *asks, *events, *words) if key not in table]
    if gaps:
        return gaps
    for key in asks:                                  # one string, or by gender
        if not isinstance(table[key], str):
            events[key] = asks[key]
        else:
            slots[key] = asks[key]
    gaps += [f"mind {key}: no {slot.rstrip('[')}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    templates = [table[key] for key in slots]
    for key, wanted in events.items():
        for g in "mf":
            said = table[key].get(g) if isinstance(table[key], dict) else None
            if not isinstance(said, str):
                gaps.append(f"mind {key}: no {g}")
                continue
            templates.append(said)
            gaps += [f"mind {key} {g}: no {slot.rstrip('[')}" for slot in wanted.split()
                     if slot not in said]
            if key in ("put", "move") and "{in}" not in said and "{into}" not in said:
                gaps.append(f"mind {key} {g}: no place")
    used: dict[str, set[str]] = {}
    for said in templates:
        for m in re.finditer(r"\{(\w+)\[(\w+)\]", said):
            used.setdefault(m.group(1), set()).add(m.group(2))
    forms = {"things": used.get("thing", set()), "places": {"into", "in"},
             "labels": used.get("label", set()) | used.get("said", set()) | {"nom"},
             "inside": used.get("inside", set()) | used.get("said", set()) | {"nom"}}
    for part, keys in words.items():
        for key in keys:
            have = table[part].get(key)
            gaps += [f"mind {part} {key}: no {form}" for form in sorted(forms[part])
                     if form not in (have or {})]
    gaps += name_forms(lang, "mind", used.get("a", set()) | used.get("b", set()))
    return gaps


def predicting(lang: Language) -> list[str]:
    """Every template of core/predict.py is there with the slots it
    fills; the push and the turn by both genders; both ways, every
    color; every noun a number counts in every form its slots and the
    numerals ask; a numeral for every number to ten; every name in
    every form."""
    table = lang.predict
    keys = {"dominoes": {"gender": "", "rule": "", "ways": "", "push": "", "fallen": "",
                         "standing": "", "falls": "{x}", "last": "", "last_answer": "{x}"},
            "gears": {"rule": "", "mesh": "{x} {y}", "ways": "", "turn": "", "way": "{x}",
                      "jammed": "", "same": "{x} {y}", "turns": ""},
            "climb": {"scene": "{h: {up: {down:", "days": "", "days_answer": "{days:",
                      "height": "{days: {nights:", "height_answer": "{m:", "within": "{days:"},
            "cycle": {"first": "{color} {t:", "then": "{color} {t:", "again": "",
                      "start": "{color}", "colors": "", "color": "{t:", "shines": "{color} {t:",
                      "until": "{color}", "until_answer": "{t:"}}
    gaps = [f"predict {kind}: missing" for kind in (*keys, "nouns") if kind not in table]
    if gaps:
        return gaps
    for kind, wanted in keys.items():
        for key, slots in wanted.items():
            if key not in table[kind]:
                gaps.append(f"predict {kind} {key}: missing")
                continue
            gaps += [f"predict {kind} {key}: no {slot.strip('{:}')}" for slot in slots.split()
                     if slot not in table[kind][key]]
    if gaps:
        return gaps
    used: set[str] = set()
    for kind, key in (("dominoes", "push"), ("gears", "turn")):
        for g in "mf":
            said = table[kind][key].get(g)
            if not isinstance(said, str):
                gaps.append(f"predict {kind} {key}: no {g}")
                continue
            gaps += [f"predict {kind} {key} {g}: no {slot.strip('{[}')}"
                     for slot in ("{a[", "{x}", "{way}") if slot not in said]
            used |= set(re.findall(r"\{a\[(\w+)\]", said))
    gaps += [f"predict dominoes ways: no {w}" for w in ("right", "left")
             if w not in table["dominoes"]["ways"]]
    gaps += [f"predict gears ways: no {w}" for w in ("cw", "ccw") if w not in table["gears"]["ways"]]
    gaps += [f"predict cycle colors: no {c}" for c in predict.COLORS
             if c not in table["cycle"]["colors"]]
    # a gender of the numerals' own: German «Einer.», the numeral alone
    one = lang.numerals.get("1")
    own = {g for t in (one.values() if isinstance(one, dict) else ())
           if isinstance(t, dict) for g in t} | (set(one) if isinstance(one, dict) else set())
    if table["dominoes"]["gender"] not in {"m", "f", "n"} | own:
        gaps.append("predict dominoes gender: m, f or n")
    cases = {m.group(2) for kind in keys for said in table[kind].values() if isinstance(said, str)
             for m in predict.SLOT.finditer(said)}
    forms = cases | {form for form in lang.counted.values() if form} | {"gender"}
    for noun in sorted(set(predict.NOUNS.values())):
        have = table["nouns"].get(noun) or {}
        gaps += [f"predict nouns {noun}: no {form}" for form in sorted(forms) if form not in have]
    gaps += [f"predict: no numeral {n}" for n in range(1, predict.MOST + 1)
             if str(n) not in lang.numerals]
    gaps += name_forms(lang, "predict", used)
    return gaps


def stepping(lang: Language) -> list[str]:
    """Every template of core/steps.py is there with the slots it fills;
    every job with its goal, every step with what to do and what someone
    has done, by both genders where the language has them; every tool in
    each form `tool_forms` names; every name in every form."""
    table = lang.steps
    keys = {"and": "", "or": "", "rule": "", "goal": "{goal} {list}", "needs": "{step} {list}",
            "start": "", "done": "{a[ {list}", "now": "{a[", "before": "{step}", "either": "{a} {b}",
            "wants": "{a[ {goal} {list}", "has": "{a[ {list}", "which": "{a[ {step}",
            "purpose": "{a[ {tool}", "purpose_answer": "{list}", "need": "{a[ {tool}",
            "tool_forms": "", "tools": "", "tasks": "",
            "each": "", "team": "{a[ {b[ {goal}", "part": "{a[ {list}", "lasts": "{step} {time}",
            "minutes": "", "end": "", "end_answer": "{time}", "wait": "{a[", "first": "",
            "alone": "{a[", "alone_answer": "{time}", "shared": "{a[ {b[ {goal}",
            "was_to": "{a[ {list}", "checked": "{a[", "did": "{a[ {list}", "none": "{a[",
            "rest": "", "left": "", "did_all": "{a[", "whose": "{step}"}
    gendered = {"team", "part", "wait", "alone", "shared", "was_to", "checked", "did", "none",
                "did_all"}
    gaps = [f"steps {key}: missing" for key in keys if key not in table]
    if gaps:
        return gaps
    used: set[str] = set()
    for key, slots in keys.items():
        said = table[key]
        frames = [said] if isinstance(said, str) else (
            [said.get(n) for n in ("sg", "pl")] if key in ("purpose", "need") else
            [said.get(g) for g in ("m", "f")] if key in gendered else [])
        for frame in frames:
            if not isinstance(frame, str):
                gaps.append(f"steps {key}: a template, or one for each "
                            + ("gender (m, f)" if key in gendered else "number (sg, pl)"))
                continue
            gaps += [f"steps {key}: no {slot.strip('{[}')}" for slot in slots.split()
                     if slot not in frame]
            used |= set(re.findall(r"\{[ab]\[(\w+)\]", frame))
    categories = {lang.plural(n) for n in range(1, 200)}
    for case in ("nom", "acc"):
        have = table["minutes"].get(case) if isinstance(table["minutes"], dict) else None
        gaps += [f"steps minutes {case}: no {c}" for c in sorted(categories)
                 if not isinstance(have, dict) or c not in have]
    forms = table["tool_forms"]
    gaps += [f"steps tool_forms: no {use}" for use in ("has", "answer", "ask") if use not in forms]
    for name in steps.TOOLS:
        have = table["tools"].get(name)
        if not have:
            gaps.append(f"steps tools: no {name}")
            continue
        gaps += [f"steps tools {name}: no {form}" for form in sorted(set(forms.values()))
                 if form not in have]
        if have.get("number", "sg") not in ("sg", "pl"):
            gaps.append(f"steps tools {name}: number sg or pl")
    for task, job in steps.TASKS.items():
        have = table["tasks"].get(task)
        if not have or "goal" not in have:
            gaps.append(f"steps tasks {task}: no goal")
            continue
        for step in job:
            said = have.get("steps", {}).get(step.id) or {}
            if "do" not in said:
                gaps.append(f"steps tasks {task} {step.id}: no do")
            done = said.get("done")
            if not (isinstance(done, str) or isinstance(done, dict) and {"m", "f"} <= set(done)):
                gaps.append(f"steps tasks {task} {step.id}: no done, or none by gender")
    gaps += name_forms(lang, "steps", used)
    return gaps


def estimating(lang: Language) -> list[str]:
    """Every template of core/estimate.py is there with the slots it
    fills, by both genders where the language has them; the units, the
    parts of a trip and the facts each said; money and minutes by case
    and every plural category; every name in every form."""
    table = lang.estimate
    keys = {"and": "", "or": "", "times": "", "rule": "", "units": "", "to": "{n} {unit}",
            "nearer": "{n} {a} {b}", "nearer_answer": "{n}", "least": "{n} {unit}",
            "most": "{n} {unit}", "estimate": "{unit} {expr}", "check": "{a[ {expr} {n}",
            "check_yes": "{sum} {n}", "check_no": "{sum} {n} {way}", "far": "",
            "exact": "{expr}", "exact_answer": "{n} {d} {way}", "ways": "",
            "picked": "{a[ {list}", "money": "", "cost": "{unit}", "about_answer": "{n} {sum}",
            "enough": "{a[ {n}", "enough_yes": "{n}", "enough_no": "{n}", "change": "{a[ {n}",
            "change_answer": "{n} {sum}", "cost_exact": "", "trip": "{a[ {list}", "parts": "",
            "minutes": "", "lasts": "", "arrive": "{a[ {at}", "arrive_answer": "", "at": "",
            "lasts_exact": "", "nearest": "{n} {list}", "product": "{expr} {list}",
            "fact": "{fact} {list}", "facts": "", "choice_answer": "{n} {sum}"}
    gaps = [f"estimate {key}: missing" for key in keys if key not in table]
    if gaps:
        return gaps
    used: set[str] = set()
    for key, slots in keys.items():
        said = table[key]
        if not slots:
            continue
        frames = [said] if isinstance(said, str) else [said.get(g) for g in ("m", "f")]
        for frame in frames:
            if not isinstance(frame, str):
                gaps.append(f"estimate {key}: a template, or one for each gender (m, f)")
                continue
            gaps += [f"estimate {key}: no {slot.strip('{[}')}" for slot in slots.split()
                     if slot not in frame]
            used |= set(re.findall(r"\{a\[(\w+)\]", frame))
    if not ("{at}" in table["arrive_answer"] or "{t}" in table["arrive_answer"]):
        gaps.append("estimate arrive_answer: no at or t")
    at = table["at"]
    if not ("{t}" in at if isinstance(at, str) else isinstance(at, dict) and "{t}" in at.get("default", "")
            and all("{t}" in v for v in at.values())):
        gaps.append("estimate at: a template with t, or one by the hour with a default")
    for key, wanted in (("units", estimate.UNITS.values()), ("far", ("more", "less")),
                       ("ways", ("more", "less")), ("parts", ("walk", *estimate.RIDES)),
                       ("facts", estimate.FACTS)):
        gaps += [f"estimate {key}: no {name}" for name in wanted if name not in table[key]]
    gaps += [f"estimate parts {leg}: no t" for leg, frame in table["parts"].items() if "{t}" not in frame]
    categories = {lang.plural(n) for n in range(1, 200)}
    for word in ("money", "minutes"):
        for case in ("nom", "acc"):
            have = table[word].get(case) if isinstance(table[word], dict) else None
            gaps += [f"estimate {word} {case}: no {c}" for c in sorted(categories)
                     if not isinstance(have, dict) or c not in have]
    gaps += name_forms(lang, "estimate", used, everyone=False)
    return gaps


def peopling(lang: Language) -> list[str]:
    """Every template of core/people.py is there with the slots it
    fills and takes, for every gender of the people it names and of the
    group; each work by gender in the forms the templates take, what
    each work does, each language; years and people by every plural
    category; each place two share and each group one is in, with what
    it says of them; who manages whom, and the form a name takes after
    the verb (`managed`); the words agreeing by gender, for both; each
    trait in both genders, its habits and what someone of it will do;
    every name in every form."""
    table = lang.people
    keys = {"and": "", "years": "", "by_gender": "", "works": "", "doing": "", "languages": "",
            "profile": "{a[ {work[ {age}", "oldest": "", "youngest": "", "older": "{a[ {b[",
            "older_answer": "{a[ {n}", "born": "{a[ {b[", "later": "{a[ {n}", "ago": "{a[ {n}",
            "age_answer": "{n}", "does": "{does}", "job": "{a[", "job_answer": "{work[",
            "speaks": "{a[ {list}", "speaks_only": "{a[ {list}", "talk": "{a[ {b[",
            "talk_yes": "{list}", "talk_no": "", "help": "{a[ {b[", "who": "{language}",
            "persons": "", "nested": "", "ties": "", "places": "", "same": "{a[ {b[ {place}",
            "groups": "", "bigger": "{x} {y}", "besides": "{where}", "earlier": "{x} {y}",
            "staff": "", "chain": "", "managed": "", "manage": "{a[ {list}", "boss": "{a[",
            "manages": "{a[", "above": "{a[", "head": "", "is_above": "{a[ {b[",
            "same_boss": "{a[ {b[", "couple": "", "character": ""}
    coupled = {"met": "{a[ {b[ {x} {y}", "wed": "{n}", "child_met": "{n}", "child_wed": "{n}",
               "age_wed": "{a[", "age_child": "{a[", "span": "", "between": "", "first": "",
               "wed_first": "", "child_first": "", "child": ""}
    grouped = {"member": "{who} {n}", "about": "{e} {count}", "where": "", "do": "",
               "existed": "{a[", "start": "{a["}
    gaps = [f"people {key}: missing" for key in keys if key not in table]
    if gaps:
        return gaps
    gaps += [f"people {key}: no {slot.strip('{[}')}" for key, slots in keys.items()
             for slot in slots.split() if slot not in table[key]]
    gaps += [f"people by_gender {key}: a word for each gender (m, f)"
             for key, words in table["by_gender"].items()
             if not isinstance(words, dict) or set(words) != {"m", "f"}]
    gaps += [f"people works: no {work} for {g}" for work in people.WORKS for g in "mf"
             if not isinstance(table["works"].get(work), dict) or g not in table["works"][work]]
    gaps += [f"people doing: no {work}" for work in people.WORKS if work not in table["doing"]]
    gaps += [f"people languages: no {code}" for code in people.LANGUAGES
             if code not in table["languages"]]
    gaps += [f"people ties: no {tie} with {{a[ and {{b[" for tie in people.TIES
             if not all(slot in table["ties"].get(tie, "") for slot in ("{a[", "{b["))]
    gaps += [f"people places: no {place}" for place in people.PLACES if place not in table["places"]]
    gaps += [f"people couple {key}: missing" for key in coupled if key not in table["couple"]]
    gaps += [f"people couple {key}: no {slot.strip('{[}')}" for key, slots in coupled.items()
             if key in table["couple"] for slot in slots.split() if slot not in table["couple"][key]]
    told = table["character"]
    gaps += [f"people character {key}: no {slots}" for key, slots in
             (("who", "{trait}"), ("like", "{a[ {x} {y}"), ("is", "{a[ {trait}"))
             if not all(slot in told.get(key, "") for slot in slots.split())]
    gaps += [f"people character {part}: no {t}" for t in people.TRAITS
             for part in ("traits", "acts", "habits") if t not in told.get(part, {})]
    gaps += [f"people character traits {t}: a word for each gender (m, f)" for t in people.TRAITS
             if set(told.get("traits", {}).get(t) or {}) != {"m", "f"}]
    gaps += [f"people character habits {t}: {people.HABITS}, each with {{a["
             for t in people.TRAITS if len(told.get("habits", {}).get(t) or []) != people.HABITS
             or not all("{a[" in h for h in told["habits"][t])]
    gaps += [f"people couple child: no {g}" for g in "mf"
             if not isinstance(table["couple"].get("child"), dict) or g not in table["couple"]["child"]]
    gaps += [f"people groups {what}: no {key} with {slots or 'its words'}"
             for what in people.GROUPS for key, slots in grouped.items()
             if not isinstance(table["groups"].get(what), dict)
             or not all(slot in table["groups"][what].get(key, "") for slot in slots.split())
             or not table["groups"][what].get(key)]
    categories = {lang.plural(n) for n in range(1, 100)}
    gaps += [f"people {key}: no {c}" for key in ("years", "persons", "years_since")
             if key in table for c in sorted(categories) if c not in table[key]]
    if gaps:
        return gaps
    templates = {key: table[key] for key in keys if isinstance(table[key], str)}
    templates |= {f"ties {tie}": table["ties"][tie] for tie in people.TIES}
    templates |= {f"groups {what} {key}": table["groups"][what][key]
                  for what in people.GROUPS for key in grouped}
    templates |= {f"couple {key}": table["couple"][key] for key in coupled if key != "child"}
    templates |= {f"character {key}": told[key] for key in ("who", "like", "is")}
    templates |= {f"character acts {t}": told["acts"][t] for t in people.TRAITS}
    templates |= {f"character habits {t} {k}": habit for t in people.TRAITS
                  for k, habit in enumerate(told["habits"][t])}
    used = {form for template in templates.values()
            for form in re.findall(r"\{[ab]\[(\w+)\]", template)} | {table["managed"]}
    for ga, gb, gg in itertools.product("mf", repeat=3):
        a, b = (people.Person(0 if g == "m" else 1) for g in (ga, gb))
        for work in people.WORKS:
            slots = {"a": names.person(lang, a.name), "b": names.person(lang, b.name),
                     "ga": people.agreeing(lang, ga), "gb": people.agreeing(lang, gb),
                     "gp": people.agreeing(lang, "f" if ga == gb == "f" else "m"),
                     "gg": people.agreeing(lang, gg), "work": table["works"][work][ga],
                     "age": "30", "n": "5", "list": "x", "does": "x", "language": "x",
                     "place": "x", "who": "x", "e": "x", "count": "x", "where": "x", "x": "x",
                     "y": "x", "trait": "x", **table["couple"]["child"][gg]}
            for key, template in templates.items():
                try:
                    template.format(**slots)
                except (KeyError, IndexError, AttributeError) as error:
                    gaps.append(f"people {key}: {error} for {work}, {ga}/{gb}/{gg}")
    gaps += name_forms(lang, "people", used, everyone=False)
    return sorted(set(gaps))


def playing(lang: Language) -> list[str]:
    """Every template of core/game.py is there with the slots it fills;
    a square is written as the grid writes a point."""
    table = lang.game
    slots = {"can_win": "{p}", "win": "{p}", "block": "{p} {q}"}
    gaps = [f"game {key}: missing" for key in ("rules", "cells", "board", "turn", "winner",
                                                "nobody", "moves", *slots) if key not in table]
    if gaps:
        return gaps
    gaps += [f"game {key}: no {slot}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    gaps += [f"game turn: no {m}" for m in game.MARKS if m not in table["turn"]]
    gaps += [] if "xy" in lang.grid else ["game: no grid xy to write a square"]
    return gaps + chaining(lang) + pebbling(lang)


def pebbling(lang: Language) -> list[str]:
    """The pebble game's templates are there with the slots they fill,
    and `pile` and `takes` have a form for the plural category of every
    number they say."""
    table = lang.game.get("pebbles", {})
    slots = {"rules": "{a} {b}", "play": "{a} {b}", "starts": "{p}", "can_win": "{p} {q}",
             "take": "{p}"}
    gaps = [f"game pebbles {key}: missing" for key in (*slots, "pile", "takes", "remain",
                                                        "turn", "best", "winner")
            if key not in table]
    if gaps:
        return gaps
    gaps += [f"game pebbles {key}: no {slot}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    for key, counts, wanted in (("pile", pebbles.PILES, "{n}"), ("takes", pebbles.TAKE, "{n} {p}")):
        for category in sorted({lang.plural(n) for n in counts}):
            form = table[key].get(category)
            if form is None:
                gaps.append(f"game pebbles {key}: no {category}")
            else:
                gaps += [f"game pebbles {key} {category}: no {slot}"
                         for slot in wanted.split() if slot not in form]
    return gaps


def chaining(lang: Language) -> list[str]:
    """The city chain's templates are there with the slots they fill;
    every city is named once, starts with a capital, and spells with the
    alphabet's letters (as the word records count them) and does not
    start with a letter a name's end passes over."""
    table = lang.game.get("chain", {})
    slots = {"named": "{cities}", "city": "{a} {b} {c}"}
    gaps = [f"game chain {key}: missing" for key in ("rules", "named", "kept", "broken",
                                                      "letter", "city", "cities")
            if key not in table]
    if gaps:
        return gaps
    gaps += [f"game chain {key}: no {slot}" for key, wanted in slots.items()
             for slot in wanted.split() if slot not in table[key]]
    abc, skip = lang.words["alphabet"], table.get("skip", "")
    names = table["cities"]
    gaps += [f"game chain city {name}: named twice" for name in sorted(set(names))
             if names.count(name) > 1]
    for name in names:
        letters = chain.letters(lang, name)
        if not name[:1].isupper() or not letters:
            gaps.append(f"game chain city {name}: no capital")
        elif strange := sorted({c for c in letters if c not in abc}):
            gaps.append(f"game chain city {name}: not in the alphabet: {''.join(strange)}")
        elif letters[0] in skip:
            gaps.append(f"game chain city {name}: starts with a letter passed over")
    return gaps


def dating(lang: Language) -> list[str]:
    """Every template of core/history.py is there; every event has its
    clause and both its names, every name of a life record its genitive,
    and the word for years each plural category a number of years takes;
    no two events said or named alike."""
    table = lang.history
    templates = ("event", "born", "earlier", "between", "latest", "before_birth",
                 "since_birth", "yesno", "years_phrase")
    gaps = [f"history {key}: missing" for key in templates + ("born_verb", "years", "events")
            if key not in table]
    if gaps:
        return gaps
    gaps += [f"history born_verb: no {g}" for g in ("m", "f") if g not in table["born_verb"]]
    gaps += [f"history years: no {c}" for c in sorted({lang.plural(n)
                                                       for n in range(1, 1000)})
             if c not in table["years"]]
    gaps += [f"history events: no «{e}» {part}" for e in history.EVENTS
             for part in ("said", "noun", "gen") if part not in table["events"].get(e, {})]
    if len(lang.names) < names.PEOPLE:
        gaps.append(f"history: {names.PEOPLE} names wanted, {len(lang.names)} listed")
    gaps += [f"history: {n['name']} has no gen form" for n in lang.names[:names.PEOPLE]
             if "gen" not in n]
    if gaps:
        return gaps
    for part in ("said", "noun", "gen"):
        seen = Counter(table["events"][e][part] for e in history.EVENTS)
        gaps += [f"history: «{s}» is the {part} of two events" for s, n in seen.items() if n > 1]
    return gaps


def programming(lang: Language) -> list[str]:
    """Every question, comparison, name, string, task and word of
    core/program.py is there; every name is a Python identifier, not a
    keyword, and the names of one program differ; the calendar lists are
    long enough; strings print on one line."""
    table = lang.program
    gaps = [f"program {key}: missing" for key in
            ("prints", "lines", "last", "times", "calls", "index", "why", "task",
             "because", "names", "says", "tasks", "words") if key not in table]
    if gaps:
        return gaps
    gaps += [f"program because {k}: missing" for k in sorted(set(program.BECAUSE.values()))
             if k not in table["because"]]
    needed = {k for s in program.SHAPES for d in program.DOMAINS[s] for k in program.keys(s, d)}
    gaps += [f"program names {k}: missing" for k in sorted(needed - set(table["names"]))]
    gaps += [f"program names {k}: «{v}» is no Python name" for k, v in table["names"].items()
             if not program.valid_name(v)]
    for s in program.SHAPES:
        for d in program.DOMAINS[s]:
            said = [table["names"].get(k) for k in program.keys(s, d)]
            if len(set(said)) < len(said):
                gaps.append(f"program {s} {d}: two names alike")
    strings = {w for spec in program.BRANCH.values() for w in spec[4]} | {"even", "odd"}
    gaps += [f"program says {k}: missing" for k in sorted(strings - set(table["says"]))]
    gaps += [f"program says {k}: «{v}» has a quote or a line break" for k, v in table["says"].items()
             if any(c in v for c in '"\\\n')]
    tasked = {d + n for s in program.SHAPES if "task" in program.ASKS[s] for d in program.DOMAINS[s]
              for n in (("", "2") if s == "call" and program.CALL[d][5] else ("",))}
    gaps += [f"program tasks {k}: missing" for k in sorted(tasked - set(table["tasks"]))]
    if len(table["words"]) != program.WORDS:
        gaps.append(f"program words: {len(table['words'])}, not {program.WORDS}")
    gaps += [f"program words: «{w}» has a quote" for w in table["words"] if '"' in w]
    gaps += [f"calendar {k}: too short for a list" for k, n in (("days", 5), ("months", 12),
                                                                 ("seasons", 4))
             if len(lang.calendar.get(k, {}).get("nom", [])) < n]
    return gaps


def defining(lang: Language) -> list[str]:
    """Frames to ask a word's meaning with it quoted, and to ask for the
    word of a definition; then every card's definition (core/meaning.py)."""
    frames = lang.meaning
    gaps = [f"meaning {shape}: no frames" for shape in meaning.SHAPES if not frames.get(shape)]
    gaps += [f"meaning define: «{f}» quotes no word" for f in frames.get("define", [])
             if "{word}" not in f]
    gaps += [f"meaning name: «{f}» has a slot" for f in frames.get("name", []) if "{" in f]
    return gaps + meaning.problems(lang.code)


def figuring(lang: Language) -> list[str]:
    """Every figure core/figure.py makes is in the grammar with every
    template its kind fills, for both genders of the people who say it
    or hear it and both ways its yes-no asks; the names alternate by
    gender, as the records take them."""
    if not lang.figure:
        return ["figure: missing"]
    gaps = [f"figure names {entry['name']}: a {'man' if i % 2 == 0 else 'woman'}'s place"
            " (names alternate by gender)"
            for i, entry in enumerate(lang.names[:names.PEOPLE]) if entry["gender"] != names.gender(i)]
    for r in figure.every():
        if r.a > 3 or r.b > 3:
            continue
        try:
            text = figure.render(lang, r) + figure.question(lang, r, "yesno", False)
        except (KeyError, IndexError) as missing:
            gaps.append(f"figure {r.kind} {r.figure}: no {missing}")
            continue
        if "{" in text or "}" in text:
            gaps.append(f"figure {r.kind} {r.figure}: an unfilled slot — «{text}»")
    return sorted(set(gaps))


def _episode_leaves(table, path=()):
    """Every string of an episode section, by its path; a pair m, f
    counts as one leaf of each gender."""
    if isinstance(table, dict) and set(table) == {"m", "f"} and all(
            isinstance(v, str) for v in table.values()):
        yield from ((path + (g,), table[g]) for g in ("m", "f"))
    elif isinstance(table, dict):
        for key, value in table.items():
            yield from _episode_leaves(value, path + (key,))
    elif isinstance(table, str):
        yield path, table


def episoding(lang: Language) -> list[str]:
    """Every sentence core/episode.py tells is there, for every errand
    and way, with the slots the English one fills: a pair m, f where the
    words differ by gender, and the person forms each name takes. The
    pronouns are the language's own."""
    if lang.code == "en":
        reference = lang.episode
    else:
        reference = Language.load("en").episode
    table = lang.episode
    slot = re.compile(r"\{(\w+)(?:\[(\w+)\])?\}")
    gaps = [f"episode errands: no {e}" for e in episode.ERRANDS if e not in table.get("errands", {})]
    gaps += [f"episode errand {e}: no way {w}" for e, ways in episode.ERRANDS.items()
             for w in ways if w not in table.get("errands", {}).get(e, {}).get("ways", {})]
    pronouns = set(table.get("pronouns", {}).get("m", {})) | {f"b_{k}" for k in table.get(
        "pronouns", {}).get("m", {})}
    mine = {}
    for path, text in _episode_leaves(table):
        if path[0] == "pronouns":
            continue
        key = tuple(p for p in path if p not in ("m", "f"))
        mine.setdefault(key, set()).update(m.group(1) for m in slot.finditer(text))
    theirs = {}
    for path, text in _episode_leaves(reference):
        if path[0] == "pronouns":
            continue
        key = tuple(p for p in path if p not in ("m", "f"))
        theirs.setdefault(key, set()).update(m.group(1) for m in slot.finditer(text)
                                             if m.group(1) not in {"pron", "pos", "obj"})
    for key, wanted in theirs.items():
        if key not in mine:
            gaps.append(f"episode {'.'.join(key)}: missing")
            continue
        # the planner may be named anywhere, the other one where English names them
        extra = mine[key] - wanted - pronouns - {"a"}
        lost = {w for w in wanted - mine[key] if w in ("b", "plan", "cond", "then", "get",
                                                         "fail", "go", "clause", "would")}
        gaps += [f"episode {'.'.join(key)}: a slot {{{w}}} the English does not fill"
                 for w in sorted(extra)]
        gaps += [f"episode {'.'.join(key)}: no {{{w}}}" for w in sorted(lost)]
    used = {m.group(2) for _, text in _episode_leaves(table) for m in slot.finditer(text)
            if m.group(2)}
    return gaps + name_forms(lang, "episode", used)


def check(code: str) -> list[str]:
    lang = Language.load(code)
    person_cases, thing_cases, place_cases, verbs, counted_cases = needs(lang)
    tenses = {"past", "pres"}
    gaps: list[str] = (unlisted(lang) + sums(lang) + clocks(lang) + calendars(lang)
                       + explaining(lang) + sciencing(lang) + measuring(lang)
                       + programming(lang) + placing(lang) + dating(lang)
                       + gridding(lang) + shaping(lang) + numbering(lang) + reasoning(lang) + chatting(lang) + knowing(lang)
                       + abouting(lang)
                       + relating(lang) + sequencing(lang) + minding(lang) + episoding(lang)
                       + predicting(lang)
                       + stepping(lang) + estimating(lang) + peopling(lang) + figuring(lang)
                       + playing(lang)
                       + wordings(lang) + spellings(lang) + symbolics(lang) + applications(lang)
                       + instructing(lang)
                       + defining(lang) + access.problems(lang) + transfer.problems(lang)
                       + structured.problems(lang)
                       + asking(lang, verbs))
    if "unknown" not in lang.answers:       # «Невідомо»: what the text does not say
        gaps.append("answer unknown: missing")
    gaps += naming(lang) + propernaming(lang) + translating(lang)

    # names, and the family and work called by their words as by names:
    # «мама», «лікарка»
    for person in [*lang.names, *lang.held_names, *(w for ws in lang.roles.values() for w in ws)]:
        missing = sorted(c for c in person_cases if c != "nom" and c not in person
                         and AFTER_PREPOSITION.get(c, c) not in person)
        if missing:
            gaps.append(f"name {person['name']}: missing {', '.join(missing)}")
    gaps += [f"role {role}: no word" for role in (*FAMILY, *WORK, NEIGHBOUR)
             if role not in lang.roles]
    for concept, words in lang.nouns.items():
        wanted = place_cases if concept == "home" else thing_cases
        for word in words:
            missing = sorted(c for c in wanted if c not in word and c != "nom")
            if missing:
                gaps.append(f"word {word['nom']} ({concept}): "
                            f"missing {', '.join(missing)}")
    # every object of the world has a word, and every word an object
    library = Library.load()
    gaps += counting(lang, library.objects.get("countable", []), counted_cases)
    gaps += spatial(lang, library) + agreement(lang, library) + links(lang, library) + adjectives(lang, library, thing_cases)
    gaps += flashbacks(lang, library) + pronouns(lang) + paired(lang) + talking(lang) + games(lang)
    gaps += skills(lang, library) + pet_names(lang, library) + org_names(lang, library)
    # a scenario a language cannot tell drops out of it silently; one of
    # another language's calendar (`langs`) is not this language's to tell
    gaps += [f"scenario {name}: not supported (a template or a verb is missing)"
             for name, scenario in library.scenarios.items()
             if lang.code in (scenario.langs or [lang.code])
             and not lang.supports(scenario, library.actions)]
    inventory = {o for ids in library.objects.values() for o in ids}
    inventory -= set(library.objects.get("skill", []))      # see skills()
    inventory -= set(library.objects.get("name", []))       # see pet_names()
    inventory -= set(library.objects.get("org", []))        # see org_names()
    gaps += [f"object {o}: no word" for o in sorted(inventory - set(lang.objects))]
    gaps += [f"word {lang.objects[o]['nom']}: object {o} is not in objects.yaml"
             for o in sorted(set(lang.objects) - inventory)]
    genders = {word["gender"] for words in lang.nouns.values() for word in words}
    # a verb key is no case: {V:relieved} only starts like «rel»
    relatives = {case for template in _texts(lang)
                 for role, case, _ in SLOT.findall(template)
                 if role not in ("V", "A") and case.startswith(PRONOUN_CASES)}
    for case in sorted(relatives):
        missing = sorted(genders - set(lang.pronouns.get(case, {})))
        if missing:
            gaps.append(f"pronoun {case}: missing genders {', '.join(missing)}")
    for key, genders in sorted(verbs.items()):
        if key not in lang.verbs:
            gaps.append(f"verb {key}: missing entirely")
            continue
        for tense in sorted(tenses & set(lang.verbs[key])) or ["past"]:
            slot = lang.verbs[key].get(tense)
            if slot is None:
                gaps.append(f"verb {key}: missing tense {tense}")
            elif isinstance(slot, dict):
                absent = sorted(g for g in genders if g not in slot)
                if absent:
                    gaps.append(f"verb {key} ({tense}): missing genders "
                                f"{', '.join(absent)}")
    return gaps


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="")
    a = ap.parse_args()
    codes = [a.lang] if a.lang else Language.available()
    total = 0
    for code in codes:
        gaps = check(code)
        total += len(gaps)
        print(f"{code}: {'all forms present' if not gaps else str(len(gaps)) + ' gaps'}")
        for gap in gaps:
            print("   ", gap)
    raise SystemExit(1 if total else 0)


if __name__ == "__main__":
    main()
