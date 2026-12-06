"""Аудит: чи має кожна мова всі форми, яких просять шаблони.

Словник крихітний, тому вимога сувора: кожне ім'я та кожне поняття
мусить мати всі відмінки, які взагалі трапляються в шаблонах, а кожне
дієслово — усі роди для кожного вжитого часу. Тоді жодна нова схема не
натрапить на порожнє місце.

    python -m nsm.audit            # усі мови
    python -m nsm.audit --lang pl
"""

from __future__ import annotations

import argparse
import re
import sys

from nsm.core.realize import Language

# ролі, які завжди заповнює особа; решта — річ або поняття
PERSON_ROLES = {"agent", "experiencer", "addressee", "recipient", "holder", "other"}
PLACE_ROLES = {"place"}          # їх заповнює лише поняття-місце
SLOT = re.compile(r"\{(\w+):(\w+)")
VERB = re.compile(r"\{V:(\w+):(\w+)\}")


def needs(lang: Language) -> tuple[set[str], set[str], set[str], dict[str, set[str]]]:
    """Що саме просять шаблони: відмінки для осіб, для речей, роди дієслів.

    Вимоги виводяться з ролей, а не «усе для всіх»: підметом дієслова
    буває або особа (чоловічий і жіночий рід), або річ (рід поняття
    цієї мови), і зайвого ми не вимагаємо.
    """
    person_cases, thing_cases, place_cases = set(), set(), set()
    thing_genders = {word["gender"] for words in lang.nouns.values()
                     for word in words}
    verbs: dict[str, set[str]] = {}
    for template in (v for found in lang.templates.values()
                     for v in ([found] if isinstance(found, str) else found)):
        for role, case in SLOT.findall(template):
            if role == "V":
                continue
            bucket = (person_cases if role in PERSON_ROLES else
                      place_cases if role in PLACE_ROLES else thing_cases)
            bucket.add(case)
        for key, role in VERB.findall(template):
            genders = {"m", "f"} if role in PERSON_ROLES else thing_genders
            verbs.setdefault(key, set()).update(genders)
    person_cases.add(lang.answers.get("at_case", "nom"))
    return person_cases, thing_cases, place_cases, verbs


def unlisted(lang: Language) -> list[str]:
    """Ролі, з якими шаблон вживає дієслово, а `combines` про них мовчить.

    Метадані молекули мають бути правдою про її вжиток, інакше вони
    старіють мовчки: `say` з роллю `other` з'явився разом із «чув, що
    сказала Оля», і жоден інший чек цього б не помітив.
    """
    gaps = set()
    for template in (v for found in lang.templates.values()
                     for v in ([found] if isinstance(found, str) else found)):
        for key, role in VERB.findall(template):
            listed = {pair.partition(":")[0].strip()
                      for pair in lang.combines.get(key, "").split(",")}
            if role not in listed:
                gaps.add(f"{key} вживається з роллю «{role}», а combines її не знає")
    return sorted(gaps)


def check(code: str) -> list[str]:
    lang = Language.load(code)
    person_cases, thing_cases, place_cases, verbs = needs(lang)
    tenses = {"past", "pres"}
    gaps: list[str] = unlisted(lang)

    for person in lang.names:
        missing = sorted(c for c in person_cases if c not in person and c != "nom")
        if missing:
            gaps.append(f"ім'я {person['name']}: нема {', '.join(missing)}")
    for concept, words in lang.nouns.items():
        wanted = place_cases if concept == "home" else thing_cases
        for word in words:
            missing = sorted(c for c in wanted if c not in word and c != "nom")
            if missing:
                gaps.append(f"слово {word['nom']} ({concept}): "
                            f"нема {', '.join(missing)}")
    for key, genders in sorted(verbs.items()):
        if key not in lang.verbs:
            gaps.append(f"дієслово {key}: нема зовсім")
            continue
        for tense in sorted(tenses & set(lang.verbs[key])) or ["past"]:
            slot = lang.verbs[key].get(tense)
            if slot is None:
                gaps.append(f"дієслово {key}: нема часу {tense}")
            elif isinstance(slot, dict):
                absent = sorted(g for g in genders if g not in slot)
                if absent:
                    gaps.append(f"дієслово {key} ({tense}): нема родів "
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
        print(f"{code}: {'усі форми на місці' if not gaps else str(len(gaps)) + ' прогалин'}")
        for gap in gaps:
            print("   ", gap)
    raise SystemExit(1 if total else 0)


if __name__ == "__main__":
    main()
