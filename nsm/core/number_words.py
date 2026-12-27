"""Whole numbers said in words, and read back from a text: «двадцять
три», "twenty-three", «veintitrés», «dwadzieścia trzy», from zero to
999 999, in the nominative or, where a language declines its numerals,
in another case: «від сорока», «od trzydziestu siedmiu».

    say(uk, 21_000)            «двадцять одна тисяча»
    say(uk, 37, "gen")         «тридцяти семи»
    say(pl, 22_000)            «dwadzieścia dwa tysiące»
    say(es, 31_000)            «treinta y un mil»
    say(en, 105)               "one hundred and five"
    read(uk, "Від сорока відніми два.")    [40, 2]

Every word is language data, the grammar's `arithmetic.words` beside
`numerals` (1–10): `zero`, `teens`, `tens` and `compound` to a hundred,
`hundreds` and `hundred` past it (`hundreds_before` where a hundred
is said otherwise before more: «deux cent trois»), `thousand` with its forms by the
count's `plural` category, and `cases` for a case other than the
nominative (a case with no `numbers` says them as the nominative does,
and only its thousand otherwise: «на тисячу»). `arithmetic.numbers` says any number to a hundred its own
way («veintitrés»). A language with no `cases` says every case as the
nominative.

`read` finds the numbers a text says in the same words, in order: the
longest phrase first («тридцять один» is 31, not 30 and 1), the parts of
one number in one case («від сорока два» is 40 and 2), a joining word
only where the language's templates put one («treinta y uno»,
"one hundred and five", "twenty-three"), and a form said only before a
thousand («veintiún», «одна») only there.
"""

from __future__ import annotations

import re
from functools import cache

from nsm.core.realize import Language

TOP = 999_999
TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")
SLOT = re.compile(r"\{\w+\}")
ROLES = ("zero", "unit", "teen", "ten", "tenunit", "hundred", "thousand", "lone", "count")


def _words(lang: Language) -> dict:
    return lang.arithmetic["words"]


def _case(lang: Language, case: str) -> dict:
    """The forms of a case other than the nominative; {} for the
    nominative and in a language that does not decline its numerals."""
    return {} if case == "nom" else _words(lang).get("cases", {}).get(case, {})


def _numbers(lang: Language, case: str) -> dict:
    """The numbers 0–19, the tens and the hundreds of a case; {} where
    the case says them as the nominative does («на п'ять», but «на
    тисячу»)."""
    return _case(lang, case).get("numbers", {})


def _thousand(lang: Language, case: str) -> dict:
    """A thousand's forms, alone and its count's, in a case."""
    return _case(lang, case).get("thousand") or _words(lang)["thousand"]


def plural(lang: Language, n: int) -> str:
    """The category a count falls in (`words.plural`): «одна тисяча» —
    one, «дві тисячі» — few, «п'ять тисяч» — other."""
    for category, rule in _words(lang).get("plural", {}).items():
        if n in rule.get("is", ()) or (n % 10 in rule.get("ends", ())
                                       and n % 100 not in rule.get("not", ())):
            return category
    return "other"


def _numeral(lang: Language, n: int) -> str:
    """1–10 from `numerals`, said on its own: by case, then by gender,
    the nominative masculine: «один», "one"."""
    numeral = lang.numerals[str(n)]
    while isinstance(numeral, dict):
        numeral = numeral.get("nom") or numeral["m"]
    return numeral


def _small(lang: Language, r: int, case: str, counting: bool, inner: bool) -> str:
    """1–99. `counting`: the count of a thousand («одна», «veintiún»);
    `inner`: a part of a larger number («dwudziestu jeden»)."""
    w, c, nums = _words(lang), _case(lang, case), _numbers(lang, case)
    count = _thousand(lang, case).get("count", {}) if counting else {}
    if str(r) in count:
        return count[str(r)]
    if nums:
        if inner and r < 10 and str(r) in c.get("units", {}):
            return c["units"][str(r)]
        if str(r) in nums:
            return nums[str(r)]
        tens, units = divmod(r, 10)
        return w["compound"].format(tens=nums[str(tens * 10)],
                                    units=_small(lang, units, case, counting, True))
    if own := lang.arithmetic.get("numbers", {}).get(str(r)):
        return own
    if r <= 10:
        return _numeral(lang, r)
    if r < 20:
        return w["teens"][str(r)]
    tens, units = divmod(r, 10)
    if not units:
        return w["tens"][str(r)]
    return w["compound"].format(tens=w["tens"][str(tens * 10)],
                                units=_small(lang, units, case, counting, True))


def _group(lang: Language, g: int, case: str, counting: bool = False, inner: bool = False) -> str:
    """1–999: the hundreds, then the rest («сто двадцять», «ciento uno»);
    a hundred alone as `tens` says it («cien»)."""
    w, nums = _words(lang), _numbers(lang, case)
    hundreds, r = divmod(g, 100)
    if not hundreds:
        return _small(lang, r, case, counting, inner)
    # `hundreds_before`: a hundred said otherwise before a rest or as a
    # thousand's count («deux cent trois», «deux cent mille», but «deux cents»)
    before = w.get("hundreds_before", {})
    if not r:
        if nums:
            return nums[str(g)]
        if counting and str(g) in before:
            return before[str(g)]
        return w["tens"][str(g)] if g == 100 else w["hundreds"][str(g)]
    head = (nums[str(hundreds * 100)] if nums
            else before.get(str(hundreds * 100)) or w["hundreds"][str(hundreds * 100)])
    return w["hundred"].format(hundreds=head, rest=_small(lang, r, case, counting, True))


def say(lang: Language, n: int, case: str = "nom") -> str:
    """A whole number from 0 to 999 999 in words, in `case`."""
    if not 0 <= n <= TOP:
        raise ValueError(f"{n} is not a number from 0 to {TOP}")
    w, nums = _words(lang), _numbers(lang, case)
    if n == 0:
        return nums["0"] if nums else w["zero"]
    thousands, rest = divmod(n, 1000)
    if not thousands:
        return _group(lang, rest, case)
    said = _thousand(lang, case)
    if thousands == 1:
        head = said["lone"]
    else:
        word = said["forms"].get(plural(lang, thousands)) or said["forms"]["other"]
        head = w["thousand"]["said"].format(count=_group(lang, thousands, case, counting=True),
                                            thousand=word)
    if not rest:
        return head
    join = w["thousand"].get("small") if rest < 100 else None
    return (join or w["thousand"]["rest"]).format(thousands=head,
                                                  rest=_group(lang, rest, case, inner=True))


# --- reading numbers back ------------------------------------------------------

def tokens(text: str) -> tuple[str, ...]:
    return tuple(TOKEN.findall(text.lower()))


def _joiner(template: str, first: str, second: str) -> tuple[str, ...] | None:
    """The words a template puts between two of its slots: «y» in «{tens}
    y {units}», "and" in "{hundreds} and {rest}", "-" in "{tens}-{units}";
    None where it glues them into one word («{units}und{tens}»)."""
    between = template.split("{" + first + "}", 1)[1].split("{" + second + "}", 1)[0]
    if "{" + second + "}" not in template.split("{" + first + "}", 1)[1]:
        between = template.split("{" + second + "}", 1)[1].split("{" + first + "}", 1)[0]
    if re.fullmatch(r"\w*", between):
        return None             # one word, «siebenundzwanzig»: no two words make it
    return tokens(between)


@cache
def lexicon(code: str) -> tuple[dict, dict]:
    """Every word of a number a language says, as tokens, with what it
    is: (value, role, case) entries; and the joining words, by the parts
    they join."""
    lang = Language.load(code)
    w = _words(lang)
    found: dict[tuple, set] = {}

    def add(text: str, value: int, role: str, case: str) -> None:
        found.setdefault(tokens(text), set()).add((value, role, case))

    def role_of(n: int) -> str:
        return ("zero" if n == 0 else "unit" if n < 10 else "teen" if n < 20
                else "ten" if n < 100 and not n % 10 else "tenunit" if n < 100 else "hundred")

    for case in ("nom", *w.get("cases", {})):
        c, nums = _case(lang, case), _numbers(lang, case)
        for n in (0, *range(1, 20), *range(20, 100, 10), *range(100, 1000, 100)):
            add(say(lang, n, case), n, role_of(n), case)
        for n in range(100, 1000, 100):
            add(nums[str(n)] if nums else w["hundreds"][str(n)], n, "hundred", case)
        for n, word in ({} if nums else w.get("hundreds_before", {})).items():
            add(word, int(n), "hundred", case)
        for n, word in c.get("units", {}).items():
            add(word, int(n), "unit", case)
        for n, word in ({} if nums else lang.arithmetic.get("numbers", {})).items():
            add(word, int(n), role_of(int(n)), case)
        said = _thousand(lang, case)
        for n, word in said.get("count", {}).items():
            add(word, int(n), "count", case)
        for word in said["forms"].values():
            add(word, 1000, "thousand", case)
        add(said["lone"], 1000, "lone", case)
    joins = {"compound": _joiner(w["compound"], "tens", "units"),
             "hundred": _joiner(w["hundred"], "hundreds", "rest"),
             "thousand": _joiner(w["thousand"]["rest"], "thousands", "rest"),
             "small": _joiner(w["thousand"].get("small", w["thousand"]["rest"]), "thousands", "rest")}
    return {k: frozenset(v) for k, v in found.items()}, joins


# what may follow each part of a number, and the joining words before it
_NEXT = {
    "ten": {"unit": "compound", "count": "compound", "thousand": None},
    "hundred": {"ten": "hundred", "teen": "hundred", "unit": "hundred", "tenunit": "hundred",
                "count": "hundred", "thousand": None},
    "unit": {"thousand": None}, "teen": {"thousand": None}, "tenunit": {"thousand": None},
    "count": {"thousand": None},
    "thousand": {"hundred": "thousand", "ten": "small", "teen": "small", "unit": "small",
                 "tenunit": "small"},
}
_NEXT["lone"] = _NEXT["thousand"]


def _atoms(lex: dict, toks: tuple, at: int):
    """The phrases that start at `at`, the longest first: (end, entries)."""
    longest = max(map(len, lex))
    for size in range(min(longest, len(toks) - at), 0, -1):
        entries = lex.get(toks[at:at + size])
        if entries:
            yield at + size, entries


def _thousand_at(lex: dict, toks: tuple, at: int, cases: set) -> bool:
    return any(role == "thousand" and case in cases
               for _end, entries in _atoms(lex, toks, at) for _v, role, case in entries)


def read(lang: Language, text: str) -> list[int]:
    """The whole numbers a text says in words, in order."""
    lex, joins = lexicon(lang.code)
    # an elided word before a number is a word of its own: «d'un» says «un»
    # («п'ять» is a number whole)
    firsts = {key[0] for key in lex}
    toks = tuple(t if t in firsts else re.split(r"['’]", t)[-1] for t in tokens(text))
    found: list[int] = []
    i, number = 0, None          # number: [total, group, last role, cases]
    while i < len(toks):
        if number is not None:
            step = _extend(lex, joins, toks, i, number)
            if step:
                i = step
                continue
            found.append(number[0] + number[1])
            number = None
            continue
        if toks[i] not in firsts and (whole := _whole(lang, toks[i])) is not None:
            found.append(whole)                  # «siebenundzwanzig»: a number one word
            i += 1
            continue
        for end, entries in _atoms(lex, toks, i):
            starts = [(v, role, case) for v, role, case in entries
                      if role not in ("thousand", "count")
                      or (role == "count" and _thousand_at(lex, toks, end, {case}))]
            if starts:
                value, role, _case_ = starts[0]
                cases = {case for v, r, case in starts if (v, r) == (value, role)}
                number = ([1000, 0, "lone", cases] if role == "lone"
                          else [0, value, role, cases])
                i = end
                break
        else:
            i += 1
    if number is not None:
        found.append(number[0] + number[1])
    return found


@cache
def _wholes(code: str) -> dict[str, int]:
    """The numbers below a thousand a language says as one word, by it:
    «siebenundzwanzig», «hundertvierundzwanzig»."""
    lang = Language.load(code)
    found = {}
    for n in range(1000):
        said = tokens(say(lang, n))
        if len(said) == 1:
            found.setdefault(said[0], n)
    return found


@cache
def _counts(code: str) -> dict[str, int]:
    """The numbers below a thousand said as one word as a thousand's
    count: «dreihundertein» of «dreihunderteintausend»."""
    lang = Language.load(code)
    found = {}
    for n in range(1, 1000):
        said = tokens(_group(lang, n, "nom", counting=True))
        if len(said) == 1:
            found.setdefault(said[0], n)
    return found


def _whole(lang: Language, token: str) -> int | None:
    """A number said as one word, a thousand inside it too
    («viertausendzweihundert»); None where the word is no number."""
    wholes = _wholes(lang.code)
    if token in wholes:
        return wholes[token]
    said = _thousand(lang, "nom")
    counts = _counts(lang.code)
    for word in sorted({*said["forms"].values(), said["lone"]}, key=len, reverse=True):
        head, mark, tail = token.partition(word)
        if not mark:
            continue
        many = 1 if not head else counts.get(head)
        rest = 0 if not tail else wholes.get(tail)
        if many and rest is not None:
            return many * 1000 + rest
    return None


def _extend(lex: dict, joins: dict, toks: tuple, at: int, number: list) -> int | None:
    """Where the number goes on to, if the words at `at` go on with it
    (and `number` is updated); None if it ends before them."""
    total, group, last, cases = number
    if last == "zero":
        return None
    # the longest phrase that goes on, of any part: «quatre-vingt» before
    # «mille» is a count, not «quatre»
    best = None
    for role, join in _NEXT.get(last, {}).items():
        between = joins.get(join, ()) if join else ()
        if between is None or toks[at:at + len(between)] != between:
            continue
        start = at + len(between)
        for end, entries in _atoms(lex, toks, start):
            fits = {case for value, r, case in entries if r == role and case in cases}
            if not fits:
                continue
            value = next(v for v, r, case in entries if r == role and case in fits)
            if role == "thousand":
                if group == 0 or total:
                    continue
                step = (end, [group * 1000, 0, "thousand", fits])
            elif role == "count" and not _thousand_at(lex, toks, end, fits):
                continue
            else:
                step = (end, [total, group + value, role, fits])
            if best is None or step[0] > best[0]:
                best = step
            break
    if best is None:
        return None
    number[:] = best[1]
    return best[0]
