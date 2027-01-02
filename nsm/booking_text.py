"""Render paired booking plans and independently read the visible waiting list."""
from functools import cache
import random
import re
from string import Formatter

from nsm import booking
from nsm.core import yamlio
from nsm.core.contrast import binding, surface
from nsm.core.realize import LANGS, Language


@cache
def words(code):
    data, = yamlio.loads((LANGS / code / "bookings.yaml").read_text(encoding="utf-8"))
    return data


def _render(code, plan, names, seed, swap):
    data = words(code)

    def choose(kind, who=None, n=0, position=0, **extra):
        choices = data[kind]
        person = {} if who is None else names[who]
        if person:
            choices = choices + data.get(kind + "_" + person["gender"], [])
        fields = {**person, **extra}
        if n:
            fields["space"] = data["space"][n-1]
            if "amount" in data and n <= len(data["amount"]):
                fields["amount"] = data["amount"][n-1]
        rng = random.Random(f"{seed}/{kind}")
        template = choices[(rng.randrange(len(choices)) + position) % len(choices)]
        return template.format(**fields)

    intro = choose("opening", n=plan.seats)
    rules = " ".join((choose("common"), choose("kept"), choose("strict" if plan.strict else "fit")))
    lines = [intro, rules]
    rest = plan.events
    i = 0
    while i < len(rest):
        e = rest[i]
        if (e.kind == "apply" and i+1 != swap and i+1 < len(rest)
                and rest[i+1].kind == "apply"):
            f = rest[i+1]
            lines.append(choose("extra" if i else "dual", e.person, e.count, position=i,
                                other=names[f.person]["gen"], next=names[f.person]["name"],
                                more=data["space"][f.count-1]))
            i += 2
        else:
            lines.append(choose(e.kind if i else "begin", None if e.person == -1 else e.person,
                                e.count, position=i))
            i += 1
    return "\n".join(lines)


@cache
def _people(code):
    people = {i: surface.people(code)[i] for i in binding.cast()}
    if form := words(code).get("possessive"):
        lang = Language.load(code)
        return {i: dict(p, gen=lang._euphonic(form[0].format(**p))) for i, p in people.items()}
    return people


def cast(code, pair, seed):
    key, axis, plans, _ = pair
    salt = f"{seed}/{key.id}/{axis}/{plans[0].structure()}"
    rng = random.Random(salt)
    names = [_people(code)[i] for i in rng.sample(binding.cast(), 5)]
    return names, salt


def render(code, pair, seed):
    _, _, plans, queries = pair
    names, salt = cast(code, pair, seed)
    rng = random.Random(f"questions/{salt}")
    data = words(code)
    questions = []
    reverse = rng.randrange(2)
    for index, (kind, person) in enumerate(queries):
        if index == 0 and reverse:
            kind = "waiting"
        questions.append((kind, person, rng.choice(data[kind]).format(**names[person])))
    result = []
    swap = next((i for i, (a, b) in enumerate(zip(plans[0].events, plans[1].events, strict=True))
                 if a.person != b.person), None)
    for plan in plans:
        final = booking.play(plan)[-1]
        body = _render(code, plan, names, salt, swap)
        turns = []
        for kind, person, question in questions:
            if kind == "free":
                answer = f"{final.free}."
            else:
                found = person in dict(final.wait if kind == "waiting" else final.booked)
                answer = Language.load(code).answers["yes" if found else "no"]
            turns.append((question, answer))
        result.append((body, turns))
    return result


@cache
def _grammar(code):
    data = words(code)
    people = _people(code).values()
    fields = {slot: {p[case]: p["name"] for p in people}
              for slot, case in (("name", "name"), ("next", "name"), ("gen", "gen"), ("other", "gen"))}
    for slot in ("space", "more", "amount"):
        fields[slot] = {phrase: n for n, phrase in enumerate(data.get("space" if slot == "more" else slot, ()), 1)}
    if any(len(fields[k]) != len(people) for k in ("name", "gen")):
        raise ValueError(f"{code}: the cast contains an ambiguous name")
    grammar = {}
    for key, forms in data.items():
        if key in ("space", "amount", "possessive"):
            continue
        kind = key.split("_")[0]
        for form in forms:
            pattern = ""
            for literal, slot, *_ in Formatter().parse(form):
                pattern += re.escape(literal)
                if slot:
                    pattern += f"(?P<{slot}>" + "|".join(map(re.escape, fields[slot])) + ")"
            grammar.setdefault(kind, []).append(re.compile(pattern))
    return grammar, fields


def _read(code, kinds, line):
    grammar, fields = _grammar(code)
    matches = [(k, m) for k in kinds for g in grammar[k] if (m := g.fullmatch(line))]
    if len(matches) != 1:
        raise ValueError(f"unreadable clause {line}")
    kind, match = matches[0]
    return kind, {k: fields[k][v] for k, v in match.groupdict().items()}


def solve(code, text, question):
    """Rebuild a ledger by names. Compute confirmations against total capacity."""
    opening, rules, first, *rest = text.splitlines()
    capacity = _read(code, ["opening"], opening)[1]["space"]
    prefixes = [f"{p} {k} " for p in words(code)["common"] for k in words(code)["kept"]
                if rules.startswith(f"{p} {k} ")]
    if len(prefixes) != 1:
        raise ValueError("missing booking terms")
    rule, _ = _read(code, ["strict", "fit"], rules[len(prefixes[0]):])
    start, pair = _read(code, ["dual", "begin"], first)
    steps = [("apply", pair.get("name", pair.get("gen")), pair["space"])]
    if start == "dual":
        steps.append(("apply", pair.get("next", pair.get("other")), pair["more"]))
    for line in rest:
        kind, params = _read(code, ["apply", "withdraw", "reduce", "release", "extra"], line)
        name = params.get("name", params.get("gen"))
        if kind == "extra":
            steps.extend([("apply", name, params["space"]),
                          ("apply", params.get("next", params.get("other")), params["more"])])
        else:
            steps.append((kind, name, params.get("space", params.get("amount", 0))))
    sizes, allocated, seen = {}, set(), set()
    for kind, who, n in steps:
        if kind == "apply" and who not in seen and 2 <= n <= 5:
            seen.add(who)
            sizes[who] = n
        elif kind == "withdraw" and who in sizes:
            del sizes[who]
            allocated.discard(who)
        elif kind == "reduce" and who in sizes and 2 <= n < sizes[who]:
            sizes[who] = n
        elif kind == "release" and len(sizes) > len(allocated) and 1 <= n <= 3:
            capacity += n
        else:
            raise ValueError("impossible booking edit")
        # A confirmed group keeps its seats, even if an earlier applicant is waiting.
        for person in sizes:
            if person in allocated:
                continue
            if sum(sizes[p] for p in allocated) + sizes[person] <= capacity:
                allocated.add(person)
            elif rule == "strict":
                break
    kind, fields = _read(code, ["waiting", "booked", "free"], question)
    if kind == "free":
        return f"{capacity - sum(sizes[p] for p in allocated)}."
    target = fields.get("name", fields.get("gen"))
    if target not in sizes:
        raise ValueError("question about an inactive request")
    yes = (target in allocated) == (kind == "booked")
    return Language.load(code).answers["yes" if yes else "no"]


def check(code, rows):
    if len(rows) != 2 or sum(a != b for a, b in zip(rows[0][0].splitlines(),
                                                   rows[1][0].splitlines(), strict=True)) != 1:
        raise ValueError("expected exactly one changed passage")
    for body, turns in rows:
        if len(turns) != 2 or len({q for q, _ in turns}) != 2:
            raise ValueError("expected two distinct questions")
        for q, a in turns:
            if solve(code, body, q) != a:
                raise ValueError("incorrect booking answer")
    for i, ((q, a), (other, b)) in enumerate(zip(rows[0][1], rows[1][1], strict=True)):
        if q != other or (a == b) != (i == 1):
            raise ValueError("expected one changed and one stable answer")
