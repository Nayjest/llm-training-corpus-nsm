"""What a record's thinking says, and questions in wordings no record uses.

`thought(family, lang, r, q)` gives the sentences a model writes before
the answer: the facts the answer is built from, each in the record's own
grammar, and what follows from them on the way. A sentence is a fact the
text tells (said again), or one that follows from the ones before it:

- relation, births: each told fact along the path between the two, said
  in the order of the path, and after two of them what they give
  («Kalyn was born before Calvin. Calvin was born before Jay.»);
- relation, kin: the told facts along the path;
- logic: what is told of the person, then each fact a premise gives
  («Kate is on a football team. Kate has a dog.»);
- people: the bosses up the chain, the ties along the path, and the
  years as sums in digits («29 + 1 = 30; 30 + 3 = 33»);
- mind: the events one's belief comes from: the last move they saw (or
  were told of), and their leaving before the next.

`novel(lang, family, r, q)` asks a question again in a wording of this
file (English and Ukrainian), with the record's own answer; None where it
has none. They test whether thinking carries to a question said another
way. They are test items only and never trained.
"""

from __future__ import annotations

from dataclasses import replace

from nsm.core import logic, mind, people, relation
from nsm.core.names import person
from nsm.core.realize import capitalized

THINK, END = "<think>", "</think>"


def _stop(s: str) -> str:
    s = s.strip()
    return s if s.endswith((".", "!", "?")) else s + "."


# --- the thinking -------------------------------------------------------------

def _born_fact(lang, r, x: int, y: int) -> str:
    """x was born before or after y, as the order of births has it."""
    order = relation.order(r)
    what = "before" if (x, y) in order else "after"
    return _stop(relation.fact(lang, r, relation.Fact(x, y, what, 0)))


def _relation(lang, r, q) -> list[str]:
    from experiments.text_thinking.hops import relation_path
    path = relation_path(r, q)
    if r.kind.startswith("born"):
        out = []
        for i in range(1, len(path)):
            out.append(_born_fact(lang, r, path[i - 1], path[i]))
            if i >= 2 and i < len(path) - 1:
                out.append(_born_fact(lang, r, path[0], path[i]))
        return out
    told = {frozenset((f.a, f.b)): f for f in r.facts}
    return [_stop(relation.fact(lang, r, replace(told[frozenset((path[i - 1], path[i]))], form=0)))
            for i in range(1, len(path))]


def _logic(lang, r, q) -> list[str]:
    from experiments.text_thinking.hops import logic_chain
    return [_stop(logic.fact(lang, r, logic.Fact(q.who, p, yes, 0))) for p, yes in logic_chain(r, q)]


def _manages(lang, r, boss: int, k: int) -> str:
    g = lang.people
    return _stop(lang.fill(g["manage"].format(list=people.managing(lang, r, [k]),
                                              **people._slots(lang, r, boss))))


def _people(lang, r, q) -> list[str]:
    k = q.kind
    if r.kind == "boss":
        if k == "above":
            up, below, out = people.above(r, q.a), q.a, []
            for b in up:
                out.append(_manages(lang, r, b, below))
                below = b
            return out
        if k == "is_above":
            up, below, out = people.above(r, q.b), q.b, []
            for b in up[:up.index(q.a) + 1]:
                out.append(_manages(lang, r, b, below))
                below = b
            return out
        if k == "boss":
            return [_manages(lang, r, r.bosses[q.a], q.a)]
        if k == "manages":
            return [_manages(lang, r, q.a, x) for x in people.managed(r, q.a)]
        if k == "same_boss":
            return [_manages(lang, r, r.bosses[x], x) for x in (q.a, q.b) if r.bosses[x] >= 0]
    if r.kind == "place":
        from experiments.text_thinking.hops import _path
        path = _path([(t.a, t.b) for t in r.ties], q.a, q.b)
        ties = {frozenset((t.a, t.b)): t for t in r.ties}
        out = []
        for i in range(1, len(path)):
            t = ties[frozenset((path[i - 1], path[i]))]
            out.append(lang.fill(lang.people["ties"][t.shared].format(**people._slots(lang, r, t.a, t.b))))
        return out
    p = r.people
    if r.kind == "couple":
        c = r.couple
        if k == "age_child" and c.chain:
            mid = p[q.a].age + c.wed
            return [f"{p[q.a].age} + {c.wed} = {mid}; {mid} + {c.born - c.wed} = {mid + c.born - c.wed}"]
        if k == "age_child":
            return [f"{p[q.a].age} + {c.born} = {p[q.a].age + c.born}"]
        if k == "age_wed":
            return [f"{p[q.a].age} + {c.wed} = {p[q.a].age + c.wed}"]
        if k == "span":
            return [f"{c.wed} + {c.born - c.wed} = {c.born}"]
        if k == "between":
            hi, lo = max(c.born, c.wed), min(c.born, c.wed)
            return [f"{hi} - {lo} = {hi - lo}"]
    if k == "older" or k == "born":
        hi, lo = max(p[q.a].age, p[q.b].age), min(p[q.a].age, p[q.b].age)
        if k == "born":
            return [f"{p[q.a].age} - {p[q.b].age} = {p[q.a].age - p[q.b].age}"]
        return [f"{hi} - {lo} = {hi - lo}"]
    if k == "later":
        return [f"{p[q.a].age} + {q.n} = {p[q.a].age + q.n}"]
    if k == "ago":
        return [f"{p[q.a].age} - {q.n} = {p[q.a].age - q.n}"]
    return []


def _seen(r, a: int) -> tuple[int | None, int | None]:
    """The event a's belief comes from (the last put or move a saw, or a
    telling to a), and a's first leaving after it, if any."""
    present, source, left = set(range(len(r.people))), None, None
    for i, e in enumerate(r.events):
        if e.kind == "leave":
            present.discard(e.who)
            if e.who == a and left is None:
                left = i
        elif e.kind == "back":
            present.add(e.who)
        elif e.kind in ("put", "move") and a in present:
            source, left = i, None
        elif e.kind == "tell" and e.to == a:
            source, left = i, None
    return source, left


def _nested(r, a: int, b: int) -> int | None:
    """The event that last set what a thinks b believes."""
    present, source = set(range(len(r.people))), None
    for i, e in enumerate(r.events):
        if e.kind == "leave":
            present.discard(e.who)
        elif e.kind == "back":
            present.add(e.who)
        elif e.kind in ("put", "move") and a in present and b in present:
            source = i
        elif e.kind == "tell" and {e.who, e.to} == {a, b}:
            source = i
    return source


def _mind(lang, r, q) -> list[str]:
    def said(i):
        return _stop(capitalized(mind.event(lang, r, r.events[i])))
    last_move = max(i for i, e in enumerate(r.events) if e.kind in ("put", "move"))
    if q.kind == "where":
        return [said(last_move)]
    if q.kind in ("look", "knows"):
        source, left = _seen(r, q.a)
        out = [said(i) for i in (source, left) if i is not None]
        if q.kind == "knows" and source != last_move:
            out.append(said(last_move))
        return out
    if q.kind == "thinks":
        i = _nested(r, q.a, q.b)
        return [said(i)] if i is not None else []
    return []


def thought(family: str, lang, r, q) -> list[str]:
    said = {"relation": _relation, "logic": _logic, "people": _people, "mind": _mind}[family](lang, r, q)
    return [lang.fill(s) for s in said]


def think_line(sentences: list[str], answer: str) -> str:
    """The answer line with its thinking: «<think>… …</think> Answer.»"""
    return f"{THINK}{' '.join(sentences)}{END} {answer}"


def answer_of(line: str) -> str:
    """What a model wrote, without its thinking."""
    if END in line:
        return line.split(END, 1)[1].strip()
    return line.strip()


# --- questions in wordings no record uses -------------------------------------

NOVEL = {
    "en": {
        "was_before": "Did {a[nom]} come into the world before {b[nom]}?",
        "earlier": "Of {a[nom]} and {b[nom]}, who has lived longer?",
        "kin_ask": "What is {a[nom]} to {b[nom]} in their family?",
        "logic": "Is it true that {fact}?",
        "above": "Who are all of {a[gen]} bosses, near and far?",
        "is_above": "Is {b[nom]} among the people {a[nom]} is in charge of, directly or not?",
        "same": "Is it true that {a[nom]} and {b[nom]} live in one {place}?",
        "age_child": "How many years old was {a[nom]} at the birth of their child?",
        "age_wed": "How many years old was {a[nom]} at the wedding?",
        "where": "In what place is {thing[nom]} at the moment?",
        "look": "In what place is {a[nom]} going to search for {thing[nom]}?",
        "knows": "Is {a[nom]} aware of where {thing[nom]} is?",
        "thinks": "Where does {a[nom]} expect {b[nom]} to search for {thing[nom]}?",
        "places": {"country": "country", "town": "town", "street": "street", "building": "building"},
    },
    "uk": {
        "was_before": "Чи {came} {a[nom]} на світ раніше за {b[obj]}?",
        "came": {"m": "з'явився", "f": "з'явилася"},
        "earlier": "Хто з цих двох має більше років: {a[nom]} чи {b[nom]}?",
        "kin_ask": "Ким {a[nom]} є {b[dat]} по родині?",
        "logic": "Чи правда, що {fact}?",
        "above": "Хто всі начальники {a[gen]}, ближчі й дальші?",
        "is_above": "Чи підпорядковується {b[nom]} {a[dat]} — прямо чи через когось?",
        "same": "Чи правда, що {a[nom]} і {b[nom]} живуть {place}?",
        "age_child": "Скільки років виповнилося {a[dat]} на час народження дитини?",
        "age_wed": "Скільки років виповнилося {a[dat]} на час весілля?",
        "where": "У якому місці {thing[nom]} зараз?",
        "look": "У якому місці {a[nom]} шукатиме {thing[acc]}?",
        "knows": "Чи відомо {a[dat]}, де {thing[nom]}?",
        "thinks": "Де, як гадає {a[nom]}, {b[nom]} шукатиме {thing[acc]}?",
        "places": {"country": "в одній країні", "town": "в одному місті", "street": "на одній вулиці",
                   "building": "в одному будинку"},
    },
}


def novel(lang, family: str, r, q, gold: str) -> tuple[str, str] | None:
    """(question, answer) in a wording of NOVEL, or None."""
    t = NOVEL.get(lang.code)
    if t is None:
        return None
    if family == "relation" and r.kind.startswith("born") and q.kind in ("was_before", "earlier"):
        slots = relation._slots(lang, r, q.a, q.b)
        if "came" in t:
            slots["came"] = t["came"][r.genders[q.a]]
        return lang.fill(t[q.kind].format(**slots)), gold
    if family == "relation" and q.kind == "kin_ask":
        value = relation.answer(r, q)
        return (lang.fill(t["kin_ask"].format(**relation._slots(lang, r, q.a, q.b))),
                relation.said(lang, r, replace(q, form=0), value))
    if family == "logic" and q.who >= 0:
        fact = logic.fact(lang, r, logic.Fact(q.who, q.pred, True, 0)).strip().rstrip(".")
        return lang.fill(t["logic"].format(fact=fact)), gold
    if family == "people" and r.kind == "boss" and q.kind in ("above", "is_above"):
        return lang.fill(t[q.kind].format(**people._slots(lang, r, q.a, q.b))), gold
    if family == "people" and r.kind == "place" and q.kind == "same":
        return lang.fill(t["same"].format(place=t["places"][q.what],
                                          **people._slots(lang, r, q.a, q.b))), gold
    if family == "people" and r.kind == "couple" and q.kind in ("age_child", "age_wed"):
        return lang.fill(t[q.kind].format(**people._slots(lang, r, q.a))), gold
    if family == "mind" and r.kind == "moved" and q.kind in ("where", "look", "knows", "thinks"):
        return lang.fill(t[q.kind].format(**mind._slots(lang, r, q.a, q.b))), gold
    return None
