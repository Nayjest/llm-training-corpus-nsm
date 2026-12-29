"""Answer a query from its positive evidence or an explicit exclusion."""

from math import prod

from nsm.core import estimate, geography, meaning
from nsm.core.realize import listed
from .plan import exclusions


def stop(value):
    return meaning.upper_first(value) + ("" if value.endswith((".", "!", "?")) else ".")


def sentence(text):
    return text.replace("[", "").replace("]", "")


def solve(db, query):
    facts = query.facts
    f = facts[0]
    mode, args = query.mode, query.args
    value = db.labels.get(f.value, "")
    spec = db.lang.access["special"]
    if mode == "forward" or mode == "via":
        return stop(value)
    if mode == "back":
        return stop(db.labels[f.subject])
    if mode == "explain":
        return db.labels["def:" + f.subject + ":0"]
    if mode == "sentence":
        return sentence(value)
    if mode == "blank":
        return value.split("[")[1].split("]")[0] + "."
    if mode == "mask":
        start, length = args
        return value[start:start + length] + "."
    if mode in ("list", "ordered", "filter"):
        names = [db.labels[t.subject] for t in facts]
        return stop(listed(names, spec["and"][0]))
    if mode == "number":
        return str(int(value)) + "."
    if mode == "cardinal":
        gender = "f" if f.subject in db.lang.access["feminine"] else "m"
        return stop(db.lang.numeral(int(value), gender, "nom"))
    if mode == "product":
        return str(int(value) * args[0]) + "."
    if mode == "estimate":
        return str(prod(estimate.FACTS[f.subject])) + "."
    if mode == "larger":
        larger = max(facts, key=lambda x: int(x.value))
        return stop(db.lang.access["parts"][larger.subject][1])
    if mode == "contrast":
        return " ".join(sentence(db.labels[t.value]) for t in facts)
    if mode == "direction":
        keys = {db.labels[k]: k.split(":")[1] for k in (f.subject, f.value)}
        result = geography.lies(f.relation, keys[args[0]], keys[args[1]])
    elif mode == "equals":
        result = f.value == args[0]
    elif mode in ("category", "possible"):
        states = {True if x.value == args[0] else False if exclusions().get(x.value) == args[0] else None
                  for x in facts}
        result = states.pop() if len(states) == 1 else None
    else:
        raise ValueError(mode)
    return spec["truth"][2 if result is None else int(not result)]
