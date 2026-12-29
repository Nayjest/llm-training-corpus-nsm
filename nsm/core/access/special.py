"""Adapters for the finite tables. Keep model-specific assumptions local."""

from itertools import combinations
from math import prod

from nsm.core import (calendar, estimate, explain, geography, history, infer, meaning,
                      measure, people, science, steps)
from nsm.lexicon import senses


def calendar_facts(db):
    lang = db.lang
    for kind in ("days", "months", "seasons"):
        values = lang.calendar[kind]["nom"]
        keys = [db.label(f"{kind}:{i}", word) for i, word in enumerate(values)]
        db.group("calendar", kind, keys, "calendar")
        for i, key in enumerate(keys):
            db.add("calendar", "calendar", "next", key, keys[(i + 1) % len(keys)])
            if kind == "months":
                db.add("calendar", "calendar", "season", key, f"seasons:{calendar.season(i)}")
        db.add("calendar", "calendar", "size", kind, len(values))
    for k, factors in estimate.FACTS.items():
        db.add("estimate", "time", "estimate", db.label(k, lang.estimate["facts"][k]), prod(factors))
    for k, year in history.EVENTS.items():
        event = db.label("event:" + k, lang.history["events"][k]["noun"])
        db.add("history", "history", "year_of", event, year)
    for a, b in combinations(history.EVENTS, 2):
        x, y = sorted((a, b), key=history.EVENTS.get)
        if history.EVENTS[x] != history.EVENTS[y]:
            db.add("history", "history", "earlier_event", "event:" + x, "event:" + y)


def places(db):
    geo = db.lang.geography
    for key in ("cities", "countries", "rivers", "languages", "continents", "seas"):
        for k, v in geo[key].items():
            # A sea and a colour may have the same ID.
            db.label(f"{key}:{k}", v.get("nom", v.get("in")) if isinstance(v, dict) else v)
        if key in ("cities", "countries", "rivers"):
            db.group("geography", key, (f"{key}:{k}" for k in geo[key]), "geography")
    db.catalog["coordinates"] = list(geography.COORDS.items())
    # No transitive extension beyond the longitude cutoff used by lies().
    raw = geography.world()
    basic = [f for f in raw if f[0] not in geography.AXES]
    types = {"capital": ("cities", "countries"), "continent": ("countries", "continents"),
             "speaks": ("countries", "languages"), "flows": ("rivers", "cities"),
             "into": ("rivers", "seas")}
    for rel, a, b in sorted(infer.closure(basic, geography.RULES) | raw):
        x, y = types.get(rel, ("cities", "cities"))
        if rel in ("speaks", "continent") and a in geography.COORDS:
            x = "cities"
        if rel == "flows" and b in geography.CAPITAL:
            y = "countries"
        db.add("geography" if (rel, a, b) in raw else "geo_chain", "geography", rel,
               f"{x}:{a}", f"{y}:{b}")


def world(db):
    lang = db.lang
    facts = [science.Fact(r, a) for r in ("alive", "not_alive") for a in science.WORLD[r]]
    facts += [science.Fact("made_of", a, b) for a, b in science.MADE_OF.items()]
    facts += [science.Fact("trait", "", b) for b in science.TRAITS]
    facts += [science.Fact("behavior", "", b) for b in science.BEHAVES]
    for r, a, b in sorted(science.known(tuple(facts))):
        db.add("science", "science", "science_" + r.replace(" ", "_"), a, "sci_" + b)
    for k, n in {**measure.SHAPES, "rectangle": 4}.items():
        db.add("measure", "mathematics", "corners", k, n)
    for axis, keys in measure.ORDERS.items():
        for a, b in combinations(keys, 2):
            db.add("measure", "shape", axis, a, b)
    for a, b in explain.RULES:
        clause = lang.access.get("consequence", {}).get(b, lang.explain["clauses"][b])
        db.add("explain", "nature", "when", db.label("when:" + a, lang.explain["starts"][a]),
               db.label("then:" + b, clause))
    for job in people.WORKS:
        db.add("jobs", "work", "job", job, db.label("job:" + job, lang.people["doing"][job]))
    for task, actions in steps.TASKS.items():
        goal = db.label("task:" + task, lang.steps["tasks"][task]["goal"])
        for s in actions:
            key = db.label(f"step:{task}:{s.id}", steps.do(lang, task, s.id))
            db.add("steps", "work", "step", goal, key)
            if s.tool:
                forms = lang.steps["tools"][s.tool]
                tool = db.label("tool:" + s.tool, forms.get("nom") or forms["a"])
                db.add("steps", "work", "tool", key, tool)
            for before in s.needs:
                db.add("steps", "work", "requires", key, f"step:{task}:{before}")


def supplement(db):
    data = infer.domain("access")
    cards = meaning.concepts().cards

    def area(k):
        return cards[k].area if k in cards else "general"

    for k, n in data["counts"].items():
        db.add("anatomy", "body", "count", k, n)
    for field, r in (("classes", "is"), ("parts", "part")):
        for parent, items in data[field].items():
            for child in items:
                db.add("access", area(parent), r, child, parent)
    for r, pairs in data["pairs"].items():
        for a, b in pairs:
            db.add("access", area(a), r, a, b)
    for k, items in data["sets"].items():
        db.group(area(items[0]), k, items)
    triples = {(f.relation, f.subject, f.value) for f in db.facts
               if f.relation in ("is", "part") and f.key not in db.blocked}
    for r, a, b in sorted(infer.closure(triples, infer.rules("access")) - triples):
        db.add("chain", area(b), r, a, b)
    for k in db.lang.access.get("groups", {}):
        if k not in db.groups:
            members = db.inverse["is", k].copy()
            members.difference_update(data["general_terms"].get(k, ()))
            db.group(area(k), k, sorted(members))
    for k, forms in db.lang.access.get("prime", {}).items():
        db.labels.setdefault(k, forms[0])
        db.add("primes", "primes", "example", db.label("prime:" + k, forms[0]),
               db.label("usage:" + k, forms[1]))
    for k, texts in db.lang.access["situations"].items():
        for i, t in enumerate(texts):
            db.add("judgment", "ethics", "evaluate", "prime:" + k, db.label(f"case:{k}:{i}", t))


def specialize(db):
    for k, w in senses.words(db.lang.code).items():
        db.labels.setdefault(k, w.word)
    calendar_facts(db)
    places(db)
    world(db)
    supplement(db)
    for k, w in db.lang.access.get("labels", {}).items():
        db.labels.setdefault(k, w)
    for f in db.facts:
        if f.value.isdecimal():
            db.label(f.value, f.value)
        if not db.labels.get(f.subject) and f.relation != "size" or (
                f.relation != "member" and not db.labels.get(f.value)):
            db.blocked.setdefault(f.key, "no local term")
