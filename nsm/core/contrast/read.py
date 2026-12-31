"""Parse visible prompts. No scene, planned answer, seed or previous reply is an input."""
from functools import cache, lru_cache
import re
from string import Formatter

from nsm.core import mind
from nsm.core.dialogue.words import spelling
from nsm.core.realize import Language
from .surface import GOODS, noun, people, subjects, words

OPEN = ("stock", "row", "visit", "arrivals", "wiring")
ACTIONS = ("give", "fulfilled", "plan", "imagine", "refund", "west", "east", "press")
ROOM = ("together", "put", "move", "leave", "back", "tell")
CASES = dict(a="name", b="name", c="name", ag="gen", bg="gen", ad="dat", bd="dat")


def template_keys(code, key):
    if key in words(code):
        yield "", words(code)[key]
    else:
        for gender in ("m", "f"):
            yield gender, words(code)[key+"_"+gender]


@cache
def names(code, case):
    return {p[case]: p for p in people(code)}


def compile_line(code, line):
    parts = []
    seen = set()
    for literal, slot, *_ in Formatter().parse(spelling(code, line)):
        parts.append(re.escape(literal))
        if slot:
            pattern = (r"\d+" if slot in "xyzijuv" else r"(?:[01]\d|2[0-3]):[0-5]\d"
                       if slot in ("s", "t") else r".+?")
            if slot == "when":
                # The next slot can be a name. Keep a multi-word comparison intact.
                pattern = "|".join(re.escape(spelling(code, phrase)) for key in ("earlier", "later")
                                   for phrase in words(code)[key])
            parts.append(f"(?P={slot})" if slot in seen else f"(?P<{slot}>{pattern})")
            seen.add(slot)
    return re.compile("".join(parts) + r"(?= |$)")


@cache
def rules(code, keys):
    g = Language.load(code).mind
    for_things = g["things"]
    lines = []
    for key in keys:
        if key == "together":
            joined = "{a}, {b} " + g["and"] + " {c}"
            options = [("", [g[key].format(list=joined)])]
        elif key in ROOM:
            options = [(gender, [text]) for gender, text in g[key].items()]
        else:
            options = template_keys(code, key)
        for gender, variants in options:
            for variant in variants:
                for thing in (for_things if "{thing[" in variant else [""]):
                    literal = re.sub(r"\{thing\[(\w+)\]\}", lambda m: for_things[thing][m[1]], variant)
                    literal = literal.replace("{a[nom]}", "{a}").replace("{b[nom]}", "{b}")
                    literal = literal.replace("{b[dat]}", "{bd}").replace("{in}", "{loc}")
                    lines.append((key, gender, thing, compile_line(code, literal)))
    return lines


def parse(code, keys, text, whole=False):
    for key, gender, thing, pattern in rules(code, keys):
        match = pattern.fullmatch(text) if whole else pattern.match(text)
        if not match:
            continue
        slots = {}
        for k, v in match.groupdict().items():
            if k in CASES:
                who = names(code, CASES[k]).get(v)
                if not who:
                    break
                slots[k[0]] = who["name"]
            elif k in ("loc", "into"):
                g = Language.load(code).mind
                form = "in" if k == "loc" else k
                slots["place"], = [p for p, forms in g["places"].items() if spelling(code, forms[form]) == v]
            else:
                slots[k] = int(v) if v.isdigit() else v
        else:
            if gender:
                feminine = all(names(code, "name")[slots[s]]["gender"] == "f" for s in subjects(key))
                if feminine != (gender == "f"):
                    continue
            if thing:
                slots["thing"] = thing
            return key, slots, text[match.end():].lstrip()
    raise ValueError(f"{code}: unreadable clause {text!r}")


def accounts(lang, code, stock, text):
    start = {stock["a"]: stock["x"], stock["b"]: stock["y"]}
    if (len(start) != 2 or min(start.values()) < 1 or
            stock["unit"] not in {noun(lang, obj, stock["x"]) for obj in GOODS}):
        raise ValueError(stock)
    mode, d, rest = parse(code, ("give", "fulfilled", "plan", "imagine"), text)
    a, b, amount = d["a"], d["b"], d["z"]
    if {a, b} != start.keys() or not 0 < amount <= start[a]:
        raise ValueError(d)
    net = amount if mode in ("give", "fulfilled") else 0
    if rest:
        _, refund, _ = parse(code, ("refund",), rest, True)
        if (refund["a"], refund["b"]) != (b, a) or not 0 < refund["z"] <= net:
            raise ValueError(refund)
        net -= refund["z"]
    result = {("total",): sum(start.values())}
    for p, sign in ((a, -1), (b, 1)):
        result["initial", p] = start[p]
        result["now", p] = start[p] + sign*net
        if mode == "imagine":
            result["imagined", p] = start[p] + sign*amount
    if mode in ("fulfilled", "plan"):
        result["acted",] = bool(net)
    return result


def complements(result, candidates, **excluded):
    """Resolve a negative by eliminating the named extremum, never by flipping a label."""
    for key, value in excluded.items():
        remaining, = set(candidates) - {value}
        result["not_"+key,] = result["exclude_"+key,] = remaining


def line(code, first, text):
    before = {first["a"]: first["x"], first["b"]: first["y"]}
    now = before.copy()
    for _ in range(2):
        k, d, text = parse(code, ("east", "west"), text)
        if d["a"] not in now or not d["z"]:
            raise ValueError(d)
        now[d["a"]] += d["z"] if k == "east" else -d["z"]
    if text or len(set(before.values())) != 2 or len(set(now.values())) != 2:
        raise ValueError("ambiguous row")
    result = {("position", p): x for p, x in now.items()}
    for prefix, row in (("", now), ("was_", before)):
        result[prefix+"left",], result[prefix+"right",] = sorted(row, key=row.get)
    complements(result, now, left=min(now, key=now.get), right=max(now, key=now.get))
    return result


def minute(s):
    return int(s[:2])*60 + int(s[3:])


def clock(t):
    return "%02d:%02d" % divmod(t, 60)


def visits(code, d, text):
    if "x" not in d:
        _, spans, text = parse(code, ("stays",), text, True)
        durations = {spans["a"]: spans["x"], spans["b"]: spans["y"]}
        if len(durations) != 2 or durations.keys() != {d["a"], d["b"]}:
            raise ValueError("durations must cover the two visitors")
        d = dict(d, x=durations[d["a"]], y=durations[d["b"]])
    if text or min(d["x"], d["y"]) <= 0:
        raise ValueError("invalid visit")
    start = {d["a"]: minute(d["s"]), d["b"]: minute(d["t"])}
    end = {d["a"]: start[d["a"]] + d["x"], d["b"]: start[d["b"]] + d["y"]}
    if len(set(start.values())) != 2 or len(set(end.values())) != 2:
        raise ValueError("ambiguous visit")
    result = {("first_in",): min(start, key=start.get), ("first_out",): min(end, key=end.get),
              ("last_out",): max(end, key=end.get)}
    complements(result, end, first_out=min(end, key=end.get), last_out=max(end, key=end.get))
    for p in start:
        result["departure", p] = clock(end[p])
        result["present", p] = (start[p], end[p])
    return result


def circuit(code, rules, text):
    _, d, _ = parse(code, ("press",), text, True)
    switches = {rules["i"]: (rules["u"], rules["x"]), rules["j"]: (rules["v"], rules["y"])}
    actions = {d["i"]: (d["a"], minute(d["s"])), d["j"]: (d["b"], minute(d["t"]))}
    if set(actions) != switches.keys() or len(actions) != 2 or d["a"] == d["b"] or d["s"] == d["t"]:
        raise ValueError(d)
    result = {("first_press",): d["a"] if d["s"] < d["t"] else d["b"]}
    times = {}
    for button, (bulb, delay) in switches.items():
        p, t = actions[button]
        times[bulb] = delay + t
        result["cause", bulb] = p
        result["light", bulb] = clock(times[bulb])
        result["effect", p] = bulb
        result["without", d["a"] if p == d["b"] else d["b"]] = bulb
    if len(set(times.values())) != 2:
        raise ValueError("ambiguous circuit")
    result["earliest",] = min(times, key=times.get)
    complements(result, times, last_light=max(times, key=times.get))
    return result


def unjoin(code, text):
    """Restore the shared subject before replaying a return or a departure."""
    g = Language.load(code).mind
    conjunction = " " + g["and"] + " "
    for sentence in re.split(r"(?<=\.) ", text):
        name, _, verb = sentence.partition(" ")
        if name not in names(code, "name"):
            raise ValueError(sentence)
        gender = names(code, "name")[name]["gender"]
        back, leave = (spelling(code, g[k][gender].partition(" ")[2]) for k in ("back", "leave"))
        for separator in (conjunction, ", "):
            start = back.removesuffix(".") + separator
            if verb.startswith(start):
                yield name + " " + back
                verb = verb[len(start):]
                break
        end = conjunction + leave
        if verb.endswith(end):
            # A two-verb move before the exit lost its own conjunction.
            yield name + " " + verb[:-len(end)].replace(", ", conjunction, 1) + "."
            verb = leave
        yield name + " " + verb


def room(code, text):
    # Reconstruct the last evidence available to each reader and each pair.
    _, actors, text = parse(code, ("together",), text)
    inside = set(actors.values())
    if len(inside) != 3:
        raise ValueError(actors)
    text = " ".join(unjoin(code, text))
    evidence = []
    obj = actual = None
    while text:
        k, d, text = parse(code, ("leave_pair", *ROOM[1:]), text)
        a = d["a"]
        if k == "leave_pair":
            leaving = {a, d["b"]}
            if len(leaving) != 2 or not leaving <= inside:
                raise ValueError(d)
            inside -= leaving
            continue
        if a not in actors.values() or (a in inside) == (k == "back"):
            raise ValueError(d)
        if k in ("leave", "back"):
            inside ^= {a}
            continue
        if (obj and obj != d["thing"]) or bool(obj) == (k == "put"):
            raise ValueError(d)
        obj = d["thing"]
        if k == "tell":
            if inside != {a, d["b"]} or len(inside) != 2:
                raise ValueError(d)
            evidence.append(({d["b"]}, inside.copy(), d["place"]))
        else:
            actual = d["place"]
            evidence.append((inside.copy(), inside.copy(), actual))
    result = {("where",): actual}
    for p in actors.values():
        last = next(v for seen, _, v in reversed(evidence) if p in seen)
        result["look", p] = last
        result["knows", p] = actual == last
        for other in set(actors.values()) - {p}:
            result["thinks", p, other] = next(v for _, both, v in reversed(evidence) if {p, other} <= both)
    return result, obj


@lru_cache(maxsize=256)
def facts(code, story):
    lang = Language.load(code)
    rule = lang.fill(lang.mind["rule"]) + " "
    if story.startswith(rule):
        return room(code, spelling(code, story[len(rule):]))
    key, d, rest = parse(code, OPEN, spelling(code, story))
    if key == "stock":
        return accounts(lang, code, d, rest), None
    return {"visit": visits, "arrivals": visits, "wiring": circuit, "row": line}[key](code, d, rest), None


def journal(code, story, question):
    *lines, heading = story.splitlines()
    entries = []
    for i, line in enumerate(lines, 1):
        prefix = f"{i}. "
        if not line.startswith(prefix):
            raise ValueError("broken numbering")
        entries.append(line[len(prefix):])
    k, allocation, _ = parse(code, ("readers", "reverse"), spelling(code, heading), True)
    q, d, _ = parse(code, ("seen", "begin", "finish"), spelling(code, question), True)
    cut = allocation["x"]
    a, b = allocation["a"], allocation["b"]
    if not 0 < cut < len(entries) or d["a"] not in (a, b) or a == b:
        raise ValueError("invalid reading")
    head = (k == "readers") == (d["a"] == a)
    if q == "seen":
        position, = [i for i, s in enumerate(entries, 1) if spelling(code, s) == spelling(code, d["quote"])]
        return Language.load(code).answers["yes" if (position <= cut) == head else "no"]
    if q == "begin":
        return entries[0 if head else cut]
    return entries[cut-1 if head else -1]


@cache
def rule_prefix(code, kind):
    lang = Language.load(code)
    if kind == "domino":
        return lang.fill(lang.predict["dominoes"]["rule"]) + "\n"
    return lang.fill(lang.logic["rule"]) + " "


def solve(code, story, question):
    from . import binding_read
    if binding_read.recognizes(code, question):
        return binding_read.solve(code, story, question)
    if story.startswith(tuple(words(code)[k][0] + " " for k in ("contest", "duel"))):
        from . import dependency
        return dependency.solve(code, story, question)
    if story.startswith("1. "):
        return journal(code, story, question)
    if story.startswith(rule_prefix(code, "logic")):
        from . import deduction
        return deduction.solve(code, story, question)
    if story.startswith(rule_prefix(code, "domino")):
        from . import domino
        return domino.solve(code, story, question)
    if "\n" in story:
        from . import panel_read
        if story.partition("\n")[0] in panel_read.LEX[code]["intro"]:
            return panel_read.solve(code, story, question)
        raise ValueError("unknown multiline story")
    lang = Language.load(code)
    table, obj = facts(code, story)
    keys = tuple(dict.fromkeys(k[0] for k in table))
    k, args, _ = parse(code, keys, spelling(code, question), True)
    if args.get("thing") != obj:
        raise ValueError("different object")
    key = (k, *(args[s] for s in ("a", "b", "u") if s in args))
    if key not in table:
        raise ValueError(f"unknown subject: {key}")
    value = table[key]
    if k == "present":
        value = value[0] <= minute(args["t"]) < value[1]
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    if value in mind.PLACES:
        value = lang.mind["places"][value]["in"]
        return lang.fill(value[0].upper() + value[1:] + ".")
    return f"{value}."


def validate(code, messages):
    if not messages or len(messages) % 2:
        raise ValueError("missing turn")
    story, question = messages[0]["content"].rsplit("\n", 1)
    for i in range(0, len(messages), 2):
        user, reply = messages[i:i+2]
        if user["role"] != "user" or reply["role"] != "assistant":
            raise ValueError("role mismatch")
        expected = solve(code, story, user["content"] if i else question)
        if reply["content"] != expected:
            raise ValueError(f"expected {expected}: {messages}")
