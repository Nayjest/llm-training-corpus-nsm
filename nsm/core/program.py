"""Program records: a short Python program and what it does.

    ціна = 22
    кількість = 9
    print(ціна * кількість)
    > Що виведе програма?
    < 198
    > Що рахує програма?
    < Вартість покупки.

    температура = 25
    if температура > 25:
        print("спекотно")
    else:
        print("не спекотно")
    > Що виведе програма?
    < не спекотно
    > Чому програма виведе «не спекотно»?
    < Бо 25 не більше за 25.

A program is a shape — two values and an operation, a value changed
step by step, a branch, a loop over a list or a range, a list read by
its index, a function called once or twice, the length of a word, even
or odd — and a domain from adult life that names its variables and
what it prints: a price and a quantity, a wage, a speed limit, a bank
balance, an exam score. Python keywords stay English; the names and the
strings are the record's language, as Python allows.

Every answer is what the program really does: it is run, with its lines
and calls traced, and the answer is what it printed, how many lines,
what the last line was, how many times a line ran or a function was
called, at which index a list holds a word, or why a branch was taken —
by the values the condition compared. `nsm.validate` reads the program
back from the text and runs it again.

A program that computes something from life is also asked what it
computes — the cost of a purchase, what is left of a budget, the area
of two rectangles — answered from the domain, not the run.

The grammar's `program` section holds the questions (`prints`, `lines`,
`last`, `times`, `calls`, `index`, `why`, `task`), the `because` frames
by comparison, `tasks` by domain (`area2`: called twice), `names` for
the variables and functions, `says` for the strings printed and `words`
whose length is counted. Lists of days, months and seasons come from
the calendar.
"""

from __future__ import annotations

import contextlib
import io
import keyword
import random
import sys
from collections import Counter
from dataclasses import dataclass, field

from nsm.core.realize import Language, capitalized
from nsm.core import draws

FILE = "<program>"
DRAWS = 24                # programs drawn per shape and domain, before repeats are dropped
INDENT = "    "
WORDS = 7                 # words in the grammar's `words`, whose length is counted

# print(a OP b): the names of a and b, the operation, the values each takes;
# a bill is drawn as a share times the people, so it divides evenly
EXPR = {"shop": ("price", "quantity", "*", range(5, 61), range(2, 10)),
        "wage": ("rate", "hours", "*", range(10, 41), range(2, 11)),
        "trip": ("speed", "time", "*", range(40, 91, 10), range(2, 7)),
        "budget": ("budget", "spent", "-", range(100, 501, 50), range(20, 96)),
        "bill": ("bill", "people", "//", range(15, 61), range(2, 7)),
        "eggs": ("eggs", "box", "%", range(20, 61), (6, 10, 12))}
# x = a, then x = x OP b once or twice, then print(x)
UPDATE = {"savings": ("savings", ("+", "+"), range(100, 901, 50), range(50, 301, 10)),
          "stock": ("stock", ("-", "+"), range(30, 91), range(5, 26)),
          "account": ("balance", ("-", "+"), range(200, 901, 10), range(20, 151, 5))}
# if x OP limit: print(yes) else: print(no); a limit that is a name is a
# second variable, of the same range
BRANCH = {"heat": ("temperature", ">", 25, range(15, 36), ("hot", "not_hot")),
          "speeding": ("speed", ">", 50, range(30, 81, 5), ("fine", "no_fine")),
          "exam": ("score", "<", 60, range(30, 96, 5), ("failed", "passed")),
          "age": ("age", "<", 18, range(12, 41), ("denied", "granted")),
          "funds": ("balance", "<", "price", range(50, 301, 10), ("no_funds", "paid"))}
# total = 0; for item in [...]: total = total + item; print(total)
TOTAL = {"expenses": ("expenses", "payment", range(10, 201, 5)),
         "distance": ("distance", "stage", range(5, 41)),
         "shifts": ("hours", "shift", range(4, 13))}
# for x in range(1, n + 1): print(x * k)
REPEAT = {"minutes": ("hour", 60, range(2, 6)),
          "hours": ("day", 24, range(2, 6)),
          "days": ("week", 7, range(2, 7))}
# a list from the calendar: name, which part
INDEX = {"workdays": "workdays", "quarter": "quarter", "seasons": "seasons"}
# def f(a, b): return BODY; print(f(...)) or print(f(...) + f(...))
CALL = {"area": ("area", ("width", "length"), "{0} * {1}", range(2, 13), range(2, 13), True),
        "perimeter": ("perimeter", ("width", "length"), "2 * ({0} + {1})",
                      range(2, 13), range(2, 13), True),
        "discount": ("discounted", ("price", "discount"), "{0} - {0} * {1} // 100",
                     range(100, 1001, 20), (5, 10, 15, 20, 25, 30, 50), False)}
SHAPES = ("expr", "update", "branch", "total", "repeat", "index", "call", "length", "parity")
DOMAINS = {"expr": EXPR, "update": UPDATE, "branch": BRANCH, "total": TOTAL,
           "repeat": REPEAT, "index": INDEX, "call": CALL,
           "length": {"word": "word"}, "parity": {"number": "number"}}
ASKS = {"expr": ("prints", "task"), "update": ("prints", "task"), "branch": ("prints", "why"),
        "total": ("prints", "times", "task"), "repeat": ("lines", "last"),
        "index": ("prints", "index"), "call": ("prints", "calls", "task"),
        "length": ("prints",), "parity": ("prints",)}
# a comparison and whether it held → the frame of `because`
BECAUSE = {(">", True): "greater", (">", False): "not_greater",
           ("<", True): "less", ("<", False): "not_less"}


@dataclass(frozen=True, slots=True)
class Program:
    shape: str            # one of SHAPES
    domain: str           # a key of the shape's table
    values: tuple         # the numbers it takes; for index, (part, read, asked)


@dataclass(slots=True)
class Run:
    """What a program did: the lines it printed, how many times each
    line ran, how many times each function was called, and its names at
    the end."""

    output: list[str]
    lines: Counter = field(default_factory=Counter)
    calls: Counter = field(default_factory=Counter)
    names: dict = field(default_factory=dict)


def run(source: str) -> Run:
    """Run a program with only `print`, `range` and `len`, its output
    captured and its lines and calls counted."""
    done = Run([])

    def trace(frame, event, _arg):
        if frame.f_code.co_filename != FILE:
            return None
        if event == "call" and frame.f_code.co_name != "<module>":
            done.calls[frame.f_code.co_name] += 1
        elif event == "line":
            done.lines[frame.f_lineno] += 1
        return trace

    names = {"__builtins__": {"print": print, "range": range, "len": len}}
    code = compile(source, FILE, "exec")
    out = io.StringIO()
    before = sys.gettrace()
    sys.settrace(trace)
    try:
        with contextlib.redirect_stdout(out):
            exec(code, names)
    finally:
        sys.settrace(before)
    done.output = out.getvalue().splitlines()
    done.names = {k: v for k, v in names.items() if k != "__builtins__"}
    return done


def _draw(shape: str, domain: str, rng: random.Random) -> Program:
    spec = DOMAINS[shape][domain]
    if shape == "expr":
        a, b = rng.choice(spec[3]), rng.choice(spec[4])
        return Program(shape, domain, (a * b if spec[2] == "//" else a, b))
    if shape == "update":
        steps = rng.randint(1, len(spec[1]))
        return Program(shape, domain, (rng.choice(spec[2]),
                                       *(rng.choice(spec[3]) for _ in range(steps))))
    if shape == "branch":
        values = spec[3]
        # the limit itself now and then: «25 не більше за 25»
        x = spec[2] if isinstance(spec[2], int) and rng.random() < 0.15 else rng.choice(values)
        return Program(shape, domain, (x,) if isinstance(spec[2], int)
                       else (x, rng.choice(values)))
    if shape == "total":
        return Program(shape, domain, tuple(rng.choice(spec[2])
                                            for _ in range(rng.randint(3, 5))))
    if shape == "repeat":
        return Program(shape, domain, (rng.choice(spec[2]),))
    if shape == "index":
        size = {"workdays": 5, "quarter": 3, "seasons": 4}[domain]
        part = rng.randrange(4) if domain == "quarter" else 0
        read, asked = rng.randrange(size), rng.randrange(size)
        return Program(shape, domain, (part, read, asked))
    if shape == "call":
        twice = spec[5] and rng.random() < 0.5
        args = [(rng.choice(spec[3]), rng.choice(spec[4])) for _ in range(2 if twice else 1)]
        return Program(shape, domain, tuple(v for pair in args for v in pair))
    if shape == "length":
        return Program(shape, domain, (rng.randrange(WORDS),))
    return Program(shape, domain, (rng.randint(1, 99),))


def made() -> list[Program]:
    """DRAWS programs of every shape and domain, each with a seed of its
    own; no program twice."""
    out = []
    for shape in SHAPES:
        for domain in DOMAINS[shape]:
            for i in range(DRAWS):
                out.append(_draw(shape, domain, draws.rng(f"program:{shape}:{domain}:{i}")))
    return list(dict.fromkeys(out))


def calendar_list(lang: Language, p: Program) -> list[str]:
    part = p.values[0]
    if p.domain == "workdays":
        return list(lang.calendar["days"]["nom"][:5])
    if p.domain == "quarter":
        return list(lang.calendar["months"]["nom"][3 * part:3 * part + 3])
    return list(lang.calendar["seasons"]["nom"])


def _quoted(text: str) -> str:
    return '"' + text + '"'


def source(lang: Language, p: Program) -> list[str]:
    """The program's lines in the language: its names and strings."""
    grammar = lang.program
    name = grammar["names"]
    says = grammar["says"]
    v = p.values
    spec = DOMAINS[p.shape][p.domain]
    if p.shape == "expr":
        a, b, op = name[spec[0]], name[spec[1]], spec[2]
        return [f"{a} = {v[0]}", f"{b} = {v[1]}", f"print({a} {op} {b})"]
    if p.shape == "update":
        x = name[spec[0]]
        return ([f"{x} = {v[0]}"]
                + [f"{x} = {x} {op} {step}" for op, step in zip(spec[1], v[1:])]
                + [f"print({x})"])
    if p.shape == "branch":
        x, op, limit = name[spec[0]], spec[1], spec[2]
        lines = [f"{x} = {v[0]}"]
        if not isinstance(limit, int):
            limit = name[limit]
            lines.append(f"{limit} = {v[1]}")
        yes, no = spec[4]
        return lines + [f"if {x} {op} {limit}:", f"{INDENT}print({_quoted(says[yes])})",
                        "else:", f"{INDENT}print({_quoted(says[no])})"]
    if p.shape == "total":
        total, item = name[spec[0]], name[spec[1]]
        return [f"{total} = 0", f"for {item} in [{', '.join(map(str, v))}]:",
                f"{INDENT}{total} = {total} + {item}", f"print({total})"]
    if p.shape == "repeat":
        x, k = name[spec[0]], spec[1]
        return [f"for {x} in range(1, {v[0] + 1}):", f"{INDENT}print({x} * {k})"]
    if p.shape == "index":
        items = ", ".join(_quoted(w) for w in calendar_list(lang, p))
        listed = name[spec]
        return [f"{listed} = [{items}]", f"print({listed}[{v[1]}])"]
    if p.shape == "call":
        f, params, body = name[spec[0]], [name[x] for x in spec[1]], spec[2]
        calls = [f"{f}({v[i]}, {v[i + 1]})" for i in range(0, len(v), 2)]
        return [f"def {f}({', '.join(params)}):", f"{INDENT}return {body.format(*params)}",
                f"print({' + '.join(calls)})"]
    if p.shape == "length":
        word = grammar["words"][v[0]]
        return [f"{name['word']} = {_quoted(word)}", f"print(len({name['word']}))"]
    x = name["number"]
    return [f"{x} = {v[0]}", f"if {x} % 2 == 0:", f"{INDENT}print({_quoted(says['even'])})",
            "else:", f"{INDENT}print({_quoted(says['odd'])})"]


def condition(code: list[str], names: dict) -> tuple[str, int, int, bool] | None:
    """The first `if a OP b:` of a program with its values after the run:
    the operation, a, b and whether it held."""
    for line in code:
        if line.startswith("if ") and line.endswith(":"):
            a, op, b = line[3:-1].split(" ", 2)
            if op not in (">", "<"):
                return None
            value = lambda t: names[t] if t in names else int(t)
            x, y = value(a), value(b)
            return op, x, y, (x > y) if op == ">" else (x < y)
    return None


def questions(lang: Language, p: Program, code: list[str], done: Run) -> list[tuple[str, str]]:
    """Each question the shape asks with its answer from the run."""
    grammar = lang.program
    out = []
    for ask in ASKS[p.shape]:
        if ask == "prints":
            out.append((grammar["prints"], done.output[0]))
        elif ask == "lines":
            out.append((grammar["lines"], str(len(done.output))))
        elif ask == "last":
            out.append((grammar["last"], done.output[-1]))
        elif ask == "times":
            body = next(i for i, line in enumerate(code, 1) if line.startswith(INDENT))
            out.append((grammar["times"].format(line=code[body - 1].strip()),
                        str(done.lines[body])))
        elif ask == "calls":
            f = lang.program["names"][DOMAINS["call"][p.domain][0]]
            out.append((grammar["calls"].format(name=f), str(done.calls[f])))
        elif ask == "index":
            listed = lang.program["names"][DOMAINS["index"][p.domain]]
            item = calendar_list(lang, p)[p.values[2]]
            out.append((grammar["index"].format(name=listed, item=item),
                        str(done.names[listed].index(item))))
        elif ask == "task":
            twice = p.shape == "call" and len(p.values) == 4
            out.append((grammar["task"],
                        capitalized(grammar["tasks"][p.domain + ("2" if twice else "")]) + "."))
        else:
            op, a, b, held = condition(code, done.names)
            out.append((grammar["why"].format(out=done.output[0]),
                        grammar["because"][BECAUSE[op, held]].format(a=a, b=b) + "."))
    return out


def render(lang: Language, p: Program) -> str:
    code = source(lang, p)
    done = run("\n".join(code) + "\n")
    lines = list(code)
    for asked, said in questions(lang, p, code, done):
        lines += [f"> {asked}", f"< {said}"]
    return "\n".join(lines)


def records(lang: Language) -> list[tuple[Program, str]]:
    return [(p, render(lang, p)) for p in made()]


def keys(shape: str, domain: str) -> tuple[str, ...]:
    """The keys of the grammar's `names` a program of the domain binds."""
    spec = DOMAINS[shape][domain]
    if shape in ("expr", "total"):
        return spec[0], spec[1]
    if shape in ("update", "repeat"):
        return (spec[0],)
    if shape == "branch":
        return (spec[0],) + (() if isinstance(spec[2], int) else (spec[2],))
    if shape == "call":
        return (spec[0], *spec[1])
    return (spec,)                           # index, length, parity: one name


def valid_name(text: str) -> bool:
    return text.isidentifier() and not keyword.iskeyword(text)
