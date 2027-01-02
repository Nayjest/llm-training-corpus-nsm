"""Explanation records: how the world goes, in general, and why.

    Взимку холодно. Влітку тепло. Коли холодно, вода стає льодом. Коли
    тепло, рослини ростуть.
    > Чому взимку вода стає льодом?
    < Бо взимку холодно, а коли холодно, вода стає льодом.
    > Чи правда, що влітку вода стає льодом?
    < Ні.
    > Коли рослини ростуть?
    < Коли тепло.

No one acts here: the text says a few general rules in the present —
a time brings a state (winter brings cold), a state brings an effect
(cold turns water into ice) — and the questions are answered from what
it says. "Why" follows two rules, from a time to a state to an effect;
"is it true" is answered from the rules and from what is the opposite
of what (cold and warm, dark and light), as true or as false by the
record's own draw, so «так» is no better a guess than «ні»; "when"
names the state an effect needs.

A rule is language-neutral: two ids. The grammar's `explain` section
says them: `starts` begins a sentence with a time or a state
(«взимку», «коли холодно»), `clauses` says a state or an effect
(«холодно», «вода стає льодом»), `asks` says one in question order
where a language needs it ("does water turn into ice"); `rule`,
`rule_when`, `why`, `because`, `yesno` and `when` are the frames.
"""

from __future__ import annotations

from dataclasses import dataclass

from nsm.core.realize import Language, capitalized, direct, opened
from nsm.core import draws

# a time brings a state, a state brings an effect
RULES = (("winter", "cold"), ("spring", "warm"), ("summer", "warm"),
         ("night", "dark"), ("day", "light"),
         ("cold", "freeze"), ("cold", "warm_clothes"),
         ("warm", "melt"), ("warm", "plants_grow"),
         ("dark", "see_badly"), ("dark", "stars"), ("light", "see_well"))
TIMES = ("winter", "spring", "summer", "night", "day")
OPPOSITE = {"cold": "warm", "warm": "cold", "dark": "light", "light": "dark"}
VARIANTS = 2              # records per chain and contrast: other questions drawn


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # why, yesno, when
    start: str = ""       # why, yesno: the time; when: —
    clause: str = ""      # the effect, or for yesno a state or an effect
    yes: bool = True


@dataclass(frozen=True, slots=True)
class Explanation:
    rules: tuple[tuple[str, str], ...]     # in the order the text says them
    questions: tuple[Question, ...]


def holds(rules, time: str, what: str) -> bool:
    """Whether the rules make `what` — a state or an effect — so at a time."""
    states = {s for t, s in rules if t == time}
    return what in states or any((s, what) in rules for s in states)


def explanations() -> list[Explanation]:
    """For every chain from a time to a state to an effect, and every
    contrast — another time with the opposite state, and an effect of
    it — the four rules, and three questions: why the chain's effect
    comes at its time, whether a state or an effect comes at one of the
    two times, and when the contrast's effect comes."""
    out = []
    for time, state in RULES:
        if time not in TIMES:
            continue
        other = OPPOSITE[state]
        for effect in (e for s, e in RULES if s == state):
            for time2 in (t for t, s in RULES if s == other and t in TIMES):
                for effect2 in (e for s, e in RULES if s == other):
                    rules = ((time, state), (time2, other), (state, effect), (other, effect2))
                    for variant in range(VARIANTS):
                        rng = draws.rng(f"explain:{rules}:{variant}")
                        said = list(rules[:2]), list(rules[2:])
                        for part in said:
                            rng.shuffle(part)
                        said = tuple(said[0] + said[1])
                        asked = rng.choice([(time, effect2), (time2, effect), (time, other),
                                            (time2, effect2), (time2, other), (time, state)])
                        out.append(Explanation(said, (
                            Question("why", time, effect),
                            Question("yesno", *asked, yes=holds(said, *asked)),
                            Question("when", clause=effect2))))
    seen, unique = set(), []
    for e in out:
        if e not in seen:
            seen.add(e)
            unique.append(e)
    return unique


def records(lang: Language) -> list[tuple[Explanation, str]]:
    return [(e, render(lang, e)) for e in explanations()]


def sentence(lang: Language, rule: tuple[str, str]) -> str:
    """«Взимку холодно», «Коли холодно, вода стає льодом»."""
    grammar = lang.explain
    start, clause = rule
    frame = grammar["rule"] if start in TIMES else grammar["rule_when"]
    return frame.format(start=grammar["starts"][start], clause=grammar["clauses"][clause])


def chains() -> list[tuple[str, str, str]]:
    """Every time, the state it brings and an effect of that state: what a
    «why» can be asked of."""
    return [(time, state, effect) for time, state in RULES if time in TIMES
            for s, effect in RULES if s == state]


def why(lang: Language, time: str, state: str, effect: str) -> tuple[str, str]:
    """«Чому взимку вода стає льодом?» and «Бо взимку холодно, а коли
    холодно, вода стає льодом», as the grammar says them, unfilled."""
    grammar = lang.explain
    ask = _framed(grammar, grammar["why"], effect, time)
    said = grammar["because"].format(first=sentence(lang, (time, state)),
                                     second=sentence(lang, (state, effect)))
    return ask, said


def _framed(grammar: dict, frame: str, what: str, start: str = "") -> str:
    """A question frame with its clause in question order. An `asks`
    clause may mark with {start} where a time goes inside it («sieht man
    {start} schlecht»: «Sieht man in der Nacht schlecht?»); a state, or no
    start at all, leaves the mark out, and the frame says the rest."""
    ask = grammar.get("asks", {}).get(what) or grammar["clauses"][what]
    said = grammar["starts"][start] if start else ""
    if "{start}" in ask:
        if start in TIMES:
            ask, said = ask.replace("{start}", said), ""
            frame = frame.replace(" {start}", "").replace("{start} ", "")
        else:
            ask = ask.replace(" {start}", "").replace("{start} ", "")
    return frame.format(start=said, clause=grammar["clauses"][what], ask=ask)


def render(lang: Language, e: Explanation) -> str:
    grammar = lang.explain

    text = " ".join(capitalized(lang.fill(sentence(lang, r))) + "." for r in e.rules)
    lines = [text]
    for q in e.questions:
        if q.kind == "why":
            state = next(s for t, s in e.rules if t == q.start and (s, q.clause) in e.rules)
            ask, said = why(lang, q.start, state, q.clause)
        elif q.kind == "yesno":
            # half asked directly, a time only: «Чи взимку вода стає
            # льодом?», where «Чи коли холодно, вода…» is no question
            frame = grammar["yesno"]
            if "yesno_direct" in grammar and q.start in TIMES and direct(e.rules, q.start, q.clause):
                frame = grammar["yesno_direct"]
            ask = _framed(grammar, frame, q.clause, q.start)
            said = lang.answers["yes"] if q.yes else lang.answers["no"]
        else:
            state = next(s for s, x in e.rules if x == q.clause)
            ask = _framed(grammar, grammar["when"], q.clause)
            said = grammar["starts"][state]
        lines.append(f"> {opened(lang.fill(ask))}")
        lines.append(f"< {capitalized(lang.fill(said)).rstrip('.')}.")
    return "\n".join(lines)
