"""Scenario validation: what exactly makes the text meaningless.

The rules here are about structure, not style, so a machine can check
them. Each one appeared after a specific flaw in the output.

  dead-step     an action whose effects nothing later needs. This is what
                produced «Він рухався. Після цього був близько»: the step
                was inserted, but no later step and no question asks
                about it.
  dead-fact     an opening fact no step requires — a redundant sentence.
  goal          a goal scenario's start from which no plot reaches the
                goal, or a plot with a dead step.
  held          an action that takes a thing from someone who need not
                have it: «дала йому ключ» about a key up on a shelf.
  repeat        two sentences in a row with the same predicate and the
                same participants.
  early-pronoun a person appears as a pronoun before being named.
  unfilled-slot a template slot was left unfilled.
  short-sentence a one-word sentence — a participant went missing.
                «Тарас зрадів» is a sentence; «Пішла» is not.
  same-sentence  the same sentence twice in one text.
  family        «мама» in a scene with two children the text does not say
                are brother and sister (whose mother is she?), or two of
                the family in one role.
  count        a number the text states, or a «скільки» / «у кого більше»
                answer, that does not follow from the moves before it
                («мала сім, дала дві, тепер мала чотири»), or one outside
                the numerals 1–10. «Скільки фруктів» sums every thing of
                that kind.
  space         a «де», «що там», «is it there» or «чи в неї» answer that
                does not follow from where the text put things and who
                took or gave what, an «is it there» «Ні»
                about a place the thing lies on inside its box, a «still
                there» about a spot the text never gave, a search where
                neither the text nor a lie in it put the thing, or a
                search that fails where the thing does lie.
  know          a «чи знає, де» answer other than the last thing the text
                says about whether that person knows.
  trait         two of a kind not told apart («два ключі: жовтий і
                жовтий», or one with no trait at all), a trait the text
                never says, a «який у неї» / «у кого більший» answer
                that does not follow from who has what, or «якого
                кольору» answered «Невідомо» where the text says it or
                of a counted group («вісім слив»).
  time          the evening before the morning, a «коли» answer other than
                the part of the day the text said («Невідомо» if it said
                none), a «що було раніше»
                answer that does not follow from the time words — a step
                told with «перед тим» happened before the one told just
                before it — a «що було потім» answer other than the next
                event by those words (a state between, «мама могла
                дістати його», left out), or a «у кого спочатку» answer other
                than the first holder the text names.
  need          a «чи правда, що вона хоче пити» answer other than what the
                text gives: a line that says a need sets it («хотіла
                пити»), an action that brings or takes it away changes it
                whether the text says so or not («випила воду»), in the
                order things happened; or a need asked that the text never
                said.
  name          a pet said to be called («Кота звали Вусик») or
                called out («Вусику!») by a name it was not given, or a
                «Як звати кота?» or «Чи правда, що кота звуть Пушок?»
                answer other than the name the text gave.
  kind          a thing called by a kind it is not of, or by a kind another
                thing of the scene shares — «поклала фрукт у кошик» with
                two fruits in hand — or a «чи правда, що груша — це фрукт»
                answer the chain of kinds does not give.
  arithmetic    an arithmetic record whose numbers, read back from its
                words, are not the sum's, or whose answer is not what
                the operation gives («Два і три — це скільки? — Шість»).
  clock         a clock record whose times and hours, read back from its
                words, are not the question's, or whose answer is not
                what a dial of half hours gives.
  calendar      a calendar record whose days, months and seasons, read back
                from its words, are not the question's, or whose answer is
                not what a week of seven days, a year of twelve months and
                four seasons of three give, or whose «Які це?» answer does
                not name all of them in order.
  explain       an explanation whose sentences are not the general rules
                of core/explain.py, or whose «чому», «чи правда» or «коли»
                answer does not follow from the rules it says: «чому» by
                two of them, from a time to a state to an effect; «чи
                правда» by them and the opposites (cold and warm, dark
                and light); «коли» by the state the effect needs.
  science       a science record whose sentences are not the facts and
                rules of core/science.py, or whose answer does not follow
                from what it says: «чому» by the thing's fact and the
                rule, «чи правда» by a rule or its opposite (what floats
                does not sink), «з чого» by the thing's material.
  measure       a measure record whose sentences are not comparisons of
                core/measure.py in the order things have in life, or
                shapes as they are, or whose answer does not follow from
                what it says: «що важче» and «найлегше» by going on from
                one comparison to the next, «скільки кутів» and «яка
                фігура» by the shapes.
  geography     a geography record (core/geography.py) whose sentences are
                not capitals, continents, languages, directions or rivers
                the grammar can say, or are not so in the world, or whose
                answer does not follow from what it says: a city's
                continent and language through its country, a direction
                from one city to the next, a river's country through the
                capital it flows through.
  history       a history record (core/history.py) whose sentences are not
                events or births the grammar can say, or give an event a
                year it was not, or whose answer does not follow from the
                years the text says: which came first or last, how many
                years from one to another, what came before the birth.
  grid          a grid record (core/grid.py) whose points, read back from
                the drawing or from the numbers it says, are not three
                points in three places on the grid, whose text is not
                what the grammar says of them, or whose answer is not
                what the points give: a point's place, which of two lies
                farther one way, the steps between two in one row or
                column, where a moved point ends up.
  shape         a shape record (core/shape.py) whose drawing, read back
                letter by letter and line by line, is not a triangle, a
                square, a rectangle, a circle or rays from one point
                drawn from those letters, whose text is not what the
                grammar says of it, or whose answer is not what the
                letters give: the figure, its sides or corners, an
                angle's kind, whether P lies inside, the bigger angle.
  numbers       a number record (core/numbers.py) whose numbers, read back
                from its questions, or whose points, read back from the
                drawn line and the numbers under its marks, do not give
                its answers; or whose text is not what the grammar says.
  logic         a logic record (core/logic.py) whose statements and facts,
                read back from its text, cannot be so, whose text is not
                what the grammar says of them, which asks of a person or a
                predicate it does not name, or whose answer is not what
                follows from what it says.
  unknown,      a chat record (core/chatfacts.py) whose facts, read back,
  followup,     do not say what it asks: where a person it names or does
  form,         not name lives (answered unknown), who alone has what it
  hello         asks and then the pronoun question about that person, or
                the form its instruction asks the answer in; a hello whose
                reply does not greet back with the user's words, or is no
                wording of what it does.
  relation      a relation record (core/relation.py) whose facts, read
                back from its text, cannot be so, whose text is not what the
                grammar says of them, which asks of someone it does not
                name or what one fact already says, or whose answer is not
                what follows from its facts: who was born earlier, first or
                last; how two of a family are related.
  sequence      a sequence record (core/sequence.py) whose numbers, letters
                or symbols, read back from its text, give no one rule (or
                for a broken one, no one place where it is broken), whose
                text is not what the grammar says of them, or whose answer
                is not what the rule gives: what comes next, at a place,
                before the first, which number breaks it, the rule.
  mind          a mind record (core/mind.py) whose events, read back from
                its text, break the rule (one out acts, one comes back who
                is in, a telling others hear), whose text is not what the
                grammar says of them, which asks of someone it does not
                name, or whose answer is not what follows from who saw and
                was told what: where the thing is or what the box holds,
                what one believes, whether they know, what one thinks
                another believes, and whether (or why) one who looked for
                the thing or opened the box was surprised: what they
                expected was not so; asked only of one the text tells
                look, and why only of one who was.
  episode       an episode (core/episode.py) whose story, read back from
                its text, is no errand, plan and tries the grammar can tell
                of the people it names; which asks what the story does not
                settle (why of the first way, a counterfactual about what
                happened anyway); or whose answer is not what the plan and
                the tries give: why the next way, what would have happened
                otherwise, what was planned for a failure, how it ended.
  predict       a prediction record (core/predict.py) whose scene, read
                back from its text (a row of dominoes and a push, gears
                meshed and one turned, a snail's wall, a lamp's colors),
                is not what the grammar says, whose gears are not one
                machine, which asks of the moment a lamp changes, or whose
                answer is not what running the scene gives.
  steps         a steps record (core/steps.py) whose job and the order
                of its steps, or whoever wants it and the tools they
                have, read back from its text, is not what the grammar
                says; where someone has done a step before what it needs,
                lacks a tool the job takes or has one that could do a
                step too; or whose answer is not what the job gives.
  estimate      an estimate record (core/estimate.py) whose numbers,
                read back from its text, are not what the grammar says;
                whose arithmetic does not hold or does not round the
                record's own numbers (by the remainder, halfway up); a
                number halfway where the rule is not said; an estimate
                that is the exact value; money too close to the cost to
                tell by an estimate; choices not each ten times the one
                before; or whose answer is not what the arithmetic gives.
  people        a people record (core/people.py) whose people, read back
                from its text (a work and an age, or the languages each
                speaks), are not what the grammar says; two ages closer
                than two years, two people with one work, someone who
                speaks nothing; a question of how old one was when
                someone older was born, of help for two who can talk or
                whom more or fewer than one can help; or whose answer is
                not what the people read back give.
  figure        a figure record (core/figure.py) whose text is not the
                one figure, thing and people the grammar says, or says
                more than one; whose questions quote anything but what
                the text says; whose yes-no asks neither what the figure
                means nor its opposite; whose answer is not what the
                figure gives; or a kind with more yes than no.
  propername    a proper-name record (core/propername.py) whose first line,
                read back from the words of the language's lists of
                names, does not name one set of people in one way; a
                question that line cannot be asked, or asked twice, or
                one it can be asked and is not; an answer that is not
                the name the reading gives in the case the question
                takes, the child's surname, the greeting; or a gender,
                an order, a style or a role that comes more often than
                another of its kind.
  game          a game record (core/game.py) whose board, read back from
                the drawing, is not one a game of tic-tac-toe reaches, whose
                text is not what the grammar says, or whose answer is not
                the solver's: whose turn, whether that player wins at once
                and where, where to block, who won, how many moves; or a
                city chain (core/chain.py) whose cities, read back from the
                text, are not ones the game knows, or whose answer is not
                the solver's: whether the rules were kept, which city broke
                them, the letter the next city starts with, which of three
                can come next; or a pebble game (core/pebbles.py) whose
                moves, read back from the text, break its rules, or whose
                answer is not the search's: how many are left, who moves,
                whether that one wins and with which move, who wins.
  program       a program record (core/program.py) that does not run, or
                binds a name that is not the language's, or whose answer
                is not what the program does when run again from the
                text: what it prints, how many lines, the last one, how
                many times a line runs or a function is called, a word's
                index in a list, why a branch is taken (the values the
                condition compares); or what it computes, by the domain
                its names belong to.
  words         a word record whose answer does not follow from the word
                or sentence it quotes: a letter, a count of letters or
                words, a thing or an action, a question or not; a
                «one and many» whose noun has the wrong form; or what a
                thing named for something is for, or its name, other
                than the one `named_for` entry the question says.
  vocabulary    a vocabulary record (core/vocabulary.py) whose statement is
                not the sentence of exactly one fact of the book senses, whose
                answer is not what that fact gives or is not offered by its
                question, or a genus question whose other option is a genus
                the sense has.
  application   passages whose question does not select exactly the one
                named or quoted in the answer, read back from the grammar.
  spelling      a spelling record (core/spelling.py) whose answer does
                not follow from the word or letters it quotes, read as
                code points: a spelling, the word a spelling makes, the
                first, last or nth letter, how many letters or how many
                of one, the word in capitals, in small letters or with a
                capital first; a letter's twin other than the language's
                `twins` say; whether a word has a letter outside ASCII,
                and the first such; the marked letters, or the word
                without its marks, other than `plain` gives.
  meaning       a definition record (core/meaning.py) that is not a frame
                of the language around a card's word, or a definition and
                a frame; whose definition says a word that is neither the
                language's NSM nor one of the card's own molecules, or a
                sentence that does not start with a capital; whose word
                and definition do not name the same card both ways; or a
                card asked other than once each way.
  talk          a talk (core/talk.py) with an unfilled slot, two lines
                of one speaker in a row, a friend who was in the scene,
                a cause told with the teller's own name rather than «я»,
                a «хто привітався першим», «як почувається», «чому» or
                yes-no answer the talk does not give, a «доброго ранку»
                at another time of day, or a chat whose clock goes back
                or leaves the part of the day the scene ended in. A
                group talk (core/group.py) is replayed line by line: who
                proposed the game, who agreed first, who did not want
                it, who changed her mind or went home and why, what was
                played and by whom — each answer must be the replay's;
                a child does not say their own name, nobody speaks after
                going home, and the opening names those who came out
                together, not the one standing alone.

    python -m nsm.validate              # all scenarios, all languages
    python -m nsm.validate --lang uk --scenario give_eat
    python -m nsm.validate --scenario arithmetic
    python -m nsm.validate --scenario talk
    python -m nsm.validate --scenario program
    python -m nsm.validate --scenario geography
    python -m nsm.validate --scenario history
    python -m nsm.validate --scenario grid
    python -m nsm.validate --scenario game
    python -m nsm.validate --scenario meaning
"""

from __future__ import annotations

import argparse
import ast
import functools
import itertools
import math
import random
import re
import sys
from collections import Counter
from dataclasses import replace

from nsm.core import (arithmetic, calendar, chain, clock, estimate, explain, forms, game,
                      episode, geography, grid, logic, mind, numbers, predict, relation, sequence,
                      shape, steps,
                      history, meaning, measure, pebbles, program, science, talk)
from nsm.core import application, figure, propername, spelling, symbolic
from nsm.core.access import readback
from nsm.core import chatfacts, choices, together
from nsm.core import followup as followup_records, unknown as unknown_records
from nsm.core import form as form_records
from nsm.core import hello as hello_records
from nsm.core import known as known_records
from nsm.core import about as about_records
from nsm.core import typos
from nsm.core import conversation as conversation_records
from nsm.core import translate as translate_records
from nsm.core import pretend as pretend_records
from nsm.core import transfer as transfer_records
from nsm import structured_check
from nsm.core.kinds import RECORDS
from nsm.core import names as roster     # `names()` below replays a pet's name
from nsm.core import people as persons     # `people` names the people of many a record here
from nsm.core import words as word_records
from nsm.core.plan import World, laws
from nsm.core.realize import Language, capitalized, casual
from nsm.core.story import follows as story_follows
from nsm.core.story import (BEFORE, DAYS, FAMILY, SIZES, Ask,
                            Concept, Library, Scenario, generate, plot, starts)

SAMPLES = 12          # how many runs per scenario to hit every branch
TALKS = 240           # talks per language: every layout of every kind ten times
PLOTS = 6             # plots drawn from each start of a goal scenario
# the records that are no scenario: `--scenario` takes each of them too
WORD = re.compile(r"\w+(?:['’]\w+)*")
BRACE_SURFACE = re.compile(r"\{([^{}:]+)")   # what a molecule says
OPERATION = {"add": lambda a, b: a + b, "add_n": lambda a, b: a + b,
             "sub": lambda a, b: a - b, "more": max, "less": min, "mul": lambda a, b: a * b,
             "div": lambda a, b: a // b if a % b == 0 else None,
             "half": lambda a: a // 2 if a % 2 == 0 else None,
             "quarter": lambda a: a // 4 if a % 4 == 0 else None}


def dead_steps(scenario: Scenario, actions: dict) -> list[str]:
    """A step that can be dropped without changing the scenario.

    The last step is the resolution; nobody has to read its effects. A
    step with no effects is pure narration, also allowed. But a step in
    the middle of a scenario whose effects nothing later needs is two
    sentences about nothing.
    """
    problems = []
    for i, step in enumerate(scenario.steps[:-1]):
        action = actions[step["action"]]
        if not action.add:
            continue
        later = {f[0] for nxt in scenario.steps[i + 1:]
                 for f in actions[nxt["action"]].requires}
        later |= {"at", "spot", "knows_where"}      # read by "where"/"knows" questions
        if not any(f[0] in later for f in action.add):
            problems.append(f"dead-step: «{action.id}» — effects "
                            f"{[f[0] for f in action.add]} not needed later")
    return problems


def dead_facts(scenario: Scenario, actions: dict) -> list[str]:
    """A starting fact that nothing reads and nothing says."""
    needed = {f[0] for step in scenario.steps
              for f in actions[step["action"]].requires}
    said = {line["fact"] for line in scenario.opening if "fact" in line}
    said |= {line.get("when", [None])[0] for line in (*scenario.opening, *scenario.steps)}
    # amounts (`count`) are read by moves and by "how many" questions
    extra = {f[0] for f in scenario.start} - needed - said - {"at", "spot", "knows_where", "count"}
    return [f"dead-fact: «{name}» affects nothing" for name in sorted(extra)]


def goal_plots(scenario: Scenario, library: Library) -> list[str]:
    """From every start a goal scenario can draw, a plot reaches the
    goal, and no step of it is dead. Several plots per start: equally
    short ones come out in turn."""
    if not scenario.goal:
        return []
    found = []
    for facts in starts(scenario):
        for seed in range(PLOTS):
            try:
                steps = plot(scenario, library, World(set(facts)), random.Random(seed), {})
            except ValueError as error:
                found.append(f"goal: {error}")
                break
            found += dead_steps(replace(scenario, steps=steps), library.actions)
    return found


def held(actions: dict) -> list[str]:
    """An action that takes a thing from someone must need them to have
    it. Without that, a plan gave away a key nobody had reached."""
    return [f"held: «{action.id}» takes {list(fact)} without needing it"
            for action in actions.values() for fact in action.delete
            if fact[0] == "at" and "_" not in fact and fact not in action.requires]


def repeats(scene) -> list[str]:
    out = []
    for before, after in zip(scene.props, scene.props[1:]):
        if before.pred == after.pred and before.args == after.args:
            out.append(f"repeat: «{after.pred}» twice in a row")
    return out


def family(scene) -> list[str]:
    """One of the family is clearly whose: a scene with «мама» has one
    child in it, or children the text says are brother and sister; and
    two of the family are two different ones, never two mothers."""
    people = {e.key: e for p in scene.props for e in p.args.values()
              if e.concept is Concept.PERSON}
    kin = [e for e in people.values() if e.object in FAMILY]
    children = [e for e in people.values() if not e.object]
    found = []
    if len({e.object for e in kin}) < len(kin):
        found.append("family: two of the family in one role")
    siblings = {frozenset((p.arg("agent").key, p.arg("other").key))
                for p in scene.props if p.pred == "be_sibling"}
    if kin and any(frozenset((a.key, b.key)) not in siblings
                   for i, a in enumerate(children) for b in children[i + 1:]):
        found.append(f"family: «{kin[0].object}» with children not said to be siblings")
    return found


def counts(scene, actions: dict, library: Library) -> list[str]:
    """Replay the moves from the propositions alone — not from the world
    that produced them — and hold every stated amount and every answer
    to the result. An amount may lie in a box: «У коробці було п'ять
    яблук»."""
    held: dict[tuple[str, str], int] = {}
    out = [f"count: {p.count} is outside 1–10 in «{p.pred}»"
           for p in scene.props if p.count and not 1 <= p.count <= 10]
    for p in scene.props:
        move = actions[p.action].move if p.action else ()
        if move:
            what, source, target = (p.args[role].key if role else "" for role in move)
            if p.pred == "give_half" and 2 * p.count != held.get((what, source)):
                out.append(f"count: «half» gives {p.count} of {held.get((what, source))}")
            for holder, sign in ((source, -1), (target, 1)):
                if holder:
                    held[(what, holder)] = held.get((what, holder), 0) + sign * p.count
        elif p.count and not p.action and "recipient" in p.args:
            # given before the story: «Мама дала Тарасові чотири груші»
            held[(p.arg("patient").key, p.arg("recipient").key)] = p.count
        elif p.count and ("holder" in p.args or "place" in p.args):   # «Оля мала три груші»
            key = (p.arg("theme").key, (p.args.get("holder") or p.arg("place")).key)
            if key in held and held[key] != p.count:
                out.append(f"count: «{p.pred}» says {p.count}, the moves give {held[key]}")
            held[key] = p.count
    objects: dict[str, str] = {}             # as first named, not by its kind
    for e in (e for p in scene.props for e in p.args.values()):
        objects.setdefault(e.key, e.object)
    for q in scene.questions:
        theme = q.about.args.get("theme")
        if q.kind is Ask.HOW_MANY:
            # a kind word counts every thing of that kind: pears and apples
            kin = [k for k in objects if theme.object in library.ancestors(objects[k])]
            have = sum(held.get((k, q.entity.key), 0) for k in kin or [theme.key])
            if have != q.about.count:
                out.append(f"count: answers {q.about.count}, the text gives {have}")
        if q.kind is Ask.MORE:
            first, second = (held.get((theme.key, q.about.arg(r).key), 0)
                             for r in ("holder", "other"))
            right = (None if first == second else
                     q.about.arg("holder") if first > second else q.about.arg("other"))
            said, true = (q.entity and q.entity.key), (right and right.key)
            if said != true:
                out.append(f"count: «more» answers {said or 'same'}, the text gives {true or 'same'}")
    return out


def spaces(scene, actions: dict) -> list[str]:
    """Replay where things lie from the propositions alone: an opening
    «на полиці була коробка», an action that adds a spot. Hold to it the
    «де» chains, the «is it there» answers, every belief said with «досі»
    (it must have been there once) and every failed search (it must not
    be there now); and to who has what (`holders`) the «де? — у Тараса»
    and «чи правда, що м'яч у Тараса» answers; to what was left at home
    and not taken since, «чи правда, що груша вдома». A lie («Ключ на
    полиці») gives a spot to search, not one the thing lies at."""
    at: dict[str, tuple[str, str]] = {}        # thing → (rel, place)
    ever: set[tuple[str, str, str]] = set()
    lied: set[tuple[str, str, str]] = set()
    out = []
    for p in scene.props:
        spots = ([f for f in actions[p.action].add if f[0] == "spot"] if p.action else
                 [("spot", "theme", "rel", "place")] if p.pred == "be_spot" else [])
        for _, thing, _, place in spots:
            at[p.args[thing].key] = (p.rel, p.args[place].key)
            ever.add((p.args[thing].key, p.rel, p.args[place].key))
        if p.pred == "lie_where":
            lied.add((p.arg("theme").key, p.rel, p.arg("place").key))
        if p.pred in ("think_spot", "look_spot"):
            claim = (p.arg("patient").key, p.rel, p.arg("place").key)
            if claim not in ever and (p.pred == "think_spot" or claim not in lied):
                out.append(f"space: «{p.pred}» about a spot the text never gave")
            if p.pred == "look_spot" and at.get(claim[0]) == claim[1:]:
                out.append("space: a search fails where the thing lies")
    holder = holders(scene, actions)
    left: set[tuple[str, str]] = set()          # (thing, place): «залишила її вдома»
    for p in (p for p in scene.props if p.action):
        action = actions[p.action]
        for facts, holds in ((action.delete, False), (action.add, True)):
            for f in (f for f in facts if f[0] == "at_place" and f[1] in p.args):
                pair = (p.args[f[1]].key, p.args[f[2]].key)
                left.add(pair) if holds else left.discard(pair)
    for q in scene.questions:
        theme = q.about.args.get("theme")
        if q.kind is Ask.YESNO and q.about.pred == "thing_in_place":   # «чи правда, що груша вдома»
            there = (theme.key, q.about.arg("place").key) in left
            if q.yes != there:
                out.append(f"space: «is it still there» answers {q.yes}, the text gives {there}")
        if q.kind is Ask.WHERE and not q.chain and holder.get(theme.key) != q.entity.key:
            out.append(f"space: «where» answers {q.entity.key}, the text gives "
                       f"{holder.get(theme.key)}")
        if q.kind is Ask.YESNO and q.about.pred == "be_at":     # «чи правда, що м'яч у Тараса»
            there = holder.get(theme.key) == q.about.arg("holder").key
            if q.yes != there:
                out.append(f"space: «does she have it» answers {q.yes}, the text gives {there}")
        if q.kind is Ask.WHERE and q.chain:
            chain, key = [], theme.key
            while key in at and len(chain) < 4:
                rel, key = at[key]
                chain.append((rel, key))
            said = [(rel, e.key) for rel, e in q.chain]
            if said != chain:
                out.append(f"space: «where» answers {said}, the text gives {chain}")
        if q.kind is Ask.WHAT:
            here = [k for k, spot in at.items() if spot == (q.about.rel, q.about.arg("place").key)]
            if here != [q.entity.key]:
                out.append(f"space: «what is there» answers {q.entity.key}, the text gives {here}")
        if q.kind is Ask.YESNO and q.about.pred == "thing_at_spot":
            place = q.about.arg("place").key
            there = at.get(theme.key) == (q.about.rel, place)
            if q.yes != there:
                out.append(f"space: «is it there» answers {q.yes}, the text gives {there}")
            # «Ні» to «чи на полиці цукерка» with the candy in a box on the shelf
            key, through = theme.key, []
            while key in at and len(through) < 4:
                key = at[key][1]
                through.append(key)
            if not q.yes and place in through[1:]:
                out.append(f"space: «is it there» says no of {place}, where it lies inside another")
    return out


def knowledge(scene) -> list[str]:
    """«Чи правда, що Петро (не) знає, де яблуко» holds to the last thing
    the text says about whether Петро knows: «тепер знав», «не знав»."""
    out = []
    for q in scene.questions:
        if q.kind is not Ask.YESNO or q.about.pred not in ("know_where", "not_know_where"):
            continue
        who, what = q.about.arg("experiencer").key, q.about.arg("theme").key
        said = [p.pred == "know_where" for p in scene.props
                if p.pred in ("know_where", "not_know_where")
                and p.arg("experiencer").key == who and p.arg("theme").key == what]
        if not said:
            out.append("know: «does she know» about knowledge the text never states")
        elif q.yes != (said[-1] == (q.about.pred == "know_where")):
            out.append(f"know: «is it true that … {q.about.pred}» answers {q.yes}, "
                       f"the text last says {'knew' if said[-1] else 'did not know'}")
    return out


def holders(scene, actions: dict) -> dict[str, str]:
    """Who has what at the end, replayed from the propositions: an
    opening «у Тараса був м'яч», an action that adds or deletes an `at`
    fact, one of a group handed over."""
    holder: dict[str, str] = {}
    for p in scene.props:
        if not p.action:                        # «у Тараса були два м'ячі»
            for role in ("theme", "second"):
                if "holder" in p.args and role in p.args:
                    holder[p.args[role].key] = p.args["holder"].key
            continue
        action = actions[p.action]
        for _, what, *_ in (f for f in action.delete if f[0] == "at" and f[1] in p.args):
            holder.pop(p.args[what].key, None)
        for _, what, who in (f for f in action.add if f[0] == "at" and f[1] in p.args):
            holder[p.args[what].key] = p.args[who].key
        what, _, who = action.move or ("", "", "")
        if who and p.args[who].concept is Concept.PERSON:   # one of a group handed over
            holder[p.args[what].key] = p.args[who].key
    return holder


def traits(lang: Language, scene, library: Library, text: str | None = None) -> list[str]:
    """Two of a kind differ in their trait and the text says it; "which
    one does she have" and "who has the bigger one" hold to who has what,
    replayed from the propositions: an opening «у Тараса був м'яч», an
    action that adds or deletes an `at` fact. «What colour» is «unknown»
    only of a thing that comes in several colours: a cucumber is green."""
    actions = library.actions
    things: dict = {}                       # as first named: «груша», not «фрукт»
    for e in (e for p in scene.props for e in p.args.values() if e.object):
        things.setdefault(e.key, e)
    kinds = Counter(e.object for e in things.values())
    # «тут багато людей, там мало» tells two of a kind apart by place;
    # once one of them has a trait, the trait is what tells them apart
    marked = {e.object for e in things.values() if e.trait}
    alike = [e for e in things.values() if kinds[e.object] > 1 and e.object in marked]
    out = [f"trait: two of «{e.object}», one with no trait" for e in alike if not e.trait]
    out += [f"trait: two of «{o}» are both {t}"
            for (o, t), n in Counter((e.object, e.trait) for e in alike).items()
            if t and n > 1]
    words = set(re.findall(r"[\w']+", _told(lang, scene, text).lower()))
    for e in things.values():
        if e.trait:
            table = lang.declension[lang.properties[e.trait]["type"]][lang.gender(e)]
            if not words & {lang.adjective(e.trait, lang.gender(e), c).lower() for c in table}:
                out.append(f"trait: the text never says «{e.object}» is {e.trait}")
    holder = holders(scene, actions)
    # a colour said of something: every form of every colour the text has
    colours = {lang.adjective(value, gender, case).lower()
               for value, word in lang.properties.items() if value not in SIZES
               for gender, table in lang.declension[word["type"]].items() for case in table}
    def told(but: str) -> set[str]:             # the colours of the other things
        return {lang.adjective(e.trait, lang.gender(e), case).lower()
                for e in things.values() if e.trait and e.key != but
                for case in lang.declension[lang.properties[e.trait]["type"]][lang.gender(e)]}

    for q in scene.questions:
        if q.kind is Ask.COLOR and not q.about.arg("theme").trait:
            theme = q.about.arg("theme")        # «Невідомо»: no colour of it said
            extra = words & colours - told(theme.key)
            # the counted thing, not the box: what the step moves, else
            # its theme — not the plum bought for three dollars
            group = any(p.count and theme in [p.args.get(r) for r in (
                            actions[p.action].move[:1] if p.action and actions[p.action].move
                            else ("theme", "patient"))]
                        for p in scene.props)
            if kinds[theme.object] > 1 or extra or things[theme.key].trait or group:
                out.append(f"trait: «what colour» of {theme.key} is «unknown», "
                           f"the text says {sorted(extra)}")
            if len(library.colors.get(theme.object, ())) < 2:
                out.append(f"trait: «what colour» of {theme.key} is «unknown», "
                           f"but «{theme.object}» comes in one colour")
        if q.kind is Ask.WHICH:
            theme, owner = q.about.arg("theme"), q.about.arg("holder")
            mates = [k for k, h in holder.items() if h == owner.key
                     and things[k].object == theme.object]
            if mates != [theme.key]:
                out.append(f"trait: «which» answers {theme.key}, the text gives {mates}")
        if q.kind is Ask.BIGGER:            # the big one with the answer, a small one
            big = q.about.arg("theme")      # with the other of the two asked about
            hands = {q.about.arg("holder").key, q.about.arg("other").key}
            small = [k for k, h in holder.items() if h in hands - {q.entity.key}
                     and things[k].object == big.object and things[k].trait == "small"]
            if (big.trait != "big" or q.entity.key not in hands
                    or holder.get(big.key) != q.entity.key or not small):
                out.append(f"trait: «bigger» answers {q.entity.key}, the text disagrees")
    return out


def times(scene, actions: dict) -> list[str]:
    """Replay when things happened from the propositions alone: a day part
    holds from the step that says it; a step told with «перед тим»
    happened before the step told just before it, in the day part that
    held then. Hold the questions to that replay."""
    order: list[int] = []                   # ids of actions, as they happened
    day: dict[int, str] = {}
    now = before = ""                       # the day part, and the one before the last step
    first: dict[str, str] = {}              # thing → who had it, before it changed hands
    moved: set[str] = set()
    entities = {e.key: e for p in scene.props for e in p.args.values()}
    out = []
    for p in scene.props:
        if not p.action:                    # «у Тараса був м'яч»
            for role in ("theme", "second"):
                if "holder" in p.args and role in p.args and p.args[role].key not in moved:
                    first.setdefault(p.args[role].key, p.args["holder"].key)
            continue
        action = actions[p.action]
        moved |= {p.args[f[1]].key for f in (*action.add, *action.delete)
                  if f[0] == "at" and f[1] in p.args}
        if p.link == BEFORE:
            if not order:
                out.append("time: «before» with nothing told before it")
                continue
            order.insert(len(order) - 1, id(p))
            day[id(p)] = before
            continue
        before, now = now, p.link if p.link in DAYS else now
        order.append(id(p))
        day[id(p)] = now
    said = [DAYS.index(day[i]) for i in order if day[i]]
    if said != sorted(said):
        out.append("time: a part of the day comes back after a later one")
    at = {i: n for n, i in enumerate(order)}
    states = {id(p) for p in scene.props if p.action and actions[p.action].state}
    for q in scene.questions:
        if q.kind is Ask.WHEN and day.get(id(q.about)) != q.about.day:
            out.append(f"time: «when» answers {q.about.day}, the text gives {day.get(id(q.about))}")
        if q.kind is Ask.WHEN and (id(q.about) in states or q.about.action
                                   and actions[q.about.action].timed):
            # «О якій порі дня Оля більше любила парк?», «…ввечері сусідка дала…?»
            out.append(f"time: «when» of {q.about.action}, a state or a step that says its time")
        if q.kind is Ask.WHEN and not q.about.day:
            out.append("time: «when» of a step the text gives no time")
        if q.kind is Ask.ORDER:
            a, b = id(q.about), id(q.other)
            if a not in at or b not in at or (at[a] < at[b]) != (q.about.moment < q.other.moment):
                out.append("time: «what happened first» does not follow from the text")
        if q.kind is Ask.NEXT:
            # the next event: a state between («мама могла дістати його»)
            # is how someone was, not what happened
            events = {i: n for n, i in enumerate(i for i in order if i not in states)}
            a, b = id(q.about), id(q.other)
            if a not in events or b not in events or events[b] != events[a] + 1:
                out.append("time: «what happened after that» is not the next event in the text")
        if q.kind is Ask.FIRST:
            theme = q.about.arg("theme").key
            if theme not in moved or first.get(theme) != q.entity.key:
                out.append(f"time: «at first» answers {q.entity.key}, "
                           f"the text gives {first.get(theme)}")
        if q.kind is Ask.YESNO and q.about.pred == "had_first":
            theme, holder = q.about.arg("theme").key, q.about.arg("holder").key
            if theme not in moved or q.yes != (first.get(theme) == holder):
                out.append(f"time: «had it at first» of {holder} answers {q.yes}, "
                           f"the text gives {first.get(theme)}")
            # a grandparent beside a grandparent, a name beside a name: else
            # the word alone («в дідуся») would give the answer
            asked, had = q.about.arg("holder"), entities.get(first.get(theme))
            if had is not None and bool(asked.object) != bool(had.object):
                out.append(f"time: «had it at first» of {holder}, a "
                           f"{'word' if asked.object else 'name'}, when the first holder "
                           f"{had.key} is a {'word' if had.object else 'name'}")
    return out


def needs(scene, actions: dict) -> list[str]:
    """Replay the needs of the body from the propositions alone, in the
    order things happened: a line that says one sets it, an action's
    effects change it, said or not. Hold «is she still thirsty» to it."""
    known = laws()
    negative = known.gone
    state: dict[tuple[str, ...], bool] = {}
    for p in sorted(scene.props, key=lambda p: p.moment):
        if p.action:
            keys = {role: e.key for role, e in p.args.items()}
            action = actions[p.action]
            for facts, holds in ((action.add, True), (action.delete, False)):
                for f in facts:
                    if f[0] in known.body and all(r in keys for r in f[1:]):
                        state[(f[0], *(keys[r] for r in f[1:]))] = holds
        for fact in known.said.get(p.pred, ()):
            state[(fact, *(e.key for e in p.args.values()))] = p.pred not in negative
    out = []
    for q in scene.questions:
        if q.kind is not Ask.YESNO or q.about.pred not in known.said:
            continue
        (fact,) = known.said[q.about.pred]
        holds = state.get((fact, *(e.key for e in q.about.args.values())))
        if holds is None:
            out.append(f"need: «{q.about.pred}» asked, the text never says {fact}")
        elif q.yes != (holds == (q.about.pred not in negative)):
            out.append(f"need: «{q.about.pred}» answered {q.yes}, the text gives {fact} {holds}")
    return out


def names(scene, actions: dict) -> list[str]:
    """Replay a pet's name from the propositions alone: the action that
    gives one sets it. The pet is said to be called (`be_named`) and is
    called out (`call_pet`) only by the name it was given, and by none
    before; «Як звати кота?» is answered with that name, and «Чи правда,
    що кота звуть Пушок?» is «так» for it alone."""
    given: dict[str, str] = {}
    out = []
    for p in sorted(scene.props, key=lambda p: p.moment):
        if p.action:
            keys = {role: e.key for role, e in p.args.items()}
            for f in actions[p.action].add:
                if f[0] == "named" and all(r in keys for r in f[1:]):
                    given[keys[f[1]]] = keys[f[2]]
        if p.pred in ("be_named", "call_pet"):
            pet, name = p.args["animal"].key, p.args["name"].key
            if given.get(pet) != name:
                out.append(f"name: «{p.pred}» says {name}, the pet is named {given.get(pet)}")
    for q in scene.questions:
        if q.kind is Ask.NAME:
            pet = q.about.args["animal"].key
            if q.entity is None or q.entity.key != given.get(pet):
                out.append(f"name: answered {q.entity and q.entity.key}, "
                           f"the pet is named {given.get(pet)}")
        elif q.kind is Ask.YESNO and q.about.pred == "be_named":
            pet, name = q.about.args["animal"].key, q.about.args["name"].key
            if q.yes != (given.get(pet) == name):
                out.append(f"name: «is it called {name}» answered {q.yes}, "
                           f"the pet is named {given.get(pet)}")
    return out


def kinds(lang: Language, scene, library: Library, text: str | None = None) -> list[str]:
    """A thing is first named as itself («груша»); a later word for it
    («фрукт») must be one of its kinds, must fit nothing else in the
    scene, and must be said — not hidden behind a pronoun. Every «is it a
    kind of» answer holds to the chain."""
    first: dict = {}
    for e in (e for p in scene.props for e in p.args.values() if e.object):
        first.setdefault(e.key, e)
    words = set(re.findall(r"[\w']+", _told(lang, scene, text).lower()))
    out = []
    for e in {e for p in scene.props for e in p.args.values() if e.object}:
        thing = first[e.key].object
        if e.object == thing:
            continue
        if e.object not in library.ancestors(thing):
            out.append(f"kind: «{thing}» called «{e.object}»")
        mates = [o.object for k, o in first.items() if k != e.key
                 and e.object in (o.object, *library.ancestors(o.object))]
        if mates:
            out.append(f"kind: «{e.object}» fits «{thing}» and «{mates[0]}»")
        forms = {v.lower() for k, v in lang.objects[e.object].items() if k != "gender"}
        if not words & forms:
            out.append(f"kind: the text never says «{e.object}»")
    for q in scene.questions:
        if q.kind is Ask.YESNO and q.about.pred == "is_kind":
            theme, kind = q.about.arg("theme").object, q.about.arg("kind").object
            if q.yes != (kind in library.ancestors(theme)):
                out.append(f"kind: «is {theme} a {kind}» answers {q.yes}")
    return out


def _told(lang: Language, scene, text: str | None) -> str:
    """The scene's text without its questions: as given, the checks of
    one scene share one rendering (`check`), or rendered here."""
    return lang.render(scene, with_questions=False) if text is None else text


def layouts(lang: Language, scene) -> list[str]:
    """Every presentation form (`core/forms.py`) says what the plain text
    says and no more: the same story, the same questions with the same
    answers, a question asked first with its frame after it. A title
    names only who and what the scene has, in their own words. A list, a
    table, a retelling and a dialogue are read back on their own."""
    text = lang.render(scene)
    story = text.split("\n")[0]
    frames = forms.listed(lang.forms["asked_first"])
    found = (listed_layout(lang, scene, text) + table_layout(lang, scene, text)
             + summary_layout(lang, scene, text) + dialogue_layout(lang, scene, text)
             + told_layout(lang, scene, text))
    # a bare follow-up asks on from the question right before it: «Чому?»
    # of the feeling just asked, «А потім?» and «А коли?» of the event just
    # told, «А книжка?» after a «where»
    for before, q in zip([None, *scene.questions], scene.questions):
        if q.bare and not story_follows(before, q):
            found.append(f"follow-up: a bare «{q.kind.value}» not right after the question it follows")
    outs = [text, forms.told(lang, scene, text)] + (
        [lang.render(scene, listed=True)] if forms.listable(scene) else [])
    for form in (f for f in forms.LAYOUTS if f != "listed"):
        out = forms.lay(lang, scene, text, form)
        outs.append(out)
        if forms.body(out) != [story]:
            found.append(f"form {form}: the story is not the plain one: «{out}»")
        asked = forms.pairs(out)
        if form == "asked_first" and asked and out.startswith("> "):
            first, answer = asked[0]
            if not any(first.endswith(" " + f) for f in frames):
                found.append(f"form {form}: no frame after «{first}»")
            asked[0] = (next((first[:-len(f) - 1] for f in frames if first.endswith(" " + f)),
                             first), answer)
        if sorted(asked) != sorted(forms.pairs(text)):
            found.append(f"form {form}: other questions than the plain text: «{out}»")
    found += [f"form: a bare follow-up not right after the question it follows: «{out}»"
              for out in outs if not _bare_follows(lang, out)]
    head = forms.title(lang, scene)
    if head:
        words = {w.lower() for e in {e for p in scene.props for e in p.args.values()}
                 for k, form in lang.word(e).items()
                 if isinstance(form, str) and k != "gender" for w in form.split()}
        later = lang.determiner.get("later", {})     # by case, or by gender alone
        later = later.get("nom", {}) if isinstance(later.get("nom"), dict) else later
        articles = [w for w in later.values() if isinstance(w, str)]
        # an article as the euphony joins it to the word: «l'œuf»
        words |= {w.lower() for a in articles for noun in sorted(words)
                  for w in lang._euphonic(f"{a} {noun}").split()}
        words |= {w.lower() for w in articles}
        words |= {w.lower() for w in lang.forms["and"].split() if "{" not in w}
        # as the euphony says them after a vowel and after a consonant:
        # «Ганна й…», «й учителька», «Daniel e Isabel»
        words |= {w.lower() for w in lang._euphonic(
            " ".join(f"а {w} й {w} {w} і" for w in sorted(words))).split()}
        words |= {w.lower() for b in ("Ina", "ana", "йа", "ана")
                  for w in lang._euphonic(lang.forms["and"].format(a="a", b=b)).split()}
        strange = [w for w in head.split() if w.lower() not in words]
        if strange or head.endswith(forms.ENDS) or "{" in head:
            found.append(f"title: «{head}» says {strange or 'more than a title'}")
    return found


def _bare_follows(lang: Language, out: str) -> bool:
    """Every bare follow-up of a record comes right after the question it
    follows and its answer, in whatever form the record is laid out:
    «Чому?» after «how does X feel», «А потім?» and «А коли?» after «what
    happened next» or «А потім?», «А книжка?» or «А друга?» after a
    «where», «А в Остапа?» after a «how many»."""
    def pattern(found: str | list[str], slot: str) -> re.Pattern:
        """Any of a form's wordings (`Language._form`), its slot anything."""
        return re.compile("(?:" + "|".join("> " + re.escape(t.replace("{theme_obj}", "{theme}")).replace(
            re.escape(slot), ".+") for t in ([found] if isinstance(found, str) else found)) + ")")

    def listed(found) -> set[str]:
        return {f"> {v}" for v in ([found] if isinstance(found, str) else found)}

    g = lang.questions
    why, after, when = listed(g["why_bare"]), listed(g["next_bare"]), listed(g["when_bare"])
    # «… «Дай мені грушу». Що було потім?»: a quote's stop takes the place of the clause's
    feel = pattern(g["feel"], "{who}")
    next_ = re.compile("> .+?" + r"\.?" + re.escape(g["next"].split("{clause}", 1)[1].lstrip(".")))
    where, where_bare = pattern(g["where"], "{theme}"), pattern(g["where_bare"], "{theme}")
    other = g.get("where_other", [])
    other = listed(list(other.values()) if isinstance(other, dict) else other)

    def loose(found) -> re.Pattern:
        """Any of a form's wordings, every slot anything, and a word of
        one or two letters after the first any short word: euphony makes
        «в Олі» «у Сергія»."""
        def one(t: str) -> str:
            out, first = [], True
            for part in re.split(r"(\{[^}]*\})", t):
                if part.startswith("{"):
                    out.append(".+")
                    continue
                for x in re.split(r"(\w+)", part):
                    short = re.fullmatch(r"\w{1,2}", x) and not first
                    first = first and not re.fullmatch(r"\w+", x)
                    out.append(r"\w{1,3}" if short else re.escape(x))
            return "> " + "".join(out)
        return re.compile("(?:" + "|".join(one(t) for t in ([found] if isinstance(found, str) else found)) + ")")

    def asked_as(found) -> re.Pattern:
        """A line of any of a form's wordings: its words of three letters
        or more in their order; the rest may be anything, as a slot,
        euphony and elision («¿Cuántos…», «Combien d'œufs») change it."""
        def one(t: str) -> str:
            said = [w for w in re.findall(r"\w+", re.sub(r"\{[^}]*\}", " ", t)) if len(w) >= 3]
            return "> " + "".join(".*" + re.escape(w) for w in said) + ".*"
        return re.compile("(?:" + "|".join(one(t) for t in ([found] if isinstance(found, str) else found)) + ")")

    many = asked_as(g["how_many"]) if "how_many_bare" in g else None
    many_bare = loose(g["how_many_bare"]) if "how_many_bare" in g else None
    lines = out.split("\n")
    for k, line in enumerate(lines):
        # «А в Ганни?» reads as «А книжка?» too: either question may lead to it
        places = [where, where_bare] if where_bare.fullmatch(line) or line in other else []
        counts = [many, many_bare] if many_bare is not None and many_bare.fullmatch(line) else []
        leads = (([feel] if line in why else [next_] if line in after | when else [])
                 or places + counts or None)
        if leads is None:
            continue
        lead = lines[k - 2] if k >= 2 else ""
        if not (lines[k - 1].startswith("< ") and (any(p.fullmatch(lead) for p in leads)
                                                    or (line in after | when and lead in after))):
            return False
    return True


ITEM = re.compile(r"(\d+)\. (.+)")


def listed_layout(lang: Language, scene, plain: str) -> list[str]:
    """The list form (`Language.listed`): an opening line, if any, then
    items numbered 1, 2, 3…, each a whole sentence that names who acts
    before any pronoun does. The questions after it are the plain text's:
    as many, and a yes, a no or an «unknown» where the plain text has
    one — their words may differ, as they reuse the words the list chose."""
    if not forms.listable(scene):
        return []
    out = lang.render(scene, listed=True)
    lines = forms.body(out)
    items = [ITEM.fullmatch(line) for line in lines]
    found = []
    head = [] if not lines or items[0] else [lines[0]]
    numbers = [int(m[1]) for m in items if m]
    if not numbers or not all(items[len(head):]):
        found.append(f"listed: not one opening line and numbered items: «{out}»")
    if numbers != list(range(1, len(numbers) + 1)):
        found.append(f"listed: numbered {numbers}")
    told = " ".join(head + [m[2] for m in items if m])
    if not all(m[2].endswith(forms.ENDS) for m in items if m):
        found.append(f"listed: an item is not a whole sentence: «{out}»")
    found += [f"listed: {problem}" for problem in
              early_pronouns(lang, scene, told) + thin_text(lang, scene, told)
              + broken_slots(lang, scene, told)]
    asked, plainly = forms.pairs(out), forms.pairs(plain)
    fixed = {lang.answers[k] for k in ("yes", "no", "unknown")}
    if len(asked) != len(plainly) or any(
            (a in fixed or b in fixed) and a != b
            for (_, a), (_, b) in zip(asked, plainly)):
        found.append(f"listed: other answers than the plain text: «{out}»")
    return found


ROW = re.compile(r"\| (.+?) \| (.+?) \|")


def table_layout(lang: Language, scene, plain: str) -> list[str]:
    """The table form (`forms.table`): its line before, its two column
    heads, a row for each fact it says, and at most the rest of the
    story told as text after it. A cell says only words the plain text
    or the words of the scene's people and things say. The text after
    it names who acts before any pronoun does, and the questions are
    the plain text's: as many, and the same yes, no or «unknown»."""
    kind, facts = forms.tabled(scene)
    if not kind:
        return []
    out = forms.table(lang, scene)
    frame = lang.forms["table"]
    lines = forms.body(out)
    found = []
    head = [frame["lead"], f"| {' | '.join(frame[kind])} |", "|---|---|"]
    rows = [ROW.fullmatch(line) for line in lines[3:3 + len(facts)]]
    prose = lines[3 + len(facts):]
    if lines[:3] != head or len(rows) != len(facts) or not all(rows) or len(prose) > 1:
        found.append(f"table: not a line, two heads and a row a fact: «{out}»")
        return found
    words = {w for w in re.findall(r"[\w'’-]+", plain.lower())}
    words |= {w.lower() for e in {e for p in scene.props for e in p.args.values()}
              for k, form in lang.word(e).items()
              if isinstance(form, str) and k != "gender" for w in form.split()}
    # a cell says the nominative where the text says another case:
    # «Jedna gruszka», «Żółta parasolka» for «miała jedną żółtą…»
    things = {e for p in scene.props for e in p.args.values() if e.object}
    words |= {w.lower() for e in things if e.trait
              for w in lang.adjective(e.trait, lang.gender(e), "nom").split()}
    words |= {w.lower() for p in facts if p.count
              for w in lang.counted_phrase(p.args["theme"], "nom", p.count).split()}
    # a cell opens a line: «У коробці» where the text says «в коробці»
    for pair in ({"у", "в"}, {"і", "й"}):
        if pair & words:
            words |= pair
    cells = [cell for m in rows for cell in m.groups()]
    strange = [w for cell in cells for w in re.findall(r"[\w'’-]+", cell.lower())
               if w not in words]
    if strange:
        found.append(f"table: cells say {strange}: «{out}»")
    told = " ".join([m[1] for m in rows] + prose)
    found += [f"table: {problem}" for problem in
              early_pronouns(lang, scene, told) + broken_slots(lang, scene, " ".join(cells + prose))
              + (thin_text(lang, scene, prose[0]) if prose else [])]
    asked, plainly = forms.pairs(out), forms.pairs(plain)
    fixed = {lang.answers[k] for k in ("yes", "no", "unknown")}
    if len(asked) != len(plainly) or any(
            (a in fixed or b in fixed) and a != b
            for (_, a), (_, b) in zip(asked, plainly)):
        found.append(f"table: other answers than the plain text: «{out}»")
    return found


def _words_of(lang: Language, scene, props, *more: str) -> set[str]:
    """The words a retelling or a dialogue may say of `props`: every word
    of the language's templates for them, in each variant and device,
    every form of their verbs, of the scene's people and things, the
    pronouns, the articles, the joins and links of the language, and the
    words of `more`, each as the euphony may say it."""
    texts = list(more)
    for prop in props:
        for key, found in lang.templates.items():
            if key in (prop.pred, f"told_{prop.pred}") or key.startswith(f"{prop.pred}_"):
                texts += forms.listed(found)
        texts += [found for device in lang.devices.values()
                  if isinstance(device, dict) and isinstance(found := device.get(prop.pred), str)]
    texts += [t for key, found in lang.templates.items()
              if key.startswith(("join_", "link_")) for t in forms.listed(found)]
    words = set()
    for text in texts:
        words |= {w.lower() for w in WORD.findall(re.sub(r"\{[^}]*\}", " ", text))}
        for verb in re.findall(r"\{V:(\w+)", text):
            words |= {w.lower() for form in _strings(lang.verbs.get(verb, {}))
                      for w in WORD.findall(form)}
    words |= {w.lower() for e in {e for p in scene.props for e in p.args.values()}
              for k, form in lang.word(e).items()
              if isinstance(form, str) and k != "gender" for w in WORD.findall(form)}
    words |= {w.lower() for table in (lang.pronouns, lang.persons, lang.determiner)
              for form in _strings(table) for w in WORD.findall(form)}
    # as the euphony says them after a vowel and after a consonant, and
    # before one: «удома» for «вдома», «й» for «і», «e Irene» for «y»
    return words | {w.lower() for w in WORD.findall(lang._euphonic(
        " ".join(f"а {w} й {w} {w} і {w} Ina" for w in sorted(words))))} - {"ina"}


def _strings(data) -> list[str]:
    """Every string in a grammar entry, however deep: forms by tense and
    gender, variants in a list."""
    if isinstance(data, dict):
        return [s for value in data.values() for s in _strings(value)]
    if isinstance(data, list):
        return [s for value in data for s in _strings(value)]
    return [data] if isinstance(data, str) else []


def told_layout(lang: Language, scene, plain: str) -> list[str]:
    """The story as the answer to a request (`forms.told`): one of the
    language's requests, for any story or one about a thing the scene
    has, in the case the language says it in; the plain story as the
    answer; then the plain text's questions."""
    out = forms.told(lang, scene, plain)
    g = lang.forms["told"]
    things = {lang.noun(e, g["case"], known=False) for p in scene.props for e in p.args.values()
              if e.concept in forms.TOPICS}
    allowed = ({capitalized(lang._euphonic(w)) for w in forms.listed(g["any"])}
               | {capitalized(lang._euphonic(w.format(x=x))) for w in forms.listed(g["about"])
                  for x in things})
    lines = out.split("\n")
    found = []
    if not lines[0].startswith("> ") or lines[0][2:] not in allowed:
        found.append(f"told: a request the grammar does not say, or of what the story has not: «{out}»")
    if forms.body(out) != [plain.split("\n")[0]]:
        found.append(f"told: the story is not the plain one: «{out}»")
    if forms.pairs(out) != forms.pairs(plain):
        found.append(f"told: other questions than the plain text: «{out}»")
    return found


def summary_layout(lang: Language, scene, plain: str) -> list[str]:
    """The retelling (`forms.summary`): the plain text as it is, then the
    question that asks for it, one of the language's, and its answer: one
    sentence, shorter than the story, that says only words of the story,
    of its people and things, the pronouns and the join — no person, no
    thing and no act the story does not have — and names who it is about
    before a pronoun does. The other questions are the plain text's."""
    story = plain.split("\n")[0]
    retold = forms.summary(lang, scene, story)
    if not retold:
        return []
    out = forms.lay(lang, scene, plain, "summary")
    found = []
    if forms.body(out) != [story]:
        found.append(f"summary: the story is not the plain one: «{out}»")
    asked = forms.pairs(out)
    frames = forms.listed(lang.forms["summary"]["ask"])
    if (not asked or asked[0][0] not in frames or not asked[0][0].endswith(forms.ENDS)
            or asked[0][1] != retold):
        found.append(f"summary: no retelling asked first: «{out}»")
    if sorted(asked[1:]) != sorted(forms.pairs(plain)):
        found.append(f"summary: other questions than the plain text: «{out}»")
    if (not retold.endswith(".") or re.search(r"[.!?] ", retold)
            or len(retold.split()) >= len(story.split())):
        found.append(f"summary: «{retold}» is not one sentence shorter than the story")
    allowed = _words_of(lang, scene, scene.props, story, lang.forms["summary"]["join"])
    strange = sorted({w for w in WORD.findall(retold.lower()) if not _elided(w, allowed)})
    if strange:
        found.append(f"summary: «{retold}» says {strange}, which the story does not")
    # who it is about, in the story's words: the names it says, and no other
    people = {form for e in {e for p in scene.props for e in p.args.values()
                             if e.concept is Concept.PERSON}
              for k, form in lang.word(e).items() if isinstance(form, str) and k != "gender"}
    names = {form for entry in lang.names for k, form in entry.items() if k != "gender"}
    if strange := sorted(set(WORD.findall(retold)) & names - people):
        found.append(f"summary: «{retold}» names {strange}, who are not in the story")
    if named := forms.twice(lang, scene.props, retold):
        found.append(f"summary: «{retold}» names {named} twice")
    found += [f"summary: {problem}" for problem in
              early_pronouns(lang, scene, retold) + broken_slots(lang, scene, retold)]
    return found


def dialogue_layout(lang: Language, scene, plain: str) -> list[str]:
    """The dialogue (`forms.dialogue`): two to four lines in the language's
    dash or quotes, each whole sentences. The first line of each speaker
    names the other, a person of the scene, and nobody names themselves;
    each says only steps they took (`forms.turns`), in the first person,
    where the language's verbs have a form for it (`past1`). The questions
    are the plain text's, or «who did it» answered by one of the two; no
    answer names a person or a thing the lines do not."""
    out = forms.dialogue(lang, scene)
    if not out:
        return []
    said = forms.turns(lang, scene)
    lines = [line for line in out.split("\n") if not line.startswith(("> ", "< "))]
    head, _, tail = lang.talk["prose"]["open"].partition("{s}")
    found = []
    if not 2 <= len(lines) <= 4 or len(lines) != len(said) or not all(
            line.startswith(head) and line.endswith(tail) for line in lines):
        found.append(f"dialogue: not two to four lines of direct speech: «{out}»")
        return found
    texts = [line[len(head):len(line) - len(tail)] for line in lines]
    if not all(text.endswith(forms.ENDS) for text in texts) or "{" in out:
        found.append(f"dialogue: a line is not whole sentences: «{out}»")

    def forms_of(e) -> set[str]:
        return {form for key, form in lang.word(e).items()
                if isinstance(form, str) and key != "gender"}

    called = set()
    for (who, to, props), text in zip(said, texts):
        words = set(WORD.findall(text))
        if forms_of(who) & words:
            found.append(f"dialogue: {lang.noun(who, 'nom')} names themselves: «{text}»")
        if who.key not in called:
            first = WORD.findall(text)[0] if WORD.findall(text) else ""
            if first not in forms_of(to):
                found.append(f"dialogue: «{text}» does not name the one it is said to")
            called.add(who.key)
        me = lang.personal("1", who, "nom")     # «я», «I»; a verb's ending in es, pl
        # or elided before a vowel: «j'ai» says «je»
        cut = {part.lower() for w in words for part in re.findall(r"(\w+)['’]", w)}
        if me and me.lower() not in {w.lower() for w in words} and not any(
                me.lower().startswith(part) and len(me) == len(part) + 1 for part in cut):
            found.append(f"dialogue: {lang.noun(who, 'nom')} does not say «{me}»: «{text}»")
        doers = {p.args["agent"].key for p in props if "agent" in p.args}
        if doers != {who.key}:
            found.append(f"dialogue: {lang.noun(who, 'nom')} tells what others did: «{text}»")
        persons = any("past1" in forms for forms in lang.verbs.values())
        for p in props:
            for template in forms.listed(lang.templates.get(p.pred, [])):
                for verb, role in re.findall(r"\{V:(\w+):(\w+)\}", template):
                    if persons and p.args.get(role) == who and "past1" not in lang.verbs[verb]:
                        found.append(f"dialogue: no first person of «{verb}» for «{text}»")
    plainly = set(forms.pairs(plain))
    asked = forms.pairs(out)
    speakers = {lang.noun(who, "nom") for who, _, _ in said}
    everyone = {e for p in scene.props for e in p.args.values()}
    lined = set(WORD.findall(" ".join(texts)))
    if not asked:
        found.append(f"dialogue: no question: «{out}»")
    # a question of the story, as the lines word it: «Бо Федір переніс
    # олівець на полицю» after «я переніс його на полицю»
    words = _words_of(lang, scene, [p for _, _, props in said for p in props],
                      *texts, *_strings(lang.answers))
    for question, answer in asked:
        if (question, answer) not in plainly and answer.rstrip(".") not in speakers and (
                {w for w in WORD.findall(answer.lower()) if not _elided(w, words)}):
            found.append(f"dialogue: «{question} {answer}» asks what the lines do not say")
        named = set(WORD.findall(answer))
        for e in everyone:
            if forms_of(e) & named and not forms_of(e) & lined and e.key not in {
                    w.key for w, _, _ in said}:
                found.append(f"dialogue: «{answer}» names {lang.noun(e, 'nom')},"
                             " whom the lines do not")
    return found


def broken_slots(lang: Language, scene, text: str | None = None) -> list[str]:
    """A slot that was not filled: a curly brace is left in the text."""
    text = _told(lang, scene, text)
    return [f"unfilled-slot: «{text}»"] if "{" in text else []


def thin_text(lang: Language, scene, text: str | None = None) -> list[str]:
    """Sentences that add nothing: too short or repeated verbatim."""
    sentences = [s.strip() for s in _told(lang, scene, text).split(". ") if s.strip()]
    out = []
    for sentence in sentences:
        if len(sentence.split()) < 2:
            out.append(f"short-sentence: «{sentence}»")
    seen = set()
    for sentence in sentences:
        if sentence in seen:
            out.append(f"same-sentence: «{sentence}» twice")
        seen.add(sentence)
    return out


def early_pronouns(lang: Language, scene, text: str | None = None) -> list[str]:
    """A pronoun before the name: the reader does not yet know who it is."""
    text = _told(lang, scene, text)
    # a line about no one holds no pronoun: "It was winter", «Llovía»;
    # nor do the words a template starts with: "It was Anna's birthday",
    # in each of its variants: "It was a hot day, and Tom came to the river"
    for p in scene.props:
        found = lang.templates.get(p.pred)
        for template in [found] if isinstance(found, str) else found or []:
            said = template if not (p.args or "{" in template) else template.split("{", 1)[0].strip()
            if said:
                text = re.sub(rf"(?<!\w){re.escape(said)}(?!\w)", " ", text, flags=re.I)
    names = {form for p in [*lang.names, *lang.held_names,
                            *(w for ws in lang.roles.values() for w in ws)]
             for key, form in p.items() if key != "gender"}
    # «Мама» at a sentence's start; «abuela» of «la abuela»
    names |= {capitalized(form) for form in names} | {form.split()[-1] for form in names}
    words = re.sub("[«»“”„]", " ", text).split()
    pronouns = {v for table in ("subj", "obj", "gen", "genp", "insp", "dat")
                for v in lang.pronouns.get(table, {}).values()}
    # nor is a verb's own word, said in a template or by a verb slot: the
    # «il» of «il y avait»
    impersonal = {form for forms in lang.verbs.values() for form in forms.values()
                  if isinstance(form, str) and " " in form.strip()
                  and pronouns & set(form.split())}
    for form in sorted(impersonal, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(form)}(?!\w)", " ", text, flags=re.I)
    words = re.sub("[«»“”„]", " ", text).split()
    # a thing the text has named may be said by its pronoun before anyone
    # is named: «Il y avait une flaque. Elle gela, parce que…» — the
    # pronoun of that thing's gender, not any: «Il y avait une pomme. Il…»
    # is still someone not yet named
    things: dict[str, set[str]] = {}
    for entity in {e.key: e for p in scene.props for e in p.args.values()
                   if e.concept is not Concept.PERSON and e.object}.values():
        said = {lang.pronoun(entity, case).lower()
                for case in ("subj", "obj", "gen", "genp", "insp", "dat")} - {""}
        for key, form in lang.word(entity).items():
            if isinstance(form, str) and key not in ("gender", "object"):
                things.setdefault(form.lower(), set()).update(said)
    seen_name = False
    named: set[str] = set()              # the pronouns of the things named so far
    for word in words:
        clean = word.strip(".,:!?")
        if clean not in names:              # «d'Antoine» names Antoine
            clean = re.sub(r"^\w+['’](?=\w)", "", clean) if re.sub(
                r"^\w+['’](?=\w)", "", clean) in names else clean
        if clean in names:
            seen_name = True
        elif clean.lower() in things:
            named |= things[clean.lower()]
        elif clean.lower() in pronouns and not seen_name and clean.lower() not in named:
            return [f"early-pronoun: «{clean}» before the first name"]
    return []


def records_of(module, lang: Language, *more) -> list[tuple]:
    """A record type's records as the corpus tells them: written with a
    marker for each name, then read with the slots' own names
    (core/names.py). The corpus gives the same text other names."""
    return [(*r[:-1], roster.plain(lang, r[-1]))
            for r in module.records(roster.marked(lang), *more)]


def sums(lang: Language, library: Library, seed: int) -> list[str]:
    """Read the numbers back from the words of each arithmetic record:
    the question says the sum's numbers, in order, and the answer — the
    one the operation gives, within 1–100 (things: 1–10); for even or
    odd, the word that the number read back calls for."""
    phrases: dict[tuple[str, ...], int] = {}
    for n, numeral in lang.numerals.items():
        phrases |= {tuple(WORD.findall(form.lower())): int(n) for form in _leaves(numeral)}
    phrases |= {tuple(WORD.findall(arithmetic.number(lang, n).lower())): n
                for n in range(1, arithmetic.BIG + 1)}
    # a sum typed in words may be answered with its steps in words
    g = lang.arithmetic.get("steps", {})
    step_at = re.compile(re.escape(g.get("step", "")).replace(re.escape("{x}"), "(.+?)")
                         .replace(re.escape("{y}"), "(.+?)").replace(re.escape("{z}"), "(.+)")
                         .replace(re.escape("{op}"), "(" + "|".join(re.escape(g.get(o, o)) for o in ("add", "sub")) + ")"))
    by_word = {g.get("add"): "add", g.get("sub"): "sub"}
    so_said = arithmetic.closers(lang)

    def worked(said: str, expected: int) -> bool:
        """Steps in words, each worked out again, the last giving what `so` says."""
        steps, _, so = said.rpartition(". ")
        last = None
        for step in steps.split(", "):
            m = step_at.fullmatch(step[:1].lower() + step[1:])
            numbers = [_numbers(m.group(i), phrases) for i in (1, 3, 4)] if m else []
            if not m or any(len(n) != 1 for n in numbers):
                return False
            (x,), (y,), (z,) = numbers
            if OPERATION[by_word[m.group(2)]](x, y) != z:
                return False
            last = z
        word = arithmetic.number(lang, expected)
        return (len(steps.split(", ")) >= 2 and last == expected
                and so in {lang.fill(v.format(n=arithmetic.HOLE)).replace(arithmetic.HOLE, word) for v in so_said})

    found = []
    for s in arithmetic.sums(library, random.Random(seed)):
        for template in arithmetic.templates(lang, s.op, s.past_ten):
            text = roster.plain(lang, arithmetic.render(roster.marked(lang), s, template, library))
            asked, said = text.split("\n")
            question, answer = _numbers(asked, phrases), _numbers(said, phrases)
            # a number word of the wording itself is no number of the sum:
            # «ein Viertel von acht»
            for own in _numbers(re.sub(r"\{[^}]*\}", " ", template), phrases):
                if own in question:
                    question.remove(own)
            if s.op in ("add", "sub") and ", " in said and arithmetic.typed(lang, template, s.op):
                expected = OPERATION[s.op](*question) if len(question) == 2 else None
                if (question != [s.a, s.b] or expected is None or max(question) < arithmetic.TOP
                        or not worked(said[2:], expected)):
                    found.append(f"arithmetic: steps in words the numbers do not give: «{text}»")
                continue
            if s.op == "parity":
                odd = "odd" if question and question[0] % 2 else "even"
                right = not answer and said[2:].rstrip(".").lower() == \
                    lang.arithmetic["parity_answers"][odd].lower()
            else:
                takes = 1 if s.op in arithmetic.ONE_NUMBER else 2
                expected = OPERATION[s.op](*question) if len(question) == takes else None
                top = arithmetic.TOP if s.op in arithmetic.COUNTED else arithmetic.BIG
                right = answer == [expected] and 1 <= expected <= top
            if question != [s.a, s.b][:1 if s.op in arithmetic.ONE_NUMBER else 2] \
                    or not right or "{" in text:
                found.append(f"arithmetic: «{text}»")
    return found + written_sums(lang, library, seed)


def written_sums(lang: Language, library: Library, seed: int) -> list[str]:
    """Read each sum written in digits back from its question alone: the
    two numbers and the sign between them, or the wording of a
    comparison, a half, a quarter, even or odd; the answer must be what
    that gives, in digits. Steps come only for a sum or difference with
    a number past nine; each is worked out again, and the last gives the
    answer that `so` then says."""
    g = lang.arithmetic["digits"]
    by_sign = {sign: op for op, signs in g["signs"].items() for sign in signs}
    signs = "|".join(map(re.escape, by_sign))
    sign_at = re.compile(r"(\d+)( ?)(" + signs + r")\2(\d+)")
    step_at = re.compile(r"(\d+) (" + signs + r") (\d+) = (\d+)")
    def variants(found) -> list[str]:
        return [found] if isinstance(found, str) else list(found)

    found = []
    for w in arithmetic.written(arithmetic.sums(library, random.Random(seed))):
        text = arithmetic.render_written(lang, w)
        lines = text.split("\n")
        asked = lines[0][2:]
        numbers = [int(n) for n in re.findall(r"\d+", asked)]
        signed = sign_at.search(asked)
        op = by_sign[signed.group(3)] if signed else None
        if signed:
            expr, gap = signed.group(0), signed.group(2)
            frames = {arithmetic.said_frame(lang, f, expr, gap) for f in arithmetic.asks(lang)}
            ok = asked in frames
        else:
            # a wording of its own, said with the numbers read back
            ok = False
            for name in ("more", "less", "half", "quarter", "parity"):
                if any(capitalized(lang.fill(v.format(a=numbers[0], b=numbers[-1]))) == asked
                       for v in variants(g[name])) and numbers:
                    op, ok = name, True
        takes = 1 if op in arithmetic.ONE_NUMBER else 2
        if not ok or len(numbers) != takes or len(lines) != 2:
            found.append(f"arithmetic in digits: not what the grammar says: «{text}»")
            continue
        if op == "parity":
            expected = lang.arithmetic["parity_answers"]["odd" if numbers[0] % 2 else "even"]
        else:
            value = OPERATION[op](*numbers)
            expected = (str(value) if value is not None and 1 <= value < arithmetic.WRITTEN_TOP
                        else None)
        answer = lines[1][2:]
        if expected is None:
            found.append(f"arithmetic in digits: an answer the numbers do not give: «{text}»")
        elif answer != f"{capitalized(expected)}.":
            says = {lang.fill(v.format(n=arithmetic.HOLE)).replace(arithmetic.HOLE, expected)
                    for v in arithmetic.closers(lang)}
            worked, _, so = answer.partition(". ")
            steps = worked.split(", ")
            done = [step_at.fullmatch(step) for step in steps]
            right = all(m and OPERATION[by_sign[m.group(2)]](int(m.group(1)), int(m.group(3)))
                        == int(m.group(4)) for m in done)
            if (op not in ("add", "sub") or max(numbers) < arithmetic.TOP or len(steps) < 2
                    or not right or done[-1].group(4) != expected or so not in says):
                found.append(f"arithmetic in digits: steps or an answer the numbers do not give: «{text}»")
    return found + mixed_sums(lang)


def mixed_sums(lang: Language) -> list[str]:
    """Two operations in one expression, «2+2*2»: the expression read
    back from the question among the wordings of `asks`, worked out
    again as arithmetic is, the product first and brackets before it;
    the answer must be that number."""
    g = lang.arithmetic["digits"]
    times = {sign: "*" for sign in g["signs"]["mul"] if not sign.isalpha()}
    ops = {g["signs"]["add"][0]: "+", **{sign: "-" for sign in g["signs"]["sub"]}, **times}
    token = re.compile(r"\d+|[()]|" + "|".join(map(re.escape, sorted(ops, key=len, reverse=True))))
    step_at = re.compile(r"(\d+) (" + "|".join(map(re.escape, ops)) + r") (\d+) = (\d+)")
    expression = re.compile(r"[(\d][\d()" + re.escape("".join(ops)) + r" ]*[\d)]")
    found = []
    for m in arithmetic.mixed():
        text = arithmetic.render_mixed(lang, m)
        asked, _, said = text.partition("\n")
        expr = max(expression.findall(asked[2:]), key=len, default="")
        gap = " " if " " in expr else ""
        python = "".join(ops.get(t, t) for t in token.findall(expr))
        try:
            tree = ast.parse(python, mode="eval")
            value = _arithmetic(tree.body)
        except (SyntaxError, ValueError):
            value = None
        # two steps, the product or the brackets first, then what they give
        steps, _, so = said[2:].partition(". ")
        done = [step_at.fullmatch(step) for step in steps.split(", ")]
        first = "+-" if "(" in python else "*"
        right = (len(done) == 2 and all(done) and value is not None
                 and all(_arithmetic(ast.parse(f"{d.group(1)}{ops[d.group(2)]}{d.group(3)}", mode="eval").body)
                         == int(d.group(4)) for d in done)
                 and ops[done[0].group(2)] in first and int(done[1].group(4)) == value
                 and so in {lang.fill(v.format(n=arithmetic.HOLE)).replace(arithmetic.HOLE, str(value))
                            for v in arithmetic.closers(lang)})
        if (asked[2:] not in {arithmetic.said_frame(lang, f, expr, gap) for f in arithmetic.asks(lang)}
                or python.count("*") != 1 or not (python.count("+") + python.count("-")) == 1
                or not right):
            found.append(f"arithmetic, two operations: not what the expression gives: «{text}»")
    return found


def _arithmetic(node) -> int:
    """An expression of whole numbers, +, - and *, worked out."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
        a, b = _arithmetic(node.left), _arithmetic(node.right)
        return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}[type(node.op)]
    raise ValueError(ast.dump(node))


def clocks(lang: Language) -> list[str]:
    """Read the times and the hours back from the words of each clock
    record, as `sums` reads numbers, and count on a dial of half hours
    of its own: the question says the record's times and hours, and the
    answer is the time they give, or the hours between. Where a time and
    a number of hours are the same words («trois heures»), a phrase is
    either, and what the question asks says which the answer is."""
    def tokens(text: str) -> tuple[str, ...]:
        return tuple(WORD.findall(text.lower()))

    def mark(t: clock.Time) -> tuple[str, int]:
        return "t", t.hour % clock.DIAL * 2 + t.half

    phrases: dict[tuple[str, ...], tuple] = {}

    def add(words: tuple[str, ...], reading: tuple[str, int]) -> None:
        if reading not in phrases.get(words, ()):
            phrases[words] = (*phrases.get(words, ()), reading)

    for case in lang.clock["hours"]:
        for h in range(1, clock.DIAL + 1):
            for half in (False, True):
                add(tokens(clock.time(lang, clock.Time(h, half), case)), mark(clock.Time(h, half)))
    # hours in every case a question says them («in drei Stunden»)
    said_in = {"nom", "obj"} | {case for op in clock.OPERATIONS if isinstance(lang.clock.get(op), str)
                                for name, case in clock.SLOT.findall(lang.clock[op]) if name == "n"}
    for case in sorted(said_in):
        for n in range(1, clock.MOST + 1):
            add(tokens(clock.duration(lang, n, case)), ("d", 2 * n))
    add(tokens(lang.clock["half_hour"]), ("d", 1))

    def fits(line: str, want: list) -> bool:
        """Whether the line says these times and hours, in this order."""
        read = _numbers(line, phrases)
        return len(read) == len(want) and all(w in r for r, w in zip(read, want))

    dial = 2 * clock.DIAL
    found = []

    def plain(op: str, asked: str, said: str) -> bool:
        """A question and its answer: the time the hours give, or the
        hours between, read back from the words."""
        read = _numbers(asked, phrases)
        if len(read) != 2:
            return False
        for a in read[0]:
            for n in read[1]:
                if a[0] != "t":
                    continue
                if n[0] == "d" and op != "between":
                    sign = -1 if op == "earlier" else 1
                    if fits(asked, [a, n]) and fits(said, [("t", (a[1] + sign * n[1]) % dial)]):
                        return True
                elif n[0] == "t" and op == "between":
                    if fits(asked, [a, n]) and fits(said, [("d", (n[1] - a[1]) % dial)]):
                        return True
        return False

    for q, text in records_of(clock, lang):
        if q.around:
            # The whole dial, the hours left and the whole move, each
            # from the same time and read back on its own; the whole
            # dial comes back to that time, and the whole move's answer
            # is the hours left's.
            lines = text.split("\n")
            ok = (len(lines) == 6 and "{" not in text
                  and all(plain(q.op, lines[i], lines[i + 1]) for i in (0, 2, 4))
                  and fits(lines[0], [mark(q.a), ("d", dial)]) and fits(lines[1], [mark(q.a)])
                  and fits(lines[2], [mark(q.a), ("d", 2 * (q.n - clock.DIAL))])
                  and fits(lines[4], [mark(q.a), ("d", 2 * q.n)])
                  and _numbers(lines[3], phrases) == _numbers(lines[5], phrases))
            if not ok:
                found.append(f"clock: «{text}»")
            continue
        if q.stepped:
            # One hour at a time from the question's time, each step
            # starting where the step before ended, then the whole move
            # asked from the same time: every pair read back on its own.
            sign = -1 if q.op == "earlier" else 1
            lines = text.split("\n")
            ok = len(lines) == 2 * (q.n + 1) and "{" not in text
            at = mark(q.a)
            for i in range(0, len(lines) - 2, 2):
                want = ("t", (at[1] + sign * 2) % dial)
                ok = ok and fits(lines[i], [at, ("d", 2)]) and fits(lines[i + 1], [want])
                at = want
            ok = (ok and fits(lines[-2], [mark(q.a), ("d", 2 * q.n)]) and fits(lines[-1], [at])
                  and at[1] == (mark(q.a)[1] + sign * 2 * q.n) % dial)
            if not ok:
                found.append(f"clock: «{text}»")
            continue
        asked, said = text.split("\n")
        own = [mark(q.a)] + ([("d", 2 * q.n)] if q.n else [("d", 1)] if q.op == "half_later"
                             else [mark(q.b)])
        if own[1][0] == "d":
            sign = -1 if q.op == "earlier" else 1
            expected = ("t", (own[0][1] + sign * own[1][1]) % dial)
        else:
            expected = ("d", (own[1][1] - own[0][1]) % dial)
        if not fits(asked, own) or not fits(said, [expected]) or "{" in text:
            found.append(f"clock: «{text}»")
    return found


def calendars(lang: Language) -> list[str]:
    """Read the days, months, seasons and days on back from the words of
    each calendar record, as `clocks` reads times, and count on a week,
    a year and the seasons of its own: the question says the record's
    day, month or season, and the answer is the one it gives."""
    def tokens(text: str) -> tuple[str, ...]:
        return tuple(WORD.findall(text.lower()))

    sizes = {"day": calendar.WEEK, "month": calendar.YEAR, "season": calendar.SEASONS}
    phrases = {tokens(calendar.name(lang, kind, i, case)): (kind, i)
               for kind, size in sizes.items() for case in lang.calendar[kind + "s"]
               for i in range(size)}
    phrases |= {tokens(calendar.days(lang, n, case)): ("n", n)
                for case in ("nom", "obj") for n in range(2, calendar.MOST + 1)}
    numbers = {tokens(arithmetic.number(lang, n)): ("number", n) for n in calendar.COUNTED}
    steps = {"after": 1, "before": -1, "tomorrow": 1, "yesterday": -1}
    found = []
    week = calendar.WEEK
    for q, text in records_of(calendar, lang):
        if q.around:
            # The whole weeks, which come back to the same day, the days
            # left (tomorrow, if one) and the whole move, whose answer is
            # the days left's: each pair read back on its own.
            lines = text.split("\n")
            read = [_numbers(line, phrases) for line in lines]
            rest = q.n % week
            weeks = [("day", q.a), ("n", q.n - rest)]
            left = [("day", q.a)] + ([("n", rest)] if rest > 1 else [])
            day = [("day", (q.a + rest) % week)]
            ok = (len(lines) == 6 and "{" not in text and read[0] == weeks
                  and read[1] == [("day", q.a)] and read[2] == left and read[3] == day
                  and read[4] == [("day", q.a), ("n", q.n)] and read[5] == day)
            if not ok:
                found.append(f"calendar: «{text}»")
            continue
        if q.stepped:
            # Tomorrow one day at a time from the question's day, each
            # step starting where the step before ended, then the whole
            # move asked from the same day: every pair read back.
            lines = text.split("\n")
            ok = len(lines) == 2 * (q.n + 1) and "{" not in text
            at = q.a
            for i in range(0, len(lines) - 2, 2):
                question = _numbers(lines[i], phrases)
                answer = _numbers(lines[i + 1], phrases)
                ok = ok and question == [("day", at)] \
                    and answer == [("day", (at + 1) % calendar.WEEK)]
                at = (at + 1) % calendar.WEEK
            if ok:
                question = _numbers(lines[-2], phrases)
                answer = _numbers(lines[-1], phrases)
                ok = question == [("day", q.a), ("n", q.n)] and answer == [("day", at)]
            if not ok:
                found.append(f"calendar: «{text}»")
            continue
        lines = text.split("\n")
        if q.then >= 0:
            # «Які це?» names nothing, and the answer names every day,
            # month or season once, in order from the first
            kind = calendar.NAMED[q.a]
            if len(lines) != 4 or _numbers(lines[2], phrases) \
                    or _numbers(lines[3], phrases) != [(kind, i) for i in range(sizes[kind])]:
                found.append(f"calendar: «{text}»")
                continue
            lines = lines[:2]
        asked, said = lines
        question = _numbers(asked, phrases)
        answer = _numbers(said, phrases if q.op != "how_many" else numbers)
        own = ([] if q.op == "how_many" else [(q.asks, q.a)]
               + ([("n", q.n)] if q.op == "days_later" else []))
        expected = None
        if q.op == "how_many":
            expected = [("number", calendar.COUNTED[q.a])]
        elif len(question) == 1 and q.op in calendar.STEPS:
            kind, i = question[0]
            step = steps[q.op.rsplit("_", 1)[-1]]
            expected = [(kind, (i + step) % sizes[kind])]
        elif [k for k, _ in question] == ["day", "n"]:
            expected = [("day", (question[0][1] + question[1][1]) % calendar.WEEK)]
        elif [k for k, _ in question] == ["month"]:
            expected = [("season", (question[0][1] + 1) // 3 % calendar.SEASONS)]
        elif [k for k, _ in question] == ["season"]:
            first = 3 * question[0][1] - 1
            expected = [("month", (first + i) % calendar.YEAR) for i in range(3)]
        if question != own or answer != expected or "{" in text:
            found.append(f"calendar: «{text}»")
    return found


def read_back(known: dict, story: str) -> tuple | None:
    """What a story says, sentence by sentence, as `known` maps each
    sentence a record can say to its fact or rule; None where a sentence
    is not one of them."""
    sentences = [s.strip() for s in re.findall(r"[^.]+\.", story)]
    said = tuple(known.get(s) for s in sentences)
    return None if None in said or " ".join(sentences) != story else said


def read_together(known: dict, story: str, said, subject, most: int = 3) -> tuple | None:
    """As `read_back`, where a sentence may say several facts of one
    subject (core/together.py): «Стілець важчий за книжку, але легший
    за ліжко.» `said` tells facts of one subject as one sentence, so a
    sentence is read as the facts that say exactly it."""
    sentences = [s.strip() for s in re.findall(r"[^.]+\.", story)]
    read = [together.read(s, known, said, subject, most) for s in sentences]
    if None in read or " ".join(sentences) != story:
        return None
    return tuple(f for facts in read for f in facts)


def explanations(lang: Language) -> list[str]:
    """Read each explanation's rules back from its sentences, as the
    language says every rule of `explain.RULES`, and answer its questions
    from these rules alone, with frames of the grammar: the text must say
    only rules, and every answer must follow from what it says."""
    grammar = lang.explain
    known = {capitalized(lang.fill(explain.sentence(lang, r))) + ".": r for r in explain.RULES}
    found = []
    for e, text in records_of(explain, lang):
        story, *qa = text.split("\n")
        rules = read_back(known, story)
        if rules is None:
            found.append(f"explain: a sentence that is no rule: «{story}»")
            continue
        for (asked, said), q in zip(zip(qa[::2], qa[1::2]), e.questions):
            if q.kind == "why":
                chain = [s for t, s in rules if t == q.start and (s, q.clause) in rules]
                expected = (capitalized(lang.fill(grammar["because"].format(
                    first=explain.sentence(lang, (q.start, chain[0])),
                    second=explain.sentence(lang, (chain[0], q.clause))))) + "."
                    if len(chain) == 1 else None)
            elif q.kind == "yesno":
                expected = lang.answers["yes" if explain.holds(tuple(rules), q.start, q.clause)
                                        else "no"]
            else:
                needs = [s for s, x in rules if x == q.clause]
                expected = (capitalized(lang.fill(grammar["starts"][needs[0]])) + "."
                            if len(needs) == 1 else None)
            if said != f"< {expected}":
                found.append(f"explain: «{asked}» answered «{said}», the rules give «{expected}»")
        if len(qa) != 2 * len(e.questions) or "{" in text:
            found.append(f"explain: «{text}»")
    return found


def sciences(lang: Language) -> list[str]:
    """Read each science record's facts back from its sentences, as the
    language says every fact and rule core/science.py can, and answer
    its questions from these alone: the text must say only facts and
    rules, and every answer must follow from what it says."""
    grammar = lang.science
    facts = ([science.Fact("alive", t) for t in science.ALIVE + science.NOT_ALIVE]
             + [science.Fact("not_alive", t) for t in science.ALIVE + science.NOT_ALIVE]
             + [science.Fact("made_of", t, m) for t in science.MADE_OF
                for m in science.BEHAVES]
             + [science.Fact("trait", what=t) for t in science.TRAITS]
             + [science.Fact("behaves", what=m) for m in science.BEHAVES])
    known = {capitalized(lang.fill(science.sentence(lang, f))) + ".": f for f in facts}
    found = []
    for r, text in records_of(science, lang):
        story, *qa = text.split("\n")
        said = read_back(known, story)
        if said is None:
            found.append(f"science: a sentence that is no fact: «{story}»")
            continue
        for (asked, answer), q in zip(zip(qa[::2], qa[1::2]), r.questions):
            if q.kind == "why":
                if q.what in science.TRAITS:
                    first = science.Fact("alive", q.thing)
                    second = grammar["traits"][q.what]["yes"]
                else:
                    first = next((f for f in said if f.kind == "made_of" and f.thing == q.thing),
                                 None)
                    rule = next((f for f in said if f.kind == "behaves" and first
                                 and f.what == first.what
                                 and science.BEHAVES[f.what] == q.what), None)
                    second = rule and science.sentence(lang, rule)
                expected = (capitalized(lang.fill(grammar["because"].format(
                    first=science.sentence(lang, first), second=second))) + "."
                    if first in said and second else None)
            elif q.kind == "yesno":
                holds = science.holds(said, q.thing, q.what)
                expected = None if holds is None else lang.answers["yes" if holds else "no"]
            else:
                material = next((f.what for f in said
                                 if f.kind == "made_of" and f.thing == q.thing), "")
                expected = (capitalized(lang.fill(grammar["what_answer"].format(
                    **grammar["materials"][material]))) + "." if material else None)
            if answer != f"< {expected}":
                found.append(f"science: «{asked}» answered «{answer}», the text gives «{expected}»")
        if len(qa) != 2 * len(r.questions) or "{" in text:
            found.append(f"science: «{text}»")
    return found


def measures(lang: Language) -> list[str]:
    """Read each measure record's facts back from its sentences — only
    comparisons true in life (`measure.ORDERS`) and the shapes as they
    are — and answer its questions from these alone."""
    grammar = lang.measure
    facts = [measure.Fact("shape", s) for s in measure.SHAPES]
    for d, order in measure.ORDERS.items():
        facts += [measure.Fact(w, a, b) for w in (d, measure.LESS[d])
                  for a in order for b in order if a != b]
    known = {capitalized(lang.fill(measure.sentence(lang, f))) + ".": f for f in facts}
    found = []
    for r, text in records_of(measure, lang):
        story, *qa = text.split("\n")
        said = read_together(known, story, lambda fs: measure.said_together(lang, fs),
                             lambda f: (f.a, bool(f.b)), most=2)
        if said is None or measure.told(lang, said) != story:
            found.append(f"measure: a sentence that is no fact: «{story}»")
            continue
        for f in said:
            if f.b and not measure.holds([f], f.word, f.a, f.b) is measure.holds(
                    [measure.Fact(d, a, b) for d, order in measure.ORDERS.items()
                     for i, a in enumerate(order) for b in order[i + 1:]], f.word, f.a, f.b):
                found.append(f"measure: «{measure.sentence(lang, f)}» is not so in life")
        things = {t for f in said if f.b for t in (f.a, f.b)}
        shapes = {f.a for f in said if f.word == "shape"}
        for (asked, answer), q in zip(zip(qa[::2], qa[1::2]), r.questions):
            expected = None
            if q.kind == "which":
                a_is = measure.holds(said, q.word, q.a, q.b)
                if a_is is not None:
                    expected = grammar["answer"].format(
                        a=measure.subject(lang, q.a if a_is else q.b))
            elif q.kind == "most":
                tops = [t for t in things
                        if all(measure.holds(said, q.word, t, o) for o in things - {t})]
                if len(tops) == 1:
                    expected = grammar["answer"].format(a=measure.subject(lang, tops[0]))
            elif q.kind == "yesno":
                holds = measure.holds(said, q.word, q.a, q.b)
                if holds is not None:
                    expected = lang.answers["yes" if holds else "no"]
            elif q.a in shapes and q.kind == "corners":
                expected = lang.numeral(measure.SHAPES[q.a], grammar.get("corner_gender", "m"),
                                        "nom")
            elif q.kind == "shape":
                fits = [s for s in shapes if measure.SHAPES[s] == q.n]
                if len(fits) == 1:
                    expected = grammar["shapes"][fits[0]]["name"]
            elif q.a in shapes and q.kind == "has":
                expected = lang.answers["yes" if measure.SHAPES[q.a] else "no"]
            expected = expected and capitalized(lang.fill(expected)).rstrip(".") + "."
            if answer != f"< {expected}":
                found.append(f"measure: «{asked}» answered «{answer}», the text gives «{expected}»")
        if len(qa) != 2 * len(r.questions) or "{" in text:
            found.append(f"measure: «{text}»")
    return found


def geographies(lang: Language) -> list[str]:
    """Read each geography record's facts back from its sentences — any
    capital, continent, language, direction or river that is so in the
    world, in any form the grammar says it — after the people who say
    them, if two do, and the frame of its first sentence, if it has one;
    check the record says it so, and answer its questions from the facts
    alone: a city's continent and language through its country, a
    direction from one city to the next, a river's country through the
    capital it flows through. A fact not so in the world is no sentence
    the table holds, so it is read as no fact."""
    g = geography
    facts = [f for f in
             ([g.Fact("capital", city, k) for k, city in g.CAPITAL.items()]
              + [g.Fact("continent", k, z) for k, z in g.CONTINENT.items()]
              + [g.Fact("speaks", k, n) for k, n in g.LANGUAGE.items()]
              + [g.Fact("direction", a, b, w) for a in g.COORDS for b in g.COORDS if a != b
                 for w in g.AXES]
              + [g.Fact("river", r, c, s) for r, (c, s) in g.RIVERS.items()])
             if g.true(f)]
    table = lang.geography
    by_first: dict[str, dict] = {}
    for f in facts:
        for k in range(len(g.forms(table[f.kind]))):
            said = g.told(lang, g.sentence(lang, replace(f, form=k))) + "."
            by_first.setdefault(said.split(" ", 1)[0], {}).setdefault(said, replace(f, form=k))
    # countries of one language in one sentence, as the world has them, in each form
    for a, n in g.LANGUAGE.items():
        for b, m in g.LANGUAGE.items():
            if a != b and m == n:
                for k in range(len(g.forms(table["speaks"]))):
                    pair = (g.Fact("speaks", a, n, form=k), g.Fact("speaks", b, n))
                    said = g.said_together(lang, list(pair))
                    by_first.setdefault(said.split(" ", 1)[0], {}).setdefault(said, pair)
    people = {lang.names[i]["name"]: i for i in range(roster.PEOPLE)}
    # a frame names its person in the nominative or the genitive
    named = {**{lang.names[i].get("gen", lang.names[i]["name"]): i for i in range(roster.PEOPLE)},
             **people}
    line = re.compile(re.escape(table.get("line", "\0")).replace(re.escape("{name}"), "(.+?)")
                      .replace(re.escape("{text}"), "(.+)"))
    frames = [re.compile(re.escape(capitalized(t)).replace(re.escape("{name}"), "(?P<name>.+?)")
                         .replace(re.escape("{gen}"), "(?P<name>.+?)")
                         .replace(re.escape("{s}"), "(?P<s>.+)").replace(re.escape("{S}"), "(?P<s>.+)")
                         + r"\.") for t in g.forms(table.get("frames", []))]

    def read(sentence: str):
        found = by_first.get(sentence.split(" ", 1)[0], {})
        said = found.get(sentence)
        if isinstance(said, tuple):
            return list(said)
        return together.read(sentence, {k: v for k, v in found.items() if not isinstance(v, tuple)},
                             lambda fs: g.said_together(lang, fs), g.subject, most=2)

    def split(text: str) -> list[str]:
        return [s.strip() for s in re.findall(r"[^.]+\.", text)]

    found = []
    for r, text in records_of(g, lang):
        lines = text.split("\n")
        at = next(i for i, x in enumerate(lines) if x.startswith("> "))
        story, qa = lines[:at], lines[at:]
        voice: tuple = ()
        spoken = [line.fullmatch(x) for x in story]
        if len(story) == 2 and all(spoken) and all(m[1] in people for m in spoken):
            voice = ("dialogue", people[spoken[0][1]], people[spoken[1][1]])
            sentences = [s for m in spoken for s in split(m[2])]
        else:
            sentences = split(" ".join(story))
            for k, frame in enumerate(frames):
                m = frame.fullmatch(sentences[0]) if sentences else None
                if m and m.groupdict().get("name", next(iter(people))) in named:
                    voice = ("frame", k, named[m.groupdict().get("name", next(iter(people)))])
                    sentences[0] = g.told(lang, m["s"]) + "."
                    break
        said = [read(s) for s in sentences]
        said = None if None in said else tuple(f for fs in said for f in fs)
        if said is None or g.facts_line(lang, said, voice) != "\n".join(story):
            found.append(f"geography: a sentence that is no fact: «{' '.join(story)}»")
            continue
        found += [f"geography: «{g.sentence(lang, f)}» is not so in the world"
                  for f in said if not g.true(f)]
        for (asked, answer), q in zip(zip(qa[::2], qa[1::2]), r.questions):
            value = g.answer(said, q)
            expected = None if value is None else g.said(lang, q, value)
            if asked != f"> {g.told(lang, g.ask(lang, q, value))}" or answer != f"< {expected}":
                found.append(f"geography: «{asked}» answered «{answer}», the text gives «{expected}»")
        if len(qa) != 2 * len(r.questions) or "{" in text:
            found.append(f"geography: «{text}»")
    return found


def grids(lang: Language) -> list[str]:
    """Read each grid record's points back from its text — the drawing,
    row by row from the top, or the numbers of its first sentence — and
    answer its questions from those points alone."""
    table, size = lang.grid, grid.SIZE
    said = re.escape(table["point"].format(p="§P§", xy=table["xy"].format(x="§X§", y="§Y§")))
    point = re.compile(said.replace("§P§", "([A-Z])").replace("§X§", r"(\d+)")
                       .replace("§Y§", r"(\d+)"))
    found = []
    for r, text in records_of(grid, lang):
        lines = text.split("\n")
        qa = [line for line in lines if line[:2] in ("> ", "< ")]
        head = lines[:len(lines) - len(qa)]
        if head[-1] == "  " + " ".join(str(x) for x in range(size)):     # drawn
            points, rows = [], head[-size - 1:-1]
            for i, row in enumerate(rows):
                y, cells = size - 1 - i, row[2:].split(" ")
                if not row.startswith(f"{y} ") or len(cells) != size:
                    found.append(f"grid: a row of the drawing is not row {y}: «{row}»")
                points += [grid.Point(c, x, y) for x, c in enumerate(cells) if c != grid.EMPTY]
            sentences = head[:-size - 1]
        else:
            points = [grid.Point(p, int(x), int(y)) for p, x, y in point.findall(head[0])]
            sentences = head
        points = tuple(sorted(points, key=lambda p: p.name))
        if ([p.name for p in points] != list(grid.NAMES)
                or len({(p.x, p.y) for p in points}) != len(points)
                or not all(0 <= v < size for p in points for v in (p.x, p.y))):
            found.append(f"grid: not three points in three places on the grid: «{text}»")
            continue
        drawn = len(sentences) < len(head)
        landmarks = ()
        if drawn and sentences and sentences[0] == table["map"]["orientation"]:
            keys = {v: k for k, v in table["map"]["places"].items()}
            marks = sentences[-1].removesuffix(".").split(", ")
            landmarks = tuple(keys.get(m.partition(" — ")[2]) for m in marks)
            if (None in landmarks or len(landmarks) != len(grid.NAMES)
                    or len(set(landmarks)) != len(landmarks)):
                found.append(f"grid: invalid map legend «{sentences[-1]}»")
                continue
        if head not in [grid.opening(lang, grid.Record(points, drawn, rule, (), landmarks))
                        for rule in (True, False)]:
            found.append(f"grid: not what the grammar says of its points: «{head[0]}»")
        for (asked, answer), q in zip(zip(qa[::2], qa[1::2]), r.questions):
            question, expected = grid.exchange(lang, grid.Record(points, drawn, False, (), landmarks), q)
            if expected is None or asked != f"> {question}" or answer != f"< {expected}":
                found.append(f"grid: «{asked}» answered «{answer}», the points give «{expected}»")
        if len(qa) != 2 * len(r.questions) or "{" in text:
            found.append(f"grid: «{text}»")
    return found


def shapes(lang: Language) -> list[str]:
    """Read each shape record's letters back from its drawing, row by row
    from the top; tell from them what is drawn (rays from O, a circle
    round O, or the corners in order), draw it again, check it is the
    drawing, and answer the questions from those letters alone."""
    found = []
    for r, text in records_of(shape, lang):
        lines = text.split("\n")
        qa = [line for line in lines if line[:2] in ("> ", "< ")]
        head = lines[:len(lines) - len(qa)]
        size, cells = len(head) - 1, {}
        for i, row in enumerate(head[1:]):
            row_cells = row.split(" ")
            if len(row_cells) != size:
                found.append(f"shape: a row of the drawing is not {size} cells: «{row[:40]}…»")
                break
            cells |= {(x, size - 1 - i): c for x, c in enumerate(row_cells) if c != shape.EMPTY}
        letters = {c: xy for xy, c in cells.items() if c != shape.LINE}
        drawn = {xy for xy, c in cells.items() if c == shape.LINE}
        marks = tuple(shape.Mark(n, *letters[n]) for n in shape.LETTERS if n in letters)
        if (size not in shape.SIZES or len(letters) != len(marks)
                or len(set(letters.values())) != len(letters)):
            found.append(f"shape: not a drawing of {size} rows with its letters once: «{head[0]}»")
            continue
        if "O" in letters and "A" in letters:
            figure, radius = "angles", 0
        elif "O" in letters:
            figure = "circle"
            radius = round(min(math.dist(letters["O"], xy) for xy in drawn)) if drawn else 0
        else:
            figure, radius = "polygon", 0
        read = shape.Record(size, figure, marks, radius, r.questions)
        if figure == "polygon":
            figure = shape.shape_of(read) or ""
            read = shape.Record(size, figure, marks, 0, r.questions)
        if figure not in (*shape.KINDS, "angles") or (shape.lines(read) - set(letters.values())) != drawn:
            found.append(f"shape: the drawing is not its letters' {figure or 'figure'}: «{head[0]}»")
            continue
        if head != shape.opening(lang, read):
            found.append(f"shape: not what the grammar says of the drawing: «{head[0]}»")
        for (asked, answer), q in zip(zip(qa[::2], qa[1::2]), r.questions):
            value = shape.answer(read, q)
            expected = None if value is None else shape.said(lang, q, value)
            if asked != f"> {lang.fill(shape.ask(lang, q))}" or answer != f"< {expected}":
                found.append(f"shape: «{asked}» answered «{answer}», the drawing gives «{expected}»")
        if len(qa) != 2 * len(r.questions) or "{" in text:
            found.append(f"shape: «{head[0]}»")
    return found


def counted(lang: Language) -> list[str]:
    """Read each number record back: the numbers of every question from
    the slots of its template, the points of a line from the drawing —
    a letter's column on the line, the whole numbers written under the
    marks — the sides of a triangle from its sentence, and answer every
    question from what was read alone."""
    g = lang.numbers
    rules = [lang.fill(g[f"{kind}_rule"]) for kind in numbers.KINDS]
    functions = {name: f for f, name in g["functions"].items()}

    def slots(template: str, text: str) -> dict | None:
        """What fills the template's slots in the text: numbers, a
        function's name, an angle's letter; None where the text is not
        the template's, or a slot holds something else."""
        pattern = re.escape(template).replace(re.escape(" o "), " [ou] ")
        for slot in ("a", "b", "c", "f", "p"):
            pattern = pattern.replace(re.escape("{" + slot + "}"), f"(?P<{slot}>.+?)")
        m = re.fullmatch(pattern, text)
        if not m:
            return None
        read = {k: functions.get(v) if k == "f" else ({"A": "A", "B": "B"}.get(v) if k == "p"
                                                      else numbers.read(lang, v))
                for k, v in m.groupdict().items()}
        return None if None in read.values() else read

    found = []
    for r, text in records_of(numbers, lang):
        lines = text.split("\n")
        qa = [line for line in lines if line[:2] in ("> ", "< ")]
        head = lines[:len(lines) - len(qa)]
        rule = bool(head) and head[0] in rules
        read = numbers.Record(r.kind, rule, r.questions)
        if r.kind == "line":
            top, line, below = head[-3:]
            marks = [i for i, c in enumerate(line) if c == "|"]
            labels = [re.match(r"[−\d]+", below[i:]) for i in marks]
            whole = [int(m.group().replace(numbers.MINUS, "-")) if m else None for m in labels]
            if (set(line) != {"|", "-"} or marks != list(range(0, len(line), numbers.UNIT))
                    or None in whole or whole != list(range(whole[0], whole[0] + len(whole)))):
                found.append(f"numbers: no number line: «{text}»")
                continue
            start = whole[0]
            points = tuple((c, start * numbers.UNIT + i) for i, c in enumerate(top) if c != " ")
            if len(top) > len(line):
                found.append(f"numbers: a point off the line: «{text}»")
                continue
            read = numbers.Record("line", rule, r.questions, start, len(whole) - 1, points)
        if r.kind == "trig":
            sides = slots(g["triangle"], head[-1]) if head else None
            if not sides or any(e.form != "n" for e in sides.values()):
                found.append(f"numbers: no triangle: «{text}»")
                continue
            ac, bc, ab = (sides[k].a for k in "abc")
            if ac * ac + bc * bc != ab * ab:
                found.append(f"numbers: a triangle with no right angle at C: «{head[-1]}»")
                continue
            read = numbers.Record("trig", rule, r.questions, sides=(ac, bc, ab))
        if head != numbers.opening(lang, read):
            found.append(f"numbers: not what the grammar says: «{head[0] if head else text}»")
        for (asked, answer), q in zip(zip(qa[::2], qa[1::2]), r.questions):
            if r.kind != "line":           # the numbers as the question writes them
                got = slots(g[q.kind], asked[2:]) if asked.startswith("> ") else None
                if got is None:
                    found.append(f"numbers: «{asked}» is no question the grammar asks")
                    continue
                q = numbers.Question(q.kind, got.get("a", got.get("p")), got.get("b"),
                                     got.get("c"), got.get("f", ""))
            value = numbers.answer(read, q)
            expected = None if value is None else numbers.said(lang, q, value)
            if asked != f"> {lang.fill(numbers.ask(lang, q))}" or answer != f"< {expected}":
                found.append(f"numbers: «{asked}» answered «{answer}», the numbers give «{expected}»")
        if len(qa) != 2 * len(r.questions) or "{" in text:
            found.append(f"numbers: «{text}»")
    return found


def reasoned(lang: Language) -> list[str]:
    """Read each logic record back: each sentence of its first line
    among every statement and fact the grammar can say, of any of the
    predicates and any of the names, each question among every one it
    can ask; check the text is what the grammar says of what was read,
    that it can be so, and answer each question again."""
    g = lang.logic
    everyone = logic.Record("", False, tuple(range(len(lang.names))), (), ())
    sentences, questions = {}, {}
    for p in logic.PREDICATES:
        for i in everyone.people:
            for k in range(logic.count(lang, p)):
                for yes in (True, False):
                    f = logic.Fact(i, p, yes, k)
                    sentences.setdefault(lang.fill(logic.fact(lang, everyone, f)), f)
                questions.setdefault(logic.ask(lang, everyone, logic.Question(i, p, form=k)),
                                     logic.Question(i, p, form=k))
        for q in logic.PREDICATES:
            for form in logic.FORMS:
                for k in range(math.lcm(logic.count(lang, p), logic.count(lang, q))):
                    s = logic.Says(form, p, q, k)
                    if p != q:
                        sentences.setdefault(lang.fill(logic.statement(lang, s)), s)
                        questions.setdefault(logic.ask(lang, everyone, logic.Question(says=s)),
                                             logic.Question(says=s))
    rule = lang.fill(g["rule"])
    found = []
    for _, text in records_of(logic, lang):
        lines = text.split("\n")
        ruled = lines[0] == rule
        head, qa = lines[int(ruled)], lines[int(ruled) + 1:]
        told = [sentences.get(s) for s in re.split(r"(?<=\.) ", head)]
        if None in told or not qa or len(qa) % 2:
            found.append(f"logic: not what the grammar says: «{text}»")
            continue
        facts = [s for s in told if isinstance(s, logic.Fact)]
        people = tuple(dict.fromkeys(f.who for f in facts))
        read = logic.Record("", ruled, people, tuple(s for s in told if isinstance(s, logic.Says)),
                            tuple(replace(f, who=people.index(f.who)) for f in facts))
        if logic.opening(lang, read) != lines[:len(lines) - len(qa)]:
            found.append(f"logic: not what the grammar says: «{text}»")
            continue
        if not logic.consistent(read):
            found.append(f"logic: says what cannot be: «{head}»")
            continue
        named = logic.predicates(read)
        for asked, answer in zip(qa[::2], qa[1::2]):
            q = questions.get(asked.removeprefix("> "))
            if (not asked.startswith("> ") or q is None
                    or (q.who >= 0 and (q.who not in people or q.pred not in named))
                    or (q.who < 0 and not {q.says.p, q.says.q} <= set(named))):
                found.append(f"logic: «{asked}» asks of what was not said: «{head}»")
                continue
            if q.who >= 0:
                q = replace(q, who=people.index(q.who))
            expected = logic.said(lang, logic.answer(read, q))
            if answer != f"< {expected}":
                found.append(f"logic: «{asked}» answered «{answer}», what is said gives «{expected}»")
        if "{" in text:
            found.append(f"logic: «{text}»")
    return found


def kinned(lang: Language) -> list[str]:
    """Read each relation record back: each sentence of its facts among
    every fact the grammar can say of two people it names, each question
    among every one it can ask of them; check the text is what the
    grammar says of what was read, that it can be so, that no question
    asks what one fact says, and answer each question again."""
    rule = lang.fill(lang.relation["rule"])
    found = []
    for _, text in records_of(relation, lang):
        lines = text.split("\n")
        ruled = lines[0] == rule
        head, qa = lines[int(ruled)], lines[int(ruled) + 1:]
        named = [i for i in range(len(lang.names))
                 if any(re.search(rf"(?<!\w){re.escape(form)}(?!\w)", head)
                        for form in roster.person(lang, i).values())]
        pairs = list(itertools.permutations(range(len(named)), 2))
        sentences, everyone = {}, {}
        for kind, said in (("born", ("before", "after")), ("kin", relation.SAID)):
            everyone[kind] = relation.Record(kind, False, tuple(named), ())
            for (a, b), what in itertools.product(pairs, said):
                key = what if kind == "born" else "kin_is"
                for k in range(len(relation.forms(lang.relation[key]))):
                    f = relation.Fact(a, b, what, k)
                    sentences.setdefault(lang.fill(relation.fact(lang, everyone[kind], f)), (kind, f))

        def said_together(facts) -> str:
            kind = facts[0][0]
            return relation.said_together(lang, everyone[kind], [f for _, f in facts])

        told = []
        for sentence in re.split(r"(?<=\.) ", head):
            read = together.read(sentence, sentences, said_together, lambda t: (t[0], t[1].a))
            told += [None] if read is None else [(kind, named[f.a], named[f.b], f.what, f.form)
                                                 for kind, f in read]
        if None in told or not qa or len(qa) % 2 or len({t[0] for t in told}) != 1:
            found.append(f"relation: not what the grammar says: «{text}»")
            continue
        people = tuple(dict.fromkeys(x for t in told if t for x in t[1:3]))
        read = relation.Record(told[0][0], ruled, people,
                               tuple(relation.Fact(people.index(a), people.index(b), what, k)
                                     for _, a, b, what, k in told))
        if relation.opening(lang, read) != lines[:len(lines) - len(qa)]:
            found.append(f"relation: not what the grammar says: «{text}»")
            continue
        if not relation.consistent(read):
            found.append(f"relation: says what cannot be: «{head}»")
            continue
        questions = {}
        two = list(itertools.permutations(range(len(people)), 2))
        if read.kind == "born":
            asked = [relation.Question(k) for k in ("first", "last")]
            asked += [relation.Question(k, a, b) for k in ("earlier", "was_before") for a, b in two]
        else:
            asked = [relation.Question("kin_ask", a, b) for a, b in two]
            asked += [relation.Question("kin_yesno", a, b, what)
                      for (a, b), what in itertools.product(two, relation.RELATIONS)]
        for q in asked:
            for k in range(len(relation.forms(lang.relation[q.kind]))):
                questions.setdefault(relation.ask(lang, read, replace(q, form=k)), replace(q, form=k))
        direct = {frozenset((f.a, f.b)) for f in read.facts}
        for line, answer in zip(qa[::2], qa[1::2]):
            q = questions.get(line.removeprefix("> "))
            if not line.startswith("> ") or q is None:
                found.append(f"relation: «{line}» asks of someone not named: «{head}»")
                continue
            if frozenset((q.a, q.b)) in direct:
                found.append(f"relation: «{line}» asks what a fact says: «{head}»")
            expected = relation.said(lang, read, q, relation.answer(read, q))
            if answer != f"< {expected}":
                found.append(f"relation: «{line}» answered «{answer}», what is said gives «{expected}»")
        if "{" in text:
            found.append(f"relation: «{text}»")
    return found


def ruled(lang: Language) -> list[str]:
    """Read each sequence record back: its kind from the opening, its
    numbers, letters (by place in the alphabet) or symbols from the list;
    check one rule gives them (`sequence.found`), the text is what the
    grammar says of what was read, each question is one the grammar asks
    of that kind, and answer each again."""
    g = lang.sequence
    alphabet = lang.words["alphabet"]
    size = len(alphabet)
    openings = {kind: re.compile(re.escape(lang.fill(g[key].format(list="\x00")))
                                 .replace("\x00", "(.+)") + "$")
                for kind, key in (("numbers", "numbers"), ("breaks", "breaks"),
                                  ("letters", "letters"), ("pattern", "signs"))}
    asks = {"numbers": ["next", "before", "rule"], "breaks": ["odd", "fixed", "rule"],
            "letters": ["next", "before", "rule"], "pattern": ["next", "rule"]}
    found = []
    for _, text in records_of(sequence, lang):
        lines = text.split("\n")
        head, qa = lines[0], lines[1:]
        kinds = [(kind, m.group(1)) for kind, o in openings.items() if (m := o.match(head))]
        if len(kinds) != 1 or not qa or len(qa) % 2:
            found.append(f"sequence: not what the grammar says: «{text}»")
            continue
        kind, listed = kinds[0]
        try:
            if kind == "pattern":
                shown = tuple(sequence.SIGNS.index(s) for s in listed.split(" "))
            elif kind == "letters":
                shown = tuple(alphabet.index(s.lower()) for s in listed.split(", "))
            else:
                shown = tuple(int(s) for s in listed.split(", "))
        except ValueError:
            found.append(f"sequence: not what the grammar says: «{head}»")
            continue
        read = sequence.Record(kind, shown)
        if sequence.opening(lang, read) != head:
            found.append(f"sequence: not what the grammar says: «{head}»")
            continue
        if sequence.found(read) is None:
            found.append(f"sequence: no one rule gives «{head}»")
            continue
        questions = {sequence.ask(lang, read, sequence.Question(k)): sequence.Question(k)
                     for k in asks[kind]}
        if kind in ("numbers", "pattern"):
            questions |= {sequence.ask(lang, read, sequence.Question("at", n)):
                          sequence.Question("at", n) for n in range(len(shown) + 2, 100)}
        for line, answer in zip(qa[::2], qa[1::2]):
            q = questions.get(line.removeprefix("> "))
            if not line.startswith("> ") or q is None:
                found.append(f"sequence: «{line}» is no question of «{head}»")
                continue
            value = sequence.answer(read, q, size)
            if value is None:
                found.append(f"sequence: «{line}»: the rule gives nothing there: «{head}»")
                continue
            expected = sequence.said(lang, read, q, value)
            if answer != f"< {expected}":
                found.append(f"sequence: «{line}» answered «{answer}», the rule gives «{expected}»")
        if "{" in text:
            found.append(f"sequence: «{text}»")
    return found


def _mind_events(lang: Language, kind: str, people: tuple[int, ...], thing: str) -> dict:
    """Every event the grammar can say of these people and this thing
    or box: its sentence, to what it says (the box's contents an opening
    shows, the events: two where one comes back and searches)."""
    n, said = len(people), {}
    two = list(itertools.permutations(range(n), 2))
    told = mind.PLACES if kind == "moved" else (*mind.LABELS, *mind.INSIDE)
    events = [mind.Event(k, p) for k in ("leave", "back") for p in range(n)]
    events += [mind.Event("tell", p, q, w) for (p, q), w in itertools.product(two, told)]
    if kind == "moved":
        events += [mind.Event(k, p, what=w) for k in ("put", "move") for p in range(n)
                   for w in mind.PLACES]
        events += [mind.Event("search", p) for p in range(n)]
    r = mind.Record(kind, people, thing, (), mind.INSIDE[0] if kind == "contents" else "")
    for e in events:
        said.setdefault(lang.fill(mind.event(lang, r, e)), []).append(("", (e,)))
    for p in range(n if kind == "moved" else 0):
        e = mind.Event("search", p)
        said.setdefault(lang.fill(mind.event(lang, r, e, back=True)), []).append(
            ("", (mind.Event("back", p), e)))
    for inside in (mind.INSIDE if kind == "contents" else ()):
        r = replace(r, inside=inside)
        for p, alone in itertools.product(range(n), (True, False)):
            e = mind.Event("open", p)
            said.setdefault(lang.fill(mind.event(lang, r, e, alone)), []).append((inside, (e,)))
    return said


def minded(lang: Language) -> list[str]:
    """Read each mind record back: who is in the room and the box from
    its first sentences, each event among every one the grammar can say
    of those people and that thing or box, each question among every one
    it can ask of them; check the text is what the grammar says of what
    was read, that the events keep the rule, and answer each again."""
    rule = lang.fill(lang.mind["rule"])
    found = []
    for _, text in records_of(mind, lang):
        lines = text.split("\n")
        if len(lines) < 4 or len(lines) % 2 or lines[0] != rule:
            found.append(f"mind: not what the grammar says: «{text}»")
            continue
        head, qa = lines[1], lines[2:]
        named = [i for i in range(len(lang.names))
                 if any(re.search(rf"(?<!\w){re.escape(form)}(?!\w)", head)
                        for form in roster.person(lang, i).values())]
        reads = []
        for kind, n in itertools.product(mind.KINDS, (2, 3)):
            for people, thing in itertools.product(itertools.permutations(named, n),
                                                   mind.THINGS if kind == "moved" else mind.LABELS):
                word = lang.mind["things"].get(thing, {})
                if kind == "moved" and not any(word.get(k) and word[k] in head
                                               for k in ("nom", "acc", "gen")):
                    continue                     # the thing is named in every putting away
                bare = mind.Record(kind, people, thing, (), "buttons" if kind == "contents" else "")
                start = mind.opening(lang, bare)[1] + " "
                if not head.startswith(start):
                    continue
                said = _mind_events(lang, kind, people, thing)
                told = [said.get(s, []) for s in re.split(r"(?<=\.) ", head[len(start):])]
                if all(len(t) == 1 for t in told):
                    inside = {i for t in told for i, _ in t if i}
                    if len(inside) <= 1:
                        reads.append(mind.Record(kind, people, thing,
                                                 tuple(e for t in told for e in t[0][1]),
                                                 min(inside, default="")))
        if len(reads) != 1:
            found.append(f"mind: not what the grammar says: «{head}»")
            continue
        read = reads[0]
        if read.kind == "contents" and not read.inside:
            found.append(f"mind: no one sees what the box holds: «{head}»")
            continue
        if not mind.consistent(read):
            found.append(f"mind: the events break the rule: «{head}»")
            continue
        if mind.opening(lang, read) != lines[:2]:
            found.append(f"mind: not what the grammar says: «{head}»")
            continue
        n = len(read.people)
        asked = [mind.Question("where" if read.kind == "moved" else "real")]
        asked += [mind.Question(k, a) for k in ("look", "knows") for a in range(n)]
        asked += [mind.Question("thinks", a, b) for a, b in itertools.permutations(range(n), 2)]
        asked += [mind.Question(k, a) for k in mind.SURPRISE for a in range(n)]
        questions = {mind.ask(lang, read, q): q for q in asked}
        for line, answer in zip(qa[::2], qa[1::2]):
            q = questions.get(line.removeprefix("> "))
            if not line.startswith("> ") or q is None:
                found.append(f"mind: «{line}» asks of someone not named: «{head}»")
                continue
            if q.kind in mind.SURPRISE and mind.expected(read, q.a) is None:
                found.append(f"mind: «{line}» asks of a look the text does not tell: «{head}»")
                continue
            if q.kind == "surprised" and not mind.expected(read, q.a)[0]:
                found.append(f"mind: «{line}» asks why of one not surprised: «{head}»")
                continue
            expected = mind.said(lang, read, mind.answer(read, q))
            if answer != f"< {expected}":
                found.append(f"mind: «{line}» answered «{answer}», what happened gives «{expected}»")
        if "{" in text:
            found.append(f"mind: «{text}»")
    return found


def _named_slots(lang: Language, text: str) -> list[int]:
    """The slots of names.yaml whose names the text says."""
    patterns = lang._memo.get("named")
    if patterns is None:
        patterns = lang._memo["named"] = tuple(
            (i, re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, sorted(set(
                roster.person(lang, i).values()), key=len, reverse=True)))})(?!\w)"))
            for i in range(len(lang.names)))
    return [i for i, pattern in patterns if pattern.search(text)]


def _episode_shapes(n: int) -> list[tuple[int, int, bool, bool, bool, str]]:
    """The consistent episode shapes for n people, in the order the
    validator tries them."""
    E = episode
    return [(length, fails, first, said, late, kind)
            for length, fails, first, said, late in itertools.product(
                (E.SHORT, E.WAYS), range(E.WAYS + 1), (False, True), (False, True),
                (False, True))
            for kind in E.KINDS
            if E.consistent(E.Record(kind, "pie", (0,) * n, fails, first, said, late, length))]


_SHAPES: dict[int, list[tuple[int, int, bool, bool, bool, str]]] = {}
_READS: dict[tuple[int, str], tuple[Language, tuple]] = {}


def _episode_reads(lang: Language, story: str) -> list:
    """Every record the grammar can tell as this story: each errand, kind,
    plan length and way of telling, any number of failures, of the people
    the story names."""
    key = (id(lang), story)
    if key in _READS:
        return list(_READS[key][1])
    named = _named_slots(lang, story)
    E = episode
    out = []
    for errand, n in itertools.product(E.ERRANDS, (1, 2)):
        shapes = _SHAPES.get(n)
        if shapes is None:
            shapes = _SHAPES[n] = _episode_shapes(n)
        for people in itertools.permutations(named, n):
            for length, fails, first, said, late, kind in shapes:
                r = E.Record(kind, errand, people, fails, first, said, late, length)
                if E.story(lang, r) == story:
                    out.append(r)
    _READS[key] = (lang, tuple(out))
    return out


def episodes(lang: Language) -> list[str]:
    """Read each episode back: the one errand, plan and tries the grammar
    tells as its story; then answer each question from what was read —
    the plan's order of ways and which of them failed — without the
    record's own answers: a later way was taken because the one before
    failed; had a failed way worked, the person would have stopped there
    and reached the goal that way; had the way that worked failed, they
    would have gone on to the next, or, where it was the last of a
    detour's plan, not reached the goal at all (in an irony the other
    one had solved it anyway). A plan of two ways has no third to ask of.
    Two questions apply a concept card's definition: a person gave up
    when a way failed only if it was the plan's last (else they went on
    to the next), and in an irony the other one's words surprised the one
    with the plan, who had been sure of the opposite."""
    E = episode
    found = []
    for _, text in records_of(E, lang):
        lines = text.split("\n")
        story, qa = lines[0], lines[1:]
        reads = _episode_reads(lang, story)
        if len(reads) != 1:
            found.append(f"episode: {len(reads)} stories the grammar tells read so: «{story}»")
            continue
        r = reads[0]
        taken = min(r.fails, r.length)        # the way that worked, length for none
        two = len(r.people) > 1
        asked = [E.Question(k) for k in ("how", "done", "easier", "knew", "surprised")
                 if k in ("how", "done") or two]
        asked += [E.Question(k, w) for k in ("why", "gave_up") for w in range(r.length)]
        asked += [E.Question("plan_if", w) for w in range(r.length - 1)]
        asked += [E.Question("first")] + [E.Question("purpose", w) for w in range(r.length)]
        asked += [E.Question("would", cf=c, ok=ok) for c in range(1, r.length) for ok in (True, False)]
        asked += [E.Question("would_done", cf=w, ok=ok)
                  for w in range(min(r.length, E.IMAGINED)) for ok in (True, False)]
        questions = {E.ask(lang, r, q): q for q in asked}
        # a bare follow-up asks of the question before it: «Чому?» why the
        # way that worked, after how it ended; «Навіщо?» what the first
        # way was for, after what the person did first
        bare = {v: kind for kind in ("why", "purpose")
                for v in ([lang.questions[f"{kind}_bare"]] if isinstance(lang.questions[f"{kind}_bare"], str)
                          else lang.questions[f"{kind}_bare"])}
        before = None
        for line, reply in zip(qa[::2], qa[1::2]):
            q = questions.get(line.removeprefix("> "))
            kind = bare.get(line.removeprefix("> "))
            if kind == "why" and before is not None and before.kind == "how":
                q = E.Question("why", taken, bare=True)
            elif kind == "purpose" and before is not None and before.kind == "first":
                q = E.Question("purpose", 0, bare=True)
            elif kind:
                q = None
            before = q
            if not line.startswith("> ") or q is None:
                found.append(f"episode: «{line}» is no question the grammar asks of «{story}»")
                continue
            if q.kind == "first":
                expected = E.said(lang, r, q, 0)
            elif q.kind == "purpose":
                expected = E.said(lang, r, q, q.way) if q.way in E.tried(r) else None
            elif q.kind == "why" and not 1 <= q.way <= taken:
                expected = None                   # the first way needs no reason; one not tried, none
            elif q.kind == "why":
                expected = E.said(lang, r, q, q.way - 1)
            elif q.kind == "would" and q.ok and q.cf - 1 < r.fails:
                expected = E.said(lang, r, q, (False, q.cf - 1))
            elif q.kind == "would" and not q.ok and q.cf - 1 == taken:
                expected = E.said(lang, r, q, (True, q.cf))
            elif q.kind == "would_done" and q.ok and q.cf < taken:
                expected = E.said(lang, r, q, (True, q.cf))
            elif (q.kind == "would_done" and not q.ok and q.cf == taken == r.length - 1
                  and r.kind == "detour"):
                expected = E.said(lang, r, q, (False, r.length))
            elif q.kind in ("would", "would_done"):
                expected = None                   # what was so, asked as if it were not; or an end not told
            elif q.kind == "plan_if":
                expected = E.said(lang, r, q, q.way + 1)
            elif q.kind == "how":
                expected = E.said(lang, r, q, taken) if taken < r.length else None
            elif q.kind == "done":
                expected = E.said(lang, r, q, taken < r.length)
            elif q.kind == "gave_up":             # a way that failed: the last, or one before the next
                expected = (E.said(lang, r, q, (q.way == r.length - 1, q.way + 1))
                            if q.way < taken else None)
            elif r.kind != "irony":
                expected = None                   # no one else had solved it
            elif q.kind == "surprised":
                expected = E.said(lang, r, q, True)
            else:
                expected = E.said(lang, r, q, q.kind == "easier")
            if expected is None:
                found.append(f"episode: «{line}» asks what the story does not settle: «{story}»")
            elif reply != f"< {expected}":
                found.append(f"episode: «{line}» answered «{reply}», the plan and the tries give «{expected}»")
        if "{" in text:
            found.append(f"episode: «{text}»")
    return found


def _scenes(lang: Language) -> dict:
    """Every sentence a prediction record can say of its scene, to what
    it says: a push or a turn by anyone of any letter either way, a mesh
    of any two letters, any wall within ten, any lamp's phase."""
    P = predict
    letters = range(len(P.LETTERS))
    said: dict = {"push": {}, "turn": {}, "mesh": {}, "wall": {}, "first": {}, "then": {}, "lit": {}}
    for who, x, forward in itertools.product(range(roster.PEOPLE), letters, (True, False)):
        r = P.Record("dominoes", who, pushed=x, forward=forward)
        said["push"][P.push(lang, r)] = (who, x, forward)
        said["turn"][P.turn(lang, r)] = (who, x, forward)
    for a, b in itertools.permutations(letters, 2):
        said["mesh"][P.mesh(lang, a, b)] = (a, b)
    for up in range(2, P.MOST + 1):
        for down, height in itertools.product(range(1, up), range(up + 1, P.MOST + 1)):
            said["wall"][P.wall(lang, P.Record("climb", height=height, up=up, down=down))] = (
                height, up, down)
    for color, minutes in itertools.product(range(len(P.COLORS)), range(1, P.MOST + 1)):
        for first in (True, False):
            said["first" if first else "then"][P.phase(lang, first, color, minutes)] = (color, minutes)
    said["lit"] = {P.lit(lang, color): color for color in range(len(P.COLORS))}
    return said


def _scene(lang: Language, said: dict, lines: list[str]):
    """The record a prediction text tells, without its questions, and the
    lines of its opening; None where no scene reads so."""
    P, g = predict, lang.predict
    if lines[0] == lang.fill(g["dominoes"]["rule"]) and len(lines) > 2:
        row = lines[1].split(" ")
        letters = [c for c in row if c != "."]
        if letters != list(P.LETTERS[:len(letters)]) or lines[2] not in said["push"]:
            return None
        who, x, forward = said["push"][lines[2]]
        if x >= len(letters):
            return None
        return P.Record("dominoes", who, tuple(c != "." for c in row), x, forward), 3
    if lines[0] == lang.fill(g["gears"]["rule"]) and len(lines) > 1:
        sentences = re.split(r"(?<=\.) ", lines[1])
        meshes = [said["mesh"].get(s) for s in sentences[:-1]]
        if None in meshes or not meshes or sentences[-1] not in said["turn"]:
            return None
        who, x, forward = said["turn"][sentences[-1]]
        return P.Record("gears", who, pushed=x, forward=forward, meshes=tuple(meshes)), 2
    if lines[0] in said["wall"]:
        height, up, down = said["wall"][lines[0]]
        return P.Record("climb", height=height, up=up, down=down), 1
    start = next((c for s, c in said["lit"].items() if lines[0].endswith(" " + s)), None)
    again = ", " + lang.fill(g["cycle"]["again"]) + " "
    if start is None or again not in lines[0]:
        return None
    parts = lines[0][:lines[0].index(again)].split(", ")
    phases = [said["first"].get(parts[0])] + [said["then"].get(p) for p in parts[1:]]
    colors = [p[0] for p in phases if p]
    if None in phases or len(set(colors)) != len(colors) or start not in colors:
        return None
    return P.Record("cycle", phases=tuple(phases), start=colors.index(start)), 1


def _predict_asks(r) -> list:
    """Every question the grammar can ask of a prediction record's scene."""
    P = predict
    if r.kind == "dominoes":
        return ([P.Question(k) for k in ("fallen", "standing", "last")]
                + [P.Question("falls", x) for x in range(sum(r.cells))])
    if r.kind == "gears":
        pairs = itertools.combinations(range(r.gears), 2) if P.turning(r) is not None else ()
        return ([P.Question("way", x) for x in range(r.gears)] + [P.Question("turns")]
                + [P.Question("same", a, b) for a, b in pairs])
    if r.kind == "climb":
        return [P.Question("days")] + [P.Question(k, n) for k in ("height", "within")
                                       for n in range(1, P.MOST + 1)]
    return ([P.Question("color", t) for t in range(1, P.MOST + 1)]
            + [P.Question("shines", t, c) for t in range(1, P.MOST + 1) for c in range(len(P.COLORS))]
            + [P.Question("until", b=c) for c, _ in r.phases])


def predicted(lang: Language) -> list[str]:
    """Read each prediction record back: the row and the push, the meshes
    and the turn, the wall, the lamp's colors and minutes, each among
    every one the grammar can say, and each question among every one it
    can ask of that scene; check the text is what the grammar says of
    what was read, that the gears are one machine, that no question asks
    of the moment a lamp changes, and answer each again by running the
    scene."""
    P = predict
    said = _scenes(lang)
    found = []
    for _, text in records_of(P, lang):
        lines = text.split("\n")
        read = _scene(lang, said, lines)
        if read is None:
            found.append(f"predict: not what the grammar says: «{text}»")
            continue
        r, told = read
        head, qa = lines[:told], lines[told:]
        if not qa or len(qa) % 2 or P.opening(lang, r) != head:
            found.append(f"predict: not what the grammar says: «{text}»")
            continue
        if r.kind == "gears":
            gears = range(r.gears)
            linked = {r.pushed}
            for _ in gears:
                linked |= {g for a, b in r.meshes if {a, b} & linked for g in (a, b)}
            if linked != set(gears):
                found.append(f"predict: gears that are not one machine: «{head[-1]}»")
                continue
        questions = {P.ask(lang, r, q): q for q in _predict_asks(r)}
        for line, answer in zip(qa[::2], qa[1::2]):
            q = questions.get(line.removeprefix("> "))
            if not line.startswith("> ") or q is None:
                found.append(f"predict: «{line}» is no question of «{head[-1]}»")
                continue
            if r.kind == "cycle" and q.a > 0 and P.shining(r, q.a) is None:
                found.append(f"predict: «{line}» asks of the moment the lamp changes: «{head[-1]}»")
                continue
            if r.kind == "cycle" and q.kind == "until" and q.b == r.phases[r.start][0]:
                found.append(f"predict: «{line}» asks of the color that is on: «{head[-1]}»")
                continue
            expected = P.said(lang, r, q, P.answer(r, q))
            if answer != f"< {expected}":
                found.append(f"predict: «{line}» answered «{answer}», running it gives «{expected}»")
        if "{" in text:
            found.append(f"predict: «{text}»")
    return found


def _steps_said(lang: Language) -> dict:
    """Every opening line a steps record can say, to what it says: a job
    with its steps in any order, anyone wanting a job; each tool as a
    list of what someone has names it; whoever asks what they can do
    now."""
    S = steps
    said: dict = {"goal": {}, "wants": {}}
    for task, job in S.TASKS.items():
        ids = [s.id for s in job]
        for order in itertools.permutations(ids):
            said["goal"][S.goal(lang, S.Record("plan", task, order))] = (task, order)
        for who in range(roster.PEOPLE):
            said["wants"][S.wants(lang, S.Record("tools", task, tuple(ids), who))] = (task, who)
    said["tool"] = {S.tool(lang, t, "has"): t for t in S.TOOLS}
    said["now"] = {lang.fill(lang.steps["now"].format(a=roster.person(lang, who))): who
                   for who in range(roster.PEOPLE)}
    return said


def _has(lang: Language, said: dict, line: str, r) -> tuple[str, ...] | None:
    """The tools a line of what someone has names, in its order; None
    where it names anything else."""
    frame = lang.fill(lang.steps["has"].format(a=roster.person(lang, r.person), list="\0"))
    head, _, tail = frame.partition("\0")
    if not (line.startswith(head) and line.endswith(tail)):
        return None
    items = line[len(head):len(line) - len(tail)].split(", ")
    last = items.pop()
    for a in said["tool"]:
        _, _, b = (last[len(a) + 1:] if last.startswith(a + " ") else "").partition(" ")
        if b in said["tool"]:
            items += [a, b]
            break
    else:
        items.append(last)
    if any(i not in said["tool"] for i in items):
        return None
    return tuple(said["tool"][i] for i in items)


def _named_in(lang: Language, line: str) -> list[int]:
    """The people a line names, in the order it first names them."""
    at = {}
    for i in range(roster.PEOPLE):
        m = re.search(rf"(?<!\w){re.escape(roster.person(lang, i)['nom'])}(?!\w)", line)
        if m:
            at[i] = m.start()
    return sorted(at, key=at.get)


def _steps_shared(lang: Language, lines: list[str]):
    """A team or check record read back from its opening: the job, the
    two who share it (and who checks it), who does which step, how long
    each takes or which are done. None where the opening is neither."""
    S, g = steps, lang.steps
    team = lines[0] == lang.fill(g["rule"])
    if len(lines) < (4 if team else 2):
        return None
    opening = lines[1] if team else lines[0]
    tasks = sorted((t for t in S.TASKS if g["tasks"][t]["goal"] in opening),
                   key=lambda t: -len(g["tasks"][t]["goal"]))
    people = tuple(_named_in(lang, opening)[:2])
    if not tasks or len(people) < 2:
        return None
    task, job = tasks[0], S.TASKS[tasks[0]]
    if not team:
        checker = [p for p in _named_in(lang, lines[1]) if p not in people]
        if not checker:
            return None
        people += (checker[0],)
    said = lines[2] if team else lines[0]
    heads = [lang.fill(S.framed(lang, "part" if team else "was_to", roster.gender(p)).format(
        a=roster.person(lang, p), list="\0")).partition("\0")[0] for p in people[:2]]
    start, split = said.find(heads[0]), said.rfind(heads[1])
    if start < 0 or split <= start:
        return None
    named = {f"s{k}": s.id for k, s in enumerate(job)}
    pattern = "|".join(f"(?P<{k}>{re.escape(S.do(lang, task, s))})"
                       for k, s in sorted(named.items(), key=lambda e: -len(S.do(lang, task, e[1]))))
    owner, took = {}, {}
    for m in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)(?: \((?P<n>\d+) )?", said[start:]):
        step = next(named[k] for k in named if m.group(k) is not None)
        if step in owner:
            return None
        owner[step] = 0 if start + m.start() < split else 1
        if m.group("n"):
            took[step] = int(m.group("n"))
    if set(owner) != set(S.steps(task)) or team and set(took) != set(owner):
        return None
    ids = tuple(s.id for s in job)
    r = S.Record("team" if team else "check", task, ids, people=people,
                 part=tuple(owner[s] for s in ids))
    if team:
        return replace(r, minutes=tuple(took[s] for s in ids))
    done = tuple(s for s in ids if re.search(
        rf"(?<!\w){re.escape(S.done(lang, task, s, roster.gender(people[owner[s]])))}(?!\w)", lines[1]))
    return replace(r, done=done)


def _steps_asks(lang: Language, said: dict, r, line: str):
    """The record as a question reads it (who asks what they can do now)
    and every question the grammar can ask of it, said, to the question;
    what someone has done, any set of the steps."""
    S = steps
    ids = [s.id for s in S.TASKS[r.task]]
    if r.kind == "team":
        asks = [S.Question("end"), S.Question("first")]
        asks += [S.Question(kind, who=who) for kind in ("wait", "alone") for who in (0, 1)]
        return r, {S.ask(lang, r, q): q for q in asks}
    if r.kind == "check":
        asks = [S.Question("left")] + [S.Question("did", who=who) for who in (0, 1)]
        asks += [S.Question("whose", s) for s in ids]
        return r, {S.ask(lang, r, q): q for q in asks}
    if r.kind == "tools":
        asks = [S.Question("which", s.id) for s in S.TASKS[r.task] if s.tool]
        asks += [S.Question(kind, t) for kind in ("purpose", "need") for t in r.tools]
        return r, {S.ask(lang, r, q): q for q in asks}
    asks = [S.Question("start")] + [S.Question("before", s) for s in ids]
    asks += [S.Question("either", a, b) for a, b in itertools.permutations(ids, 2)]
    who = next((w for s, w in said["now"].items() if line.endswith(" " + s)), None)
    if who is not None:
        r = replace(r, person=who)
        asks += [S.Question("now", done=part) for k in range(1, len(ids))
                 for part in itertools.combinations(ids, k)]
    return r, {S.ask(lang, r, q): q for q in asks}


def stepped(lang: Language) -> list[str]:
    """Read each steps record back: the job and the order its steps are
    said in, among every order the grammar can say; who wants a job and
    the tools they have. Check the text is what the grammar says of
    them, that what someone has done keeps the rule, that they have
    every tool the job takes and none that could do a step too, and
    answer each question again."""
    S = steps
    said = _steps_said(lang)
    found = []
    for _, text in records_of(S, lang):
        lines = text.split("\n")
        if lines[0] == lang.fill(lang.steps["rule"]) and len(lines) > 2 and lines[1] in said["goal"]:
            r, told = S.Record("plan", *said["goal"][lines[1]]), 3
        elif lines[0] in said["wants"] and len(lines) > 1:
            task, who = said["wants"][lines[0]]
            r = S.Record("tools", task, tuple(s.id for s in S.TASKS[task]), who)
            tools = _has(lang, said, lines[1], r)
            if tools is None:
                found.append(f"steps: not what the grammar says: «{lines[1]}»")
                continue
            r, told = replace(r, tools=tools), 2
        elif (r := _steps_shared(lang, lines)) is not None:
            told = 4 if r.kind == "team" else 2
        else:
            found.append(f"steps: not what the grammar says: «{text}»")
            continue
        head, qa = lines[:told], lines[told:]
        if not qa or len(qa) % 2 or S.opening(lang, r) != head:
            found.append(f"steps: not what the grammar says: «{text}»")
            continue
        if r.kind == "tools":
            used = S.tools_of(r.task)
            kinds = {S.TOOLS[t] for t in used}
            if [t for t in used if t not in r.tools]:
                found.append(f"steps: «{head[1]}» lacks a tool the job takes")
            if [t for t in r.tools if t not in used and (S.TOOLS[t] in kinds or S.LIKE.get(t) in used)]:
                found.append(f"steps: «{head[1]}» has a tool that could do a step too")
        if r.kind == "team":
            found += [f"steps: «{head[2]}» gives {s.id} {t} minutes, not {s.minutes[0]} to {s.minutes[1]}"
                      for s, t in zip(S.TASKS[r.task], r.minutes)
                      if not s.minutes[0] <= t <= s.minutes[1]]
        if r.kind == "check":
            job = S.steps(r.task)
            if any(not set(job[s].needs) <= set(r.done) for s in r.done):
                found.append(f"steps: «{head[1]}» has a step done before what it needs")
            if len(r.done) == len(job):
                found.append(f"steps: «{head[1]}» leaves nothing to do")
        for line, answer in zip(qa[::2], qa[1::2]):
            read, questions = _steps_asks(lang, said, r, line.removeprefix("> "))
            q = questions.get(line.removeprefix("> "))
            if not line.startswith("> ") or q is None:
                found.append(f"steps: «{line}» is no question of «{head[-1]}»")
                continue
            job = S.steps(r.task)
            if q.kind == "now" and any(not set(job[s].needs) <= set(q.done) for s in q.done):
                found.append(f"steps: «{line}» has a step done before what it needs")
                continue
            if q.kind == "purpose" and q.a not in S.tools_of(r.task):
                found.append(f"steps: «{line}» asks what a tool is for that the job does not take")
                continue
            expected = S.said(lang, read, q, S.answer(read, q))
            if answer != f"< {expected}":
                found.append(f"steps: «{line}» answered «{answer}», the job gives «{expected}»")
        if "{" in text:
            found.append(f"steps: «{text}»")
    return found


ESTIMATE_FACTS = {"seconds_hour": 3600, "minutes_day": 1440, "seconds_day": 86400,
                  "hours_week": 168, "minutes_week": 10080, "seconds_week": 604800,
                  "hours_year": 8760, "minutes_year": 525600}   # a year of 365 days


def _half_up(n: int, unit: int) -> int:
    """To the nearest multiple of the unit, halfway up: found apart from
    core/estimate.py, by the remainder."""
    whole, rest = divmod(n, unit)
    return (whole + (2 * rest >= unit)) * unit


def _figures(lang: Language, line: str) -> list[int]:
    """The numbers a line says in digits, grouped as the language groups
    them; a time of day «9:20» as its minute of the day."""
    mark = re.escape(lang.numbers["group"]["mark"])
    time = re.escape(lang.estimate.get("clock", estimate.CLOCK)).replace(
        re.escape("{h}"), r"(?P<h>\d{1,2})").replace(re.escape("{m}"), r"(?P<m>\d\d)")
    hour = re.escape(lang.estimate.get("clock_hour", "")).replace(
        re.escape("{h}"), r"(?P<whole>\d{1,2})")
    hour = rf"{hour}(?!\w)|" if hour else ""
    out = []
    for m in re.finditer(rf"{time}(?!\d)|{hour}\d{{1,3}}(?:{mark}\d{{3}})+(?!\d)|\d+", line):
        out.append(int(m.group("h")) * 60 + int(m.group("m")) if m.group("h")
                   else int(m.group("whole")) * 60 if hour and m.group("whole")
                   else int(re.sub(r"\D", "", m.group())))
    return out


def _equations(lang: Language, line: str) -> list[tuple[list[int], str, int]]:
    """Every «40 + 10 + 150 = 200» a line says: the numbers on the left,
    the sign between them, the number on the right."""
    mark = re.escape(lang.numbers["group"]["mark"])
    num = rf"(?:\d{{1,3}}(?:{mark}\d{{3}})+|\d+)(?!\d)"
    out = []
    for m in re.finditer(rf"({num}(?: [+−×·] {num})+) = ({num})", line):
        left = m.group(1)
        sign = re.search(r" ([+−×·]) ", left).group(1)
        out.append(([int(re.sub(r"\D", "", t)) for t in left.split(f" {sign} ")], sign,
                     int(re.sub(r"\D", "", m.group(2)))))
    return out


def _estimate_record(lang: Language, head: list[str], asked: list[str]):
    """The record a text tells, read back from its opening and the
    numbers of its questions; None where no record of the grammar's
    says it."""
    E = estimate
    if head == [lang.fill(lang.estimate["rule"])]:
        return E.Record("round", True)
    if len(head) == 1:
        terms = tuple(_figures(lang, head[0]))
        for p in range(E.PEOPLE):
            r = E.Record("shop", terms=terms, person=p)
            if E.opening(lang, r) == head:
                for unit in E.UNITS:
                    if asked and E.ask(lang, replace(r, unit=unit), E.Question("about")) == asked[0]:
                        return replace(r, unit=unit)
                return None
            for ride in E.RIDES:
                r = E.Record("time", terms=terms, person=p, ride=ride)
                if E.opening(lang, r) == head:
                    return r
        return None
    if head or not asked:
        return None
    sign = re.search(r" ([+−×·]) ", asked[0])
    if sign:                    # a calculation: magnitude asks a product after its choices
        op = {"+": "add", "−": "sub"}.get(sign.group(1), "mul")
        terms = tuple(_figures(lang, asked[0]))
        for unit in (10, 100):
            r = E.Record("calc", op=op, terms=terms, unit=unit)
            if E.ask(lang, r, E.Question("estimate")) == asked[0]:
                return r
        return None
    return E.Record("magnitude") if ":" in asked[0] else E.Record("round")


def _estimate_asks(lang: Language, r, line: str):
    """The record as a question reads it (who has a result, picks or
    sets out) and every question of its kind the numbers of the line can
    be, said, to the question."""
    E = estimate
    n = _figures(lang, line)
    asks = []
    if r.kind == "round":
        asks += [E.Question(kind, n[0], u) for kind in ("to", "least", "most") for u in E.UNITS if n]
        if len(n) == 3 and n[2] > n[1]:
            asks.append(E.Question("nearer", n[0], n[2] - n[1]))
    elif r.kind == "calc":
        asks += [E.Question("estimate"), E.Question("exact")]
        if n:
            for p in range(E.PEOPLE):
                if E.ask(lang, replace(r, person=p), E.Question("check", n[-1])) == line:
                    r = replace(r, person=p)
                    break
            asks.append(E.Question("check", n[-1]))
    elif r.kind in ("shop", "time"):
        asks += [E.Question("about"), E.Question("exact")]
        if n:
            asks += [E.Question(kind, n[0]) for kind in ("enough", "change", "arrive")]
    elif len(n) >= E.CHOICES:
        options = tuple(n[-E.CHOICES:])
        asks += [E.Question("nearest", n[0], options=options)]
        asks += [E.Question("product", terms=tuple(n[:2]), options=options)]
        asks += [E.Question("units", fact=f, options=options) for f in E.FACTS]
    return r, {E.ask(lang, r, q): q for q in asks}


def _estimate_sums(lang: Language, r, q, answer: str) -> list[str]:
    """The arithmetic an answer says, checked apart from core/estimate.py:
    each equation holds, and its numbers are the record's, rounded."""
    found = []
    sums = _equations(lang, answer)
    for left, sign, right in sums:
        worked = (sum(left) if sign == "+" else left[0] - sum(left[1:]) if sign == "−"
                  else math.prod(left))
        if worked != right:
            found.append(f"estimate: «{answer}» does not hold")
    rounded = [_half_up(t, r.unit) for t in r.terms]
    expected = {"estimate": rounded, "check": rounded, "about": rounded,
                "change": [q.n, sum(rounded)],
                "product": [_half_up(t, 10 ** (len(str(t)) - 1)) for t in q.terms]}.get(q.kind)
    if expected is not None and (not sums or sums[0][0] != expected):
        found.append(f"estimate: «{answer}» does not round «{r.terms or q.terms}»")
    if q.kind == "units" and (not sums or sums[0][2] != ESTIMATE_FACTS[q.fact]):
        found.append(f"estimate: «{answer}» is not how many the span has")
    return found


def _estimate_fair(lang: Language, r, q, line: str) -> list[str]:
    """What the record must keep apart from what it answers: an exact
    value that is not the estimate, no number halfway but where the rule
    is said, money that is enough or not by the estimate and the exact
    cost alike, with room between; choices each ten times the one before,
    the nearest one far from the rest."""
    found = []
    halfway = q.kind in ("to", "nearer") and q.n % q.unit == q.unit // 2
    if halfway and (q.kind == "nearer" or not r.rule):
        found.append(f"estimate: «{line}» rounds a number halfway without the rule")
    if q.kind == "enough":
        est, exact = sum(_half_up(t, r.unit) for t in r.terms), sum(r.terms)
        if min(abs(q.n - est), abs(q.n - exact)) < r.unit or (est <= q.n) != (exact <= q.n):
            found.append(f"estimate: «{line}» is too close to tell by an estimate")
    if q.options:
        if any(b != 10 * a for a, b in zip(q.options, q.options[1:])):
            found.append(f"estimate: «{line}» has choices not each ten times the one before")
        target = {"nearest": q.n, "product": math.prod(q.terms)}.get(q.kind) or ESTIMATE_FACTS[q.fact]
        best = min(q.options, key=lambda o: abs(o - target))
        if not 0.7 * best <= target <= 1.5 * best:
            found.append(f"estimate: «{line}» has no choice near enough")
    return found


def estimates(lang: Language) -> list[str]:
    """Read each estimate record back: the numbers of its opening and its
    questions, who picks or sets out, what a number is rounded to. Check
    the text is what the grammar says of them, every equation an answer
    says holds and rounds the record's own numbers, the rounding by the
    remainder, and the record keeps an estimate apart from the exact
    value; answer each question again."""
    E = estimate
    found = []
    for _, text in records_of(E, lang):
        lines = text.split("\n")
        told = next((k for k, line in enumerate(lines) if line.startswith("> ")), len(lines))
        head, qa = lines[:told], lines[told:]
        r = _estimate_record(lang, head, [line.removeprefix("> ") for line in qa[::2]])
        if r is None or not qa or len(qa) % 2:
            found.append(f"estimate: not what the grammar says: «{text}»")
            continue
        if r.terms and any(t % r.unit == r.unit // 2 for t in r.terms):
            found.append(f"estimate: «{qa[0]}» rounds a number halfway without the rule")
        if r.terms and E.estimated(r) == E.exact(r):
            found.append(f"estimate: «{qa[0]}» has an estimate that is the exact value")
        for line, answer in zip(qa[::2], qa[1::2]):
            read, questions = _estimate_asks(lang, r, line.removeprefix("> "))
            q = questions.get(line.removeprefix("> "))
            if not line.startswith("> ") or q is None:
                found.append(f"estimate: «{line}» is no question of its record")
                continue
            found += _estimate_fair(lang, read, q, line)
            found += _estimate_sums(lang, read, q, answer.removeprefix("< "))
            if q.kind in ("to", "nearer") and E.answer(read, q) != _half_up(q.n, q.unit):
                found.append(f"estimate: «{line}» does not round by the remainder")
            if q.kind in ("least", "most"):
                edge = E.answer(read, q)
                past = edge - 1 if q.kind == "least" else edge + 1
                if _half_up(edge, q.unit) != q.n or _half_up(past, q.unit) == q.n:
                    found.append(f"estimate: «{line}» is not the edge of what rounds to {q.n}")
            expected = E.said(lang, read, q, E.answer(read, q))
            if answer != f"< {expected}":
                found.append(f"estimate: «{line}» answered «{answer}», the arithmetic gives «{expected}»")
        if "{" in text:
            found.append(f"estimate: «{text}»")
    return found


def _lives(r, x: int, y: int, level: int):
    """Whether two share a place of a level (by its place in PLACES):
    yes where facts that each share at least that place join them; no
    where one fact on the way parts them and the rest share more than it
    does; unknown (None) where the facts leave both open."""
    ties = [(t.a, t.b, persons.PLACES.index(t.shared) if t.shared in persons.PLACES else -1)
            for t in r.ties]

    def joined(u: int, v: int, at: int) -> bool:
        reach, todo = {u}, [u]
        while todo:
            w = todo.pop()
            for a, b, d in ties:
                for s, o in ((a, b), (b, a)):
                    if s == w and d >= at and o not in reach:
                        reach.add(o)
                        todo.append(o)
        return v in reach
    if joined(x, y, level):
        return True
    if any(d < level and joined(x, s, d + 1) and joined(y, o, d + 1)
           for a, b, d in ties for s, o in ((a, b), (b, a))):
        return False
    return None


def _people_answer(r, q):
    """What a question about people read back from a text gives, worked
    out here again: by ages, works and the languages each speaks; by
    where people live; by the groups one is in; by who manages whom; by
    the trait each one's habit tells."""
    p, g = r.people, r.groups
    up = [r.bosses[k] if k < len(r.bosses) else -1 for k in range(len(p))]
    if q.kind in ("trait", "act", "like", "is_trait"):
        # a trait is known on its own axis only: of a greedy one the text
        # does not tell whether they lie
        pair = next(pair for pair in persons.AXES.values() if q.what in pair)
        if q.kind in ("trait", "act"):
            return tuple(k for k, x in enumerate(p) if x.trait == q.what)
        if p[q.a].trait not in pair:
            return None
        return p[q.a].trait if q.kind == "like" else p[q.a].trait == q.what

    def chain(b: int) -> tuple[int, ...]:
        seen: list[int] = []
        while up[b] >= 0 and up[b] not in seen:
            b = up[b]
            seen.append(b)
        return tuple(seen)
    if q.kind == "boss":
        return up[q.a] if up[q.a] >= 0 else None
    if q.kind == "manages":
        return tuple(k for k in range(len(p)) if up[k] == q.a)
    if q.kind == "above":
        return chain(q.a)
    if q.kind == "head":
        top = [k for k in range(len(p)) if up[k] < 0]
        return top[0] if len(top) == 1 else None
    if q.kind == "is_above":
        return q.a in chain(q.b)
    if q.kind == "same_boss":
        return up[q.a] == up[q.b] if up[q.a] >= 0 else None
    if q.kind == "same":
        return _lives(r, q.a, q.b, persons.PLACES.index(q.what))
    if q.kind in ("bigger", "earlier"):
        by = (lambda x: x.size) if q.kind == "bigger" else (lambda x: x.stayed)
        more = [k for k in (q.a, q.b) if by(g[k]) == max(by(g[q.a]), by(g[q.b]))]
        return more[0] if len(more) == 1 else None
    if q.kind == "besides":
        return g[q.a].size - 1
    if q.kind == "existed":
        return g[q.a].age - g[q.a].stayed or None      # none: from the start, nothing to ask
    if q.kind == "start":
        return g[q.a].stayed == g[q.a].age
    c = r.couple
    if q.kind in ("age_wed", "age_child"):
        return p[q.a].age + (c.wed if q.kind == "age_wed" else c.born)
    if q.kind == "span":
        return c.born
    if q.kind == "between":
        return abs(c.born - c.wed)
    if q.kind == "first":
        return "wed" if c.wed < c.born else "child"
    ages = [x.age for x in p]
    if q.kind in ("oldest", "youngest"):
        return (max if q.kind == "oldest" else min)(range(len(p)), key=ages.__getitem__)
    if q.kind == "older":
        return (q.a if ages[q.a] > ages[q.b] else q.b), abs(ages[q.a] - ages[q.b])
    if q.kind == "born":
        return ages[q.a] - ages[q.b]
    if q.kind in ("later", "ago"):
        return ages[q.a] + (q.n if q.kind == "later" else -q.n)
    if q.kind == "does":
        doing = [i for i, x in enumerate(p) if x.work == q.what]
        return doing[0] if len(doing) == 1 else None
    if q.kind == "job":
        return p[q.a].work

    def common(x, y):
        return tuple(t for t in persons.LANGUAGES if t in x.speaks and t in y.speaks)
    if q.kind == "talk":
        return common(p[q.a], p[q.b])
    if q.kind == "who":
        return tuple(i for i, x in enumerate(p) if q.what in x.speaks)
    return tuple(c for c, x in enumerate(p)
                 if c not in (q.a, q.b) and common(x, p[q.a]) and common(x, p[q.b]))


def _read_people(lang: Language, head: str):
    """The people record a line of facts says, or None: each sentence
    among every one the grammar can say of the people it names, in turn
    (a work and an age, the languages they speak, where two of them
    live, one's group with the years in it, its age and its people);
    who manages whom, by the names each sentence says in any form."""
    P = persons
    named = [P.Person(i) for _, i in sorted(
        (m.start(), i) for i, entry in enumerate(lang.names)
        for m in [re.search(rf"(?<!\w){re.escape(entry['name'])}(?!\w)", head)] if m)]
    said = re.split(r"(?<=\.) ", head)
    staff = lang.people["staff"]
    if said[0] == staff and len(said) > 1:                # who manages whom
        forms = {form: i for i, entry in enumerate(lang.names)
                 for form in roster.person(lang, i).values()}
        name = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True)))
                          + r")(?!\w)")
        place: dict[int, int] = {}
        bosses: dict[int, int] = {}
        told = []
        for sentence in said[1:]:
            found = [place.setdefault(forms[m], len(place)) for m in name.findall(sentence)]
            if len(found) < 2 or found[0] in told or set(found[1:]) & set(bosses):
                return None
            told.append(found[0])
            bosses |= {k: found[0] for k in found[1:]}
        people = tuple(P.Person(i) for i in place)
        return P.Record("boss", people, bosses=tuple(bosses.get(k, -1) for k in range(len(people))),
                        told=tuple(told))
    if len(named) == 1 and len(said) % 2 == 0:            # one's groups, two sentences each
        groups = []
        for k in range(0, len(said), 2):
            stayed, figures = _figures(lang, said[k]), _figures(lang, said[k + 1])
            if len(stayed) != 1 or len(figures) != 2:
                return None
            line = " ".join(said[:k + 2])
            fits = [P.Group(what, figures[1], figures[0], stayed[0]) for what in P.GROUPS]
            fits = [x for x in fits if P.opening(lang, P.Record("group", tuple(named),
                                                                groups=(*groups, x))) == [line]]
            if len(fits) != 1:
                return None
            groups.append(fits[0])
        return P.Record("group", tuple(named), groups=tuple(groups))
    if len(named) == 2 and len(said) == 3:                # a couple: met, married, a child
        # «через рік» is one year: read as «через 1 рік», not where an
        # age says it («31 рік»); «Ein Jahr nach» at a sentence's start too
        one = lang.people["couple"].get("one_year")
        figures = _figures(lang, re.sub(rf"(?<!\d )(?<!\w){re.escape(one)}(?!\w)",
                                        P.years(lang, 1), head, flags=re.IGNORECASE) if one else head)
        if len(figures) != 4:
            return None
        two = tuple(P.Person(x.name, age) for x, age in zip(named, figures))
        n1, n2 = figures[2:]
        fits = []
        for linked, child, first in itertools.product((True, False), "mf", (False, True)):
            if linked and first:
                continue                                  # told from the wedding: said after it
            wed, born = (n1, n1 + n2) if linked else (n2, n1) if first else (n1, n2)
            r = P.Record("couple", two, couple=P.Couple(wed, born, child, linked, first))
            if P.opening(lang, r) == [head]:
                fits.append(r)
        return fits[0] if len(fits) == 1 else None
    if len(named) == 4 and len(said) == 3:                # where two of four live
        ties = []
        for k in range(len(said)):
            line = " ".join(said[:k + 1])
            fits = [P.Tie(a, b, shared) for a, b in itertools.permutations(range(4), 2)
                    for shared in P.TIES]
            fits = [x for x in fits if P.opening(lang, P.Record("place", tuple(named),
                                                                ties=(*ties, x))) == [line]]
            if len(fits) != 1:
                return None
            ties.append(fits[0])
        return P.Record("place", tuple(named), ties=tuple(ties))
    for kind in ("person", "speak", "character"):
        sentences = {}
        for x in named:
            if kind == "person":
                told = [P.Person(x.name, age, work) for work in P.WORKS
                        for age in range(P.AGES[0], P.AGES[1] + 1)]
            elif kind == "character":
                told = [P.Person(x.name, trait=t, habit=h) for t in P.TRAITS for h in range(P.HABITS)]
            else:
                told = [P.Person(x.name, speaks=tuple(t for t in P.LANGUAGES if t in some))
                        for k in (1, 2, 3) for some in itertools.combinations(P.LANGUAGES, k)]
            for y in told:
                sentences[P.opening(lang, P.Record(kind, (y,)))[0]] = y
        read = [sentences.get(s) for s in said]
        if None not in read:
            return P.Record(kind, tuple(read))
    return None


def _people_wrong(r) -> str:
    """What a record read back says that cannot be so, or nothing."""
    P = persons
    p, n = r.people, len(r.people)
    if r.kind == "person" and (any(abs(x.age - y.age) < P.APART for x, y in itertools.combinations(p, 2))
                               or len({x.work for x in p}) < n):
        return "two ages too close or two of one work"
    if r.kind == "speak" and not all(x.speaks for x in p):
        return "someone speaks nothing"
    if r.kind == "character":
        axes = {next(a for a, pair in P.AXES.items() if x.trait in pair) for x in p}
        traits = Counter(x.trait for x in p)
        if len(axes) != 1 or len(traits) != 2:
            return "not both traits of one axis"
        if len({(x.trait, x.habit) for x in p}) != n:
            return "two of one trait told by one habit"
    if r.kind == "place":
        pairs = {frozenset((t.a, t.b)) for t in r.ties}
        if len(pairs) != len(r.ties) or len(r.ties) != n - 1 or not all(
                _lives(r, 0, x, -1) for x in range(n)):
            return "the facts do not join all of them, one by one"
    if r.kind == "boss":
        heads = [k for k in range(n) if r.bosses[k] < 0]
        reach = [_people_answer(r, P.Question("above", k)) for k in range(n)]
        if n != P.STAFF or len(heads) != 1 or any(heads[0] not in up for k, up in enumerate(reach)
                                                  if k != heads[0]):
            return "not one who manages everyone, the rest managed by one each"
        if max(map(len, reach)) > P.DEPTH or max(Counter(b for b in r.bosses if b >= 0).values()) > P.UNDER:
            return "a chain too long, or one who manages too many"
    if r.kind == "couple":
        c = r.couple
        if ({x.gender for x in p} != {"m", "f"} or p[0].age == p[1].age
                or not all(P.MET[0] <= x.age <= P.MET[1] for x in p)):
            return "not a man and a woman of different ages they can meet at"
        if min(c.wed, c.born) < 1 or c.wed == c.born:
            return "a wedding or a birth not after they met, or both in one year"
    if r.kind == "group":
        whats = [x.what for x in r.groups]
        if len(set(whats)) != len(whats) or whats.count("town") != 1:
            return "not one town and other groups"
        for x in r.groups:
            low, high = P.SIZES[x.what]
            if not (low <= x.size <= high and P.OLD[x.what][0] <= x.age <= P.OLD[x.what][1]
                    and 1 <= x.stayed <= x.age):
                return "a group too big, too small or too old, or one in it longer than it has been"
    return ""


def peopled(lang: Language) -> list[str]:
    """Read each people record back: each sentence of its facts among
    every one the grammar can say of the people it names (a work and an
    age, the languages they speak, where two live, one's groups), each
    question among every one it can ask of them; check the text is what
    the grammar says of what was read, that it can be so, and answer
    each question again."""
    P = persons
    rules = {"place": lang.fill(f"{lang.people['nested']} {lang.relation['rule']}"),
             "boss": lang.fill(lang.people["chain"])}
    found = []
    for _, text in records_of(P, lang):
        lines = text.split("\n")
        qa = [line for line in lines if line[:2] in ("> ", "< ")]
        top = lines[:len(lines) - len(qa)]
        ruled = top[:1] in [[rule] for rule in rules.values()]
        r = _read_people(lang, top[-1]) if top and len(top) == 1 + ruled else None
        if r is not None:
            r = replace(r, rule=ruled and top[0] == rules.get(r.kind))
        if r is None or P.opening(lang, r) != top or not qa or len(qa) % 2:
            found.append(f"people: not what the grammar says: «{text}»")
            continue
        head = top[-1]
        if wrong := _people_wrong(r):
            found.append(f"people: {wrong}: «{head}»")
        n = len(r.people)
        two = list(itertools.permutations(range(n), 2))
        if r.kind == "person":
            asked = [P.Question(e) for e in P.ENDS] + [P.Question("job", a) for a in range(n)]
            asked += [P.Question(k, a, b) for k in ("older", "born") for a, b in two]
            asked += [P.Question(k, a, n=y) for k in P.WHEN for a in range(n)
                      for y in range(P.YEARS[0], P.YEARS[1] + 1)]
            asked += [P.Question("does", what=w) for w in P.WORKS]
        elif r.kind == "speak":
            asked = [P.Question(k, a, b) for k in ("talk", "help") for a, b in two]
            asked += [P.Question("who", what=t) for t in P.LANGUAGES]
        elif r.kind == "place":
            asked = [P.Question("same", a, b, what=x) for a, b in two for x in P.PLACES]
        elif r.kind == "boss":
            asked = [P.Question(k, a) for k in ("boss", "manages", "above") for a in range(n)]
            asked += [P.Question("head")] + [P.Question(k, a, b) for k in ("is_above", "same_boss")
                                             for a, b in two]
        elif r.kind == "character":
            asked = [P.Question(k, what=t) for k in ("trait", "act") for t in P.TRAITS]
            asked += [P.Question(k, a, what=t) for k in ("like", "is_trait") for a in range(n)
                      for t in P.TRAITS]
        elif r.kind == "couple":
            asked = [P.Question("older", a, b) for a, b in two]
            asked += [P.Question(k, a) for k in ("age_wed", "age_child") for a in range(n)]
            asked += [P.Question(k) for k in ("span", "between", "first")]
        else:
            three = list(itertools.permutations(range(len(r.groups)), 2))
            asked = [P.Question(k, a, b) for k in ("bigger", "earlier") for a, b in three]
            asked += [P.Question(k, a) for k in ("besides", "existed", "start")
                      for a in range(len(r.groups))]
        questions = {P.ask(lang, r, q): q for q in asked}
        if len(questions) != len(asked):
            found.append(f"people: two questions said alike: «{head}»")
        tied = {frozenset((t.a, t.b)) for t in r.ties}
        for line, said in zip(qa[::2], qa[1::2]):
            q = questions.get(line.removeprefix("> "))
            if not line.startswith("> ") or q is None:
                found.append(f"people: «{line}» is not a question the grammar asks of them: «{head}»")
                continue
            value = _people_answer(r, q)
            if q.kind == "born" and value <= 0:
                found.append(f"people: «{line}» asks of one born after the other: «{head}»")
                continue
            if q.kind == "help" and (_people_answer(r, P.Question("talk", q.a, q.b)) or len(value) != 1):
                found.append(f"people: «{line}» asks of help where it is not one helper: «{head}»")
                continue
            if q.kind == "same" and frozenset((q.a, q.b)) in tied:
                found.append(f"people: «{line}» asks what a fact says: «{head}»")
                continue
            # told from the wedding, the years between and the order are
            # said; told from the meeting, so are the years to the birth
            if r.kind == "couple" and q.kind in (("between", "first") if r.couple.chain
                                                 else ("span",)):
                found.append(f"people: «{line}» asks what a fact says: «{head}»")
                continue
            if (value is None and q.kind != "same") or (value == () and q.kind != "talk"):
                found.append(f"people: «{line}» has no answer in the text: «{head}»")
                continue
            expected = P.said(lang, r, q, value)
            if said != f"< {expected}":
                found.append(f"people: «{line}» answered «{said}», what is said gives «{expected}»")
        if "{" in text:
            found.append(f"people: «{text}»")
    return found


def figures(lang: Language) -> list[str]:
    """Read each figure record's text back to the one figure, thing and
    people the grammar says it with, and answer its questions from these
    alone: what the figure means, why its image fits and its kind come
    from the figure; yes or no from whether the question asks what it
    means or the opposite. The questions quote what the text says, and
    every kind asks yes as often as no."""
    known: dict[str, list[figure.Record]] = {}
    for r in figure.every():
        known.setdefault(figure.said(lang, r), []).append(r)
    found = []
    asked: Counter = Counter()
    for r, text in records_of(figure, lang):
        story, *qa = text.split("\n")
        read = known.get(story, [])
        if len(read) != 1:
            found.append(f"figure: «{story}» reads as {len(read)} figures")
            continue
        read = read[0]
        if len(qa) != 2 * len(figure.QUESTIONS) or "{" in text:
            found.append(f"figure: «{text}»")
            continue
        if figure.quote(lang, read).lower() not in story.lower():
            found.append(f"figure: «{story}» does not say «{figure.quote(lang, read)}»")
        for (question, reply), kind in zip(zip(qa[::2], qa[1::2]), figure.QUESTIONS):
            if kind == "yesno":
                ways = [yes for yes in (True, False)
                        if question == f"> {figure.question(lang, read, kind, yes)}"]
                if len(ways) != 1:
                    found.append(f"figure: «{question}» asks neither what «{story}» means "
                                 "nor its opposite")
                    continue
                asked[read.kind, ways[0]] += 1
                expected = figure.answer(lang, replace(read, yes=ways[0]), kind)
            else:
                if question != f"> {figure.question(lang, read, kind)}":
                    found.append(f"figure: «{question}» is not what «{story}» is asked")
                expected = figure.answer(lang, read, kind)
            if reply != f"< {expected}":
                found.append(f"figure: «{question}» answered «{reply}», the text gives «{expected}»")
    for kind in figure.KINDS:
        if asked[kind, True] != asked[kind, False]:
            found.append(f"figure: {kind} asks yes {asked[kind, True]} times, "
                         f"no {asked[kind, False]}")
    return found


def propernames(lang: Language) -> list[str]:
    """Read each proper-name record back from its first line: the people it
    names, found by the words of the language's lists of names in any of
    their forms, each named in a way its kind names them, and what else
    the line can say (an order, a parent, a style, what was done, who is
    a neighbour). A form two names share («Пимона»: Пимон, Пимін) reads
    both ways; the questions, which name people in forms of their own,
    leave the readings that can ask them all. At least one must, and
    every such reading must answer each question as the record does. The
    genders, orders, styles and roles come in turn."""
    index = _name_index(lang)
    found = []
    turns: dict[str, Counter] = {kind: Counter() for kind in propername.kinds(lang)}
    for r, text in records_of(propername, lang):
        story, *qa = text.split("\n")
        questions, replies = qa[::2], qa[1::2]
        if len(questions) != len(replies) or len(set(questions)) != len(questions):
            found.append(f"propername: «{text}»")
            continue
        readings = []
        for c in _propername_readings(lang, index, story):
            if propername.opening(lang, c) != story:
                continue
            can = {f"> {propername.ask(lang, c, w)}": f"< {propername.answer(lang, c, w)}"
                   for w in propername.questions(lang, c)}
            if sorted(can) == sorted(questions):
                readings.append((c, can))
        if not readings:
            found.append(f"propername: «{story}» reads as no record that asks {questions}")
            continue
        for question, reply in zip(questions, replies):
            for c, can in readings:
                if reply != can[question]:
                    found.append(f"propername: «{question}» answered «{reply}», «{story}» gives "
                                 f"«{can[question]}»")
        turns[r.kind][_propername_turn(r)] += 1
    for kind, counted in turns.items():
        if len(set(counted.values())) > 1:
            found.append(f"propername: {kind} comes in turns unevenly: {dict(counted)}")
    return found


def _name_index(lang: Language) -> dict[str, list[tuple]]:
    """Every form of every first name and surname of the language's
    lists → what it may be: («first», gender, entry) or («family», family)."""
    index: dict[str, list[tuple]] = {}
    for g in "mf":
        for entry in lang.first_names.get(g, ()):
            for form in {v for k, v in entry.items() if k in roster.CASES}:
                index.setdefault(form.lower(), []).append(("first", g, entry))
    for family in lang.surnames:
        for form in {v for g in "mf" for k, v in family[g].items() if k in roster.CASES}:
            index.setdefault(form.lower(), []).append(("family", family))
    return index


def _propername_cases(lang: Language, kind: str) -> dict[str, str]:
    """The case each person of a kind's first line is said in: «{y[gen]}»."""
    said = propername.section(lang, kind)
    templates = [*propername.listed_of(said.get("say", "")), said.get("then", "")]
    cases: dict[str, str] = {}
    for role, case in re.findall(r"\{(\w+)\[(\w+)\]\}", " ".join(templates)):
        cases.setdefault(role, case)
    return cases


def _propername_readings(lang: Language, index: dict, story: str) -> list:
    """Every record of every kind the language has whose people are
    named in the line: a person only where the line says them so."""
    firsts: dict[int, tuple] = {}
    families: dict[int, dict] = {}
    for word in WORD.findall(story.lower()):
        for found in index.get(word, ()):
            if found[0] == "first":
                firsts[id(found[2])] = found[1:]
            else:
                families[id(found[1])] = found[1]

    def said(kind: str, style: str, case: str, genders: str = "mf") -> list:
        """The people a style names in a case that the line says."""
        out = []
        firsts_of = ([(g, e) for g, e in firsts.values() if g in genders] if "{first}" in style
                     else [(g, None) for g in genders])
        n = propername.surnames(style)
        for g, first in firsts_of:
            for picked in itertools.product(families.values(), repeat=n):
                p = propername.Person(g, first, *picked)
                phrase = propername.called(lang, kind, p, style)[case]
                if re.search(rf"(?<![\w'’]){re.escape(phrase)}(?![\w'’])", story, re.I):
                    out.append(p)
        return out

    out = []
    for kind in propername.kinds(lang):
        sec, cases = propername.section(lang, kind), _propername_cases(lang, kind)
        if kind == "parts":
            out += [propername.Record(kind, (p,), k) for k, style in enumerate(sec["orders"])
                    for p in said(kind, style, "nom")]
        elif kind == "family":
            sons = said(kind, "{first}", cases["son"], "m")
            daughters = said(kind, "{first}", cases["daughter"], "f")
            if propername.two_parents(lang):
                parents = itertools.product(said(kind, sec["parent"], cases["father"], "m"),
                                            said(kind, sec["parent"], cases["mother"], "f"))
            else:
                parents = ((p,) for p in said(kind, sec["parent"], cases["parent"]))
            out += [propername.Record(kind, (*ps, s, d), k)
                    for ps in parents for s in sons for d in daughters
                    for k in range(len(sec["say"]))]
        elif kind == "case":
            ys = said(kind, "{first}", cases["y"])
            out += [propername.Record(kind, (x, y), k, frames)
                    for k, style in enumerate(sec["styles"]) for x in said(kind, style, cases["x"])
                    for y in ys for frames in propername.subsets(list(sec["frames"]))]
        else:
            ys = said(kind, "{first}", cases["y"])
            told = said(kind, "{first} {surname}", cases["a"])
            out += [propername.Record(kind, (y, a, b), roles=roles)
                    for y in ys for a in told for b in told
                    for roles in (propername.ROLES, propername.ROLES[::-1])]
    return out


def _propername_turn(r) -> tuple:
    """What a proper-name record takes in turn with the others of its kind."""
    p = r.people
    if r.kind == "parts":
        return p[0].gender, r.variant
    if r.kind == "family":
        return r.variant, p[0].gender
    if r.kind == "case":
        return p[0].gender, r.variant, p[1].gender
    return p[0].gender, r.roles, p[1].gender, p[2].gender


def boards(lang: Language) -> list[str]:
    """Read each game record's board back from its drawing, row by row
    from the top, check a game reaches it, and answer its questions by
    solving that board alone."""
    side = game.SIDE
    axis = "  " + " ".join(str(x + 1) for x in range(side))
    found = []
    for r, text in records_of(game, lang):
        if not isinstance(r, game.Record):
            continue
        lines = text.split("\n")
        qa = [line for line in lines if line[:2] in ("> ", "< ")]
        head = lines[:len(lines) - len(qa)]
        rows, at = head[1:-1], {}
        if len(head) != side + 2 or head[-1] != axis:
            found.append(f"game: no board: «{text}»")
            continue
        for i, row in enumerate(rows):
            y, cells = side - 1 - i, row[2:].split(" ")
            if not row.startswith(f"{y + 1} ") or len(cells) != side:
                found.append(f"game: a row of the board is not row {y + 1}: «{row}»")
            at |= {(x, y): c for x, c in enumerate(cells) if c != grid.EMPTY}
        if set(at.values()) - set(game.MARKS) or not game.reachable(at):
            found.append(f"game: a board no game reaches: «{text}»")
            continue
        board = tuple((x, y, m) for (x, y), m in sorted(at.items(), key=lambda c: (c[0][1], c[0][0])))
        if head not in [game.opening(lang, game.Record(board, rule, r.questions))
                        for rule in (True, False)]:
            found.append(f"game: not what the grammar says: «{head[0]}»")
        for (asked, answer), q in zip(zip(qa[::2], qa[1::2]), r.questions):
            value = game.answer(at, q)
            expected = None if value is None else game.said(lang, value)
            if asked != f"> {lang.fill(game.ask(lang, q))}" or answer != f"< {expected}":
                found.append(f"game: «{asked}» answered «{answer}», the board gives «{expected}»")
        if len(qa) != 2 * len(r.questions) or "{" in text:
            found.append(f"game: «{text}»")
    return found


def chains(lang: Language) -> list[str]:
    """Read each city chain of the game records back from its text: the
    cities after the last colon of the first line, the cities the third
    question offers after its colon, each one the game knows; check the text is
    what the grammar says of them, and answer its questions by solving
    that chain alone."""
    names = sorted(lang.game["chain"]["cities"], key=len, reverse=True)
    city = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)")
    found = []
    for r, text in records_of(game, lang):
        if not isinstance(r, chain.Chain):
            continue
        head, *qa = text.split("\n")
        named = head[head.rfind(": ") + 2:].removesuffix(".")
        cities = tuple(city.findall(named))
        if ", ".join(cities) != named or len(cities) < 2:
            found.append(f"game: not a chain of cities the game knows: «{head}»")
            continue
        if head not in [chain.opening(lang, chain.Chain(cities, rule)) for rule in (True, False)]:
            found.append(f"game: not what the grammar says: «{head}»")
        offered = ()            # asked third, where the chain keeps the rules
        if chain.broken(lang, cities) is None and len(qa) > 4:
            offered = tuple(city.findall(qa[4].rsplit(": ", 1)[-1]))
        read = chain.Chain(cities, False, offered)
        kinds = chain.asked(read)
        if len(qa) != 2 * len(kinds) or (offered and len(offered) != 3):
            found.append(f"game: not the questions the chain asks: «{text}»")
            continue
        for (asked, answer), kind in zip(zip(qa[::2], qa[1::2]), kinds):
            value = chain.answer(lang, cities, kind, offered)
            expected = None if value is None else chain.said(lang, value)
            if asked != f"> {chain.ask(lang, read, kind)}" or answer != f"< {expected}":
                found.append(f"game: «{asked}» answered «{answer}», the chain gives «{expected}»")
        if "{" in text:
            found.append(f"game: «{text}»")
    return found


def piles(lang: Language) -> list[str]:
    """Read each pebble game of the game records back from its first
    line: the names in order (the two players, who starts, who makes
    each move) and the numbers in order (the pebbles at the start, then
    each move); check the moves keep the rules and the text is what the
    grammar says of them, and answer its questions by searching again."""
    index = {person["name"]: i for i, person in enumerate(lang.names)}
    names = sorted(index, key=len, reverse=True)
    name = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)")
    found = []
    for r, text in records_of(game, lang):
        if not isinstance(r, pebbles.Record):
            continue
        head, *qa = text.split("\n")
        who, numbers = name.findall(head), [int(n) for n in re.findall(r"\d+", head)]
        if len(who) < 3 or not numbers or who[2] not in who[:2] or who[0] == who[1]:
            found.append(f"game: no players, pile or first move: «{head}»")
            continue
        read = pebbles.Record(numbers[0], (index[who[0]], index[who[1]]), who.index(who[2]),
                              tuple(numbers[1:]), False)
        if not pebbles.legal(read):
            found.append(f"game: a move the rules do not allow: «{head}»")
            continue
        # who wins is asked only where the text says the rules; a text
        # that is neither opening is judged by its questions, once wrong
        said = {rule: pebbles.opening(lang, replace(read, rule=rule)) for rule in (True, False)}
        if head not in said.values():
            found.append(f"game: not what the grammar says: «{head}»")
        bare = pebbles.asked(read)
        read = replace(read, rule=head == said[True] or head != said[False] and len(qa) > 2 * len(bare))
        kinds = pebbles.asked(read)
        if len(qa) != 2 * len(kinds):
            found.append(f"game: not the questions the game asks: «{text}»")
            continue
        for (asked, answer), kind in zip(zip(qa[::2], qa[1::2]), kinds):
            value = pebbles.answer(read, kind)
            expected = None if value is None else pebbles.said(lang, read, kind, value)
            if asked != f"> {pebbles.ask(lang, read, kind)}" or answer != f"< {expected}":
                found.append(f"game: «{asked}» answered «{answer}», the search gives «{expected}»")
        if "{" in text:
            found.append(f"game: «{text}»")
    return found


def histories(lang: Language) -> list[str]:
    """Read each history record's facts back from its sentences — any
    event in any year from 1000 to 2030, anyone of the names born in any
    year from 1900 — check each event's year is the year it was, read
    each question back among all the grammar can ask of these facts, and
    answer it from the years alone."""
    h = history
    people = range(len(lang.names))
    # every event and birth in every form, its year a mark to read back
    # (no year is a word the euphony reads), any year from 1000 to 2030
    mark = 9999
    facts = ([h.Fact("event", e, mark, k) for e in h.EVENTS
              for k in range(len(h.forms(lang.history["event"])))]
             + [h.Fact("born", str(i), mark, k) for i in people
                for k in range(len(h.forms(lang.history["born"])))])
    shapes = {h.told(lang, h.sentence(lang, f)) + ".": f for f in facts}
    year = re.compile(r"(?<!\d)(1\d{3}|20[0-2]\d|2030)(?!\d)")

    def known_of(story: str) -> dict:
        """The sentences of the story that say an event or a birth, each as
        the fact it says in its year."""
        found = {}
        for sentence in re.split(r"(?<=\.) ", story):
            years = year.findall(sentence)
            f = shapes.get(year.sub(str(mark), sentence)) if len(years) == 1 else None
            if f is not None:
                found[sentence] = replace(f, year=int(years[0]))
        return found

    found = []
    for r, text in records_of(h, lang):
        story, *qa = text.split("\n")
        said = read_back(known_of(story), story)
        if said is None:
            found.append(f"history: a sentence that is no event or birth: «{story}»")
            continue
        found += [f"history: «{h.sentence(lang, f)}», but that was in {h.EVENTS[f.what]}"
                  for f in said if f.kind == "event" and h.EVENTS[f.what] != f.year]
        events = [f.what for f in said if f.kind == "event"]
        pairs = [(a, b) for a in events for b in events if a != b]
        asks = ([h.Question("earlier", a, b) for a, b in pairs]
                + [h.Question("between", a, b) for a, b in pairs] + [h.Question("latest")]
                + [h.Question("before_birth", a, b) for a, b in pairs]
                + [h.Question(kind, e) for e in events for kind in ("since_birth", "yesno")])
        heard = {}
        for q in asks:
            for k in range(len(h.forms(lang.history[q.kind]))):
                try:
                    heard.setdefault(f"> {h.told(lang, h.ask(lang, replace(q, form=k), said))}",
                                     replace(q, form=k))
                except KeyError:                  # «who» asked of a record with no birth
                    pass
        for asked, reply in zip(qa[::2], qa[1::2]):
            q = heard.get(asked)
            value = None if q is None else h.answer(said, q)
            expected = None if value is None else h.said(lang, q, value)
            if reply != f"< {expected}":
                found.append(f"history: «{asked}» answered «{reply}», the text gives «{expected}»")
        if len(qa) % 2 or "{" in text:
            found.append(f"history: «{text}»")
    return found


def _frame(frame: str) -> re.Pattern:
    """A frame of `meaning` with its `{word}` as a group to read back."""
    head, _, tail = frame.partition("{word}")
    return re.compile(re.escape(head) + "(.+)" + re.escape(tail) + "$")


def _elided(word: str, known: set[str] | frozenset[str], says=None) -> bool:
    """A known word, or words elided before another: «l'avoir» is «le» or
    «la» and «avoir», «n'atteignit» «ne» and «atteignit»."""
    says = says or (lambda w: w in known)
    if says(word):
        return True
    *cut, last = re.split(r"['’]", word)
    return bool(cut) and _elided(last, known, says) and all(
        any(len(k) == len(part) + 1 and k.startswith(part) for k in known) for part in cut)


def _sounds(word: str) -> set[str]:
    """A word and its euphonic twins: `lang.fill` says «узяв» after a
    consonant and «взяв» after a vowel, «й» for «і»."""
    twins = {"у": "в", "в": "у", "і": "й", "й": "і"}
    return {word} | ({twins[word[0]] + word[1:]} if word[:1] in twins else set())


def meanings(lang: Language) -> list[str]:
    """Read each definition record back. A question in one of the
    language's frames quotes a word: the card it names, whose definition
    must say only the language's NSM and the card's own molecules, with a
    capital after every full stop and every quote that opens speech (a
    word named, «the word “like”», keeps its small letter). A definition before a
    frame asks for a word: it must be a definition the first kind gives,
    answered with that card's word. Every card is asked once in each
    frame of `define`, the same definition each time, and named back
    once; a card that is a thing or a person once as such («Що таке
    хліб?»), in a frame that agrees with its `form`, with the same
    definition; a word of its `also` once, answered with the card's word
    and the same definition. A deeper definition is asked once, quoting the card's
    word and the words of the cards it names, and named back with the
    card's word like any other."""
    m = meaning
    by_word = {e.word: e for e in m.entries(lang.code)}
    by_also = {w: e for e in m.entries(lang.code) for w in e.also}
    also: dict[str, tuple[str, str]] = {}    # a word of `also` → its card, its definition
    defines = [_frame(f) for f in lang.meaning["define"]]
    by_noun = {(shape, getattr(e, shape)): e for e in m.entries(lang.code)
               for shape in m.NOUNS if getattr(e, shape)}
    forms = {e.form or "m" for e in m.entries(lang.code)}
    noun_frames = [(shape, form, _asked(f)) for shape in m.NOUNS for form in sorted(forms)
                   if not isinstance(lang.meaning[shape], dict) or form in lang.meaning[shape]
                   for f in m.frames(lang, shape, form if isinstance(lang.meaning[shape], dict) else "")]
    # each card in each frame as the euphony says it, where the language
    # asks for it (`meaning.euphony`): «Qu'est-ce qu'un abri ?»
    said_as = lang.fill if lang.meaning.get("euphony") else str
    noun_said = {said_as(f.format(**{shape: getattr(e, shape)})): (shape, form, e)
                 for e in m.entries(lang.code) for shape in m.NOUNS if getattr(e, shape)
                 for s, form, _ in noun_frames if s == shape
                 for f in m.frames(lang, shape, form if isinstance(lang.meaning[shape], dict) else "")}
    nouns: dict[str, str] = {}               # a card asked as a thing or a person → its definition
    wordings: set[tuple[str, int]] = set()   # (card, frame of `define`) asked
    deepers = [_asked(f) for shape in ("deeper2", "deeper") for f in lang.meaning.get(shape, [])]  # two words first: one word's pattern takes both
    deeper_of = {(e.word, e.via): e for e in m.deeper_entries(lang.code)}
    deeper_said: dict[tuple[str, int], str] = {}
    names = lang.meaning["name"]
    words, phrases = m.vocabulary(lang.code)
    found: list[str] = []
    defined: dict[str, str] = {}             # card → its definition
    named: Counter = Counter()               # (definition, word asked) → times
    for _, _, text in records_of(m, lang):
        lines = text.split("\n")
        if len(lines) != 2 or lines[0][:2] != "> " or lines[1][:2] != "< ":
            found.append(f"meaning: not one question and one answer: «{text}»")
            continue
        asked, reply = lines[0][2:], lines[1][2:]
        deep = next((g.groupdict() for f in deepers if (g := f.match(asked))), None)
        if deep is not None:
            key = (deep["word"], tuple(dict.fromkeys((deep["a"], deep.get("b") or deep["a"]))))
            e = deeper_of.get(key)
            if e is None:
                found.append(f"meaning: a deeper definition of no card with these words: «{asked}»")
                continue
            if (e.id, e.index) in deeper_said:
                found.append(f"meaning: the deeper definition {e.index} of «{e.word}» asked twice")
            deeper_said[e.id, e.index] = reply
            found += _definition_problems(lang, e, reply, words, phrases)
            continue
        quoted, which = next(((g.group(1), i) for i, f in enumerate(defines)
                              if (g := f.match(asked))), (None, -1))
        frame = next((f for f in names if asked.endswith(" " + f)), None)
        if quoted is None and frame is None:
            noun = noun_said.get(asked) or next(
                ((shape, form, by_noun[shape, g.group(shape)]) for shape, form, f in noun_frames
                 if (g := f.match(asked)) and (shape, g.group(shape)) in by_noun), None)
            if noun is not None:
                shape, form, e = noun
                if isinstance(lang.meaning[shape], dict) and form != (e.form or "m"):
                    found.append(f"meaning: «{asked}» does not agree with the form of {e.id}")
                if e.id in nouns:
                    found.append(f"meaning: {e.id} asked twice as a thing or a person")
                nouns[e.id] = reply
                continue
        if quoted is None and frame is not None:
            named[asked[:-len(frame) - 1], reply] += 1
            continue
        if quoted in by_also:
            card = by_also[quoted]
            head = m.upper_first(card.word) + ". "
            if quoted in also:
                found.append(f"meaning: «{quoted}» asked twice")
            elif not reply.startswith(head):
                found.append(f"meaning: «{quoted}» is not answered with «{card.word}» — «{reply}»")
            also[quoted] = card.id, reply[len(head):]
            continue
        card = by_word.get(quoted)
        if card is None:
            found.append(f"meaning: no frame of the language around a card's word: «{asked}»")
            continue
        if (card.id, which) in wordings:
            found.append(f"meaning: «{card.word}» asked twice in one frame")
        if defined.setdefault(card.id, reply) != reply:
            found.append(f"meaning: «{card.word}» defined two ways")
        wordings.add((card.id, which))
        found += _definition_problems(lang, card, reply, words, phrases)
    for (cid, index), definition in deeper_said.items():
        e = next(d for d in m.deeper_entries(lang.code) if (d.id, d.index) == (cid, index))
        asked = {w: n for (d, w), n in named.items() if d == definition}
        if asked != {m.upper_first(e.word) + ".": 1}:
            found.append(f"meaning: «{definition}» asks for «{e.word}», answered {asked}")
        if definition in defined.values():
            found.append(f"meaning: the deeper definition of {cid} is a card's own: «{definition}»")
    found += [f"meaning: the deeper definition {e.index} of {e.id} is not asked"
              for e in m.deeper_entries(lang.code) if (e.id, e.index) not in deeper_said]
    for e in by_word.values():
        if len({w for c, w in wordings if c == e.id}) != len(defines):
            found.append(f"meaning: {e.id} is not asked in every frame of `define`")
        if (e.what or e.who) and nouns.get(e.id) != defined.get(e.id):
            found.append(f"meaning: {e.id} is not asked as a thing or a person with its definition")
        definition = defined.get(e.id)
        asked = {w: n for (d, w), n in named.items() if d == definition}
        if definition is None or not asked:
            found.append(f"meaning: {e.id} is not asked both ways")
        elif asked != {m.upper_first(e.word) + ".": 1}:
            found.append(f"meaning: «{definition}» asks for «{e.word}», answered {asked}")
    for word, e in by_also.items():
        if word not in also:
            found.append(f"meaning: «{word}» ({e.id}) is not asked")
        elif also[word][1] != defined.get(e.id):
            found.append(f"meaning: «{word}» is not answered with the definition of {e.id}")
    stray = {d for d, _ in named} - set(defined.values()) - set(deeper_said.values())
    found += [f"meaning: a word asked of «{d}», which defines no card" for d in sorted(stray)]
    seen = Counter(defined.values())
    found += [f"meaning: two words defined «{d}»" for d, n in seen.items() if n > 1]
    return found


def _definition_problems(lang: Language, card, definition: str, words: frozenset[str],
                         phrases: tuple[str, ...]) -> list[str]:
    """A definition as said: no molecule left in braces, only the language's
    NSM and the card's own molecules, a capital at every sentence, a full
    stop at the end."""
    found = []
    if "{" in definition or "}" in definition:
        found.append(f"meaning: {card.id}: an unfilled molecule — «{definition}»")
    if lang.code != "en":
        own = {w.lower() for line in card.lines for w in WORD.findall(
            " ".join(BRACE_SURFACE.findall(line)))}
        rest = " " + definition.lower() + " "
        for phrase in phrases:
            rest = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", rest)
        known = words | own
        bad = sorted({w for w in WORD.findall(rest)
                      if not _elided(w, known, lambda w: bool(_sounds(w) & known))})
        if bad:
            found.append(f"meaning: {card.id} says {', '.join(bad)}, "
                         f"not the language's NSM — «{definition}»")
    # a sentence starts the text, follows a full stop, or opens a quote;
    # a quote that closes on a comma goes on: «says “Do this,” or»
    if any(not s.isupper() for s in re.findall(r"(?:^|(?<!,)[.”»] |: [“«„])(\w)", definition)):
        found.append(f"meaning: {card.id}: a sentence in lower case — «{definition}»")
    if not re.search(r"\.[”»“]?$|[”»“]\.$", definition):
        found.append(f"meaning: {card.id}: no full stop at the end — «{definition}»")
    return found


def _asked(template: str) -> re.Pattern:
    """A question template as a pattern: each {slot} a group of its name."""
    parts = re.split(r"\{(\w+)\}", template)
    return re.compile("".join(re.escape(x) if i % 2 == 0 else f"(?P<{x}>.+?)"
                              for i, x in enumerate(parts)) + "$")


def _named(code: str) -> tuple[set[str], set[str]]:
    """The names a program binds — variables, functions, parameters, loop
    names — and the names it reads."""
    bound, read = set(), set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Name):
            (bound if isinstance(node.ctx, ast.Store) else read).add(node.id)
        elif isinstance(node, ast.FunctionDef):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
    return bound, read


def programs(lang: Language) -> list[str]:
    """Read each program record back from its text, run the program
    again and answer its questions from the run: what it printed, how
    many lines, the last one, how many times a line ran or a function was
    called, a word's index in a list, why a branch was taken; what it
    computes, by the domain its names belong to. A program binds only the
    language's names, and every question is one of the grammar's."""
    grammar = lang.program
    asks = {k: _asked(grammar[k]) for k in
            ("prints", "lines", "last", "times", "calls", "index", "why", "task")}
    names = grammar["names"]
    domains = {frozenset(names[k] for k in program.keys(s, d)): d     # names → domain
               for s in program.SHAPES if "task" in program.ASKS[s] for d in program.DOMAINS[s]}
    found = []
    for _, text in records_of(program, lang):
        lines = text.split("\n")
        cut = next(i for i, line in enumerate(lines) if line.startswith("> "))
        code, qa = "\n".join(lines[:cut]) + "\n", lines[cut:]
        try:
            done = program.run(code)
            bound, read = _named(code)
        except Exception as e:                    # a program that does not run
            found.append(f"program: «{code}» fails: {e!r}")
            continue
        if bound - set(names.values()) or read - bound - {"print", "range", "len"}:
            found.append(f"program: names not of the language: «{code}»")
        for asked, answer in zip(qa[::2], qa[1::2]):
            kind, match = next(((k, m) for k, p in asks.items()
                                if (m := p.match(asked[2:]))), (None, None))
            expected = None
            if kind == "prints" and len(done.output) == 1:
                expected = done.output[0]
            elif kind == "lines":
                expected = str(len(done.output))
            elif kind == "last" and done.output:
                expected = done.output[-1]
            elif kind == "times":
                at = [i for i, line in enumerate(code.split("\n"), 1)
                      if line.strip() == match["line"]]
                expected = str(sum(done.lines[i] for i in at)) if at else None
            elif kind == "calls":
                expected = str(done.calls[match["name"]])
            elif kind == "index":
                listed = done.names.get(match["name"], [])
                expected = str(listed.index(match["item"])) if match["item"] in listed else None
            elif kind == "why" and done.output == [match["out"]]:
                cond = program.condition(code.split("\n"), done.names)
                if cond:
                    op, a, b, held = cond
                    expected = grammar["because"][program.BECAUSE[op, held]].format(a=a, b=b) + "."
            elif kind == "task":
                domain = domains.get(frozenset(bound))
                twice = sum(done.calls.values()) == 2
                task = domain and grammar["tasks"].get(domain + ("2" if twice else ""))
                expected = task and capitalized(task) + "."
            if answer != f"< {expected}":
                found.append(f"program: «{asked}» answered «{answer}», the run gives «{expected}»")
        if len(qa) % 2 or "{" in text.replace("{0}", ""):
            found.append(f"program: «{text}»")
    return found


# French pads its guillemets: « mot »; German closes „Wort“
QUOTED = re.compile(r"[«“„]\s*(.+?)\s*[»”“]")
SPELT = re.compile(r"[^\W\d_](?:-[^\W\d_])+")    # a word spelled: «К-І-Т»


def wordings(lang: Language, library: Library) -> list[str]:
    """Each word record against what it quotes, taken from the question
    text alone: the letters of the word, the words of the sentence, the
    mark it ends with, and whether the word is a noun or a verb; a
    letter's neighbours and kind by the grammar's alphabet, a spelling
    letter by letter, and two words in a dictionary's order; what a thing
    named for something is for, and the name of what is for it, by the
    one name of `named_for` the question says."""
    numbers = {tuple(WORD.findall(say(lang, n).lower())): n
               for say in (arithmetic.number, word_records.count)
               for n in range(1, arithmetic.BIG + 1)}
    nouns = {w["nom"] for w in lang.objects.values()}
    verbs = {forms["inf"] for forms in lang.verbs.values() if "inf" in forms}
    abc, same = lang.words["alphabet"], lang.words.get("same", {})
    neither, sounds = lang.words.get("neither", ""), lang.words["sounds"]
    clues = {v: k for k, v in lang.words["clues"].items()}
    headwords = word_records.headwords(lang)
    banks = {k: {headwords[i] for i in group} for group in word_records.choices() for k in group}

    def place(word: str) -> list[int]:
        return [abc.find(same.get(c, c)) for c in word.lower()]     # «Apfel»: a noun's capital

    found = []
    for q, text in records_of(word_records, lang, library):
        asked, said = text.split("\n")
        said = said[2:].rstrip(".")
        quoted = QUOTED.findall(asked)
        letters = [c for c in quoted[0] if c.isalpha()] if quoted else []
        if q.op == "fit":
            # Recover the clue, the four options and the answer from
            # the text, independently of q.key and the order of options.
            clue, _, menu = asked[2:].partition(" [")
            quoted = QUOTED.findall(menu)  # a clue itself can quote speech
            key = clues.get(clue)
            frames = [lang.words["fit"], *lang.words["fit_also"]]
            right = (key in banks and len(quoted) == 4 and set(quoted) == banks[key]
                     and any(asked == "> " + frame.format(*quoted, clue=clue) for frame in frames)
                     and said.casefold() == headwords[key].casefold())
        elif q.op == "first_letter":
            right = letters and said == letters[0].upper()
        elif q.op == "last_letter":
            right = letters and said == letters[-1].upper()
        elif q.op == "letters":
            right = _numbers(said, numbers) == [len(letters)]
        elif q.op == "sentence_words":
            right = quoted and _numbers(said, numbers) == [len(quoted[0].split())]
        elif q.op == "is_question":
            yes = quoted and quoted[0].endswith("?")
            right = quoted and said == lang.answers["yes" if yes else "no"].rstrip(".")
        elif q.op == "kind":
            word = quoted[0] if quoted else ""
            kind = "thing" if word in nouns else "action" if word in verbs else ""
            right = kind and said.lower() == lang.words["kinds"][kind].lower()
        elif q.op in ("after", "before"):
            at = abc.find(quoted[0]) if quoted and len(quoted[0]) == 1 else -1
            near = at + (1 if q.op == "after" else -1)
            right = at >= 0 and 0 <= near < len(abc) and said == abc[near].upper()
        elif q.op == "vowel":
            letter = quoted[0] if quoted and len(quoted[0]) == 1 else ""
            kind = "vowel" if letter in lang.words["vowels"] else "consonant"
            right = (letter in abc and letter not in neither
                     and said.lower() == sounds[kind].lower())
        elif q.op == "vowels_in":
            word = quoted[0] if quoted else ""
            right = (word and not set(word) & set(neither) and -1 not in place(word)
                     and _numbers(said, numbers) == [sum(c in lang.words["vowels"] for c in word.lower())])
        elif q.op == "spell":
            word = quoted[0] if quoted else ""
            right = word and -1 not in place(word) and said == "-".join(word.upper())
        elif q.op == "spelled":
            spelt = SPELT.search(asked)
            right = spelt and said.lower() == spelt.group().replace("-", "").lower()
        elif q.op == "sooner":
            right = (len(quoted) == 2 and quoted[0] != quoted[1]
                     and -1 not in place(quoted[0]) + place(quoted[1])
                     and said == min(quoted, key=place).capitalize())
        elif q.op == "size":
            right = _numbers(said, numbers) == [len(abc)]
        elif q.op in ("for_what", "called"):
            # the one name the question says, by its word or by what it is for
            frame = lang.words[q.op].lower()
            told = [named for named in lang.words["named_for"]
                    if asked[2:].lower() == lang.fill(frame.format(
                        word=named["word"], what=named["what"], **{"for": named["for"]})).lower()]
            answer = (told[0]["for"] if q.op == "for_what"
                      else told[0].get("name", told[0]["word"])) if len(told) == 1 else ""
            right = bool(answer) and said.lower() == answer.lower()
        else:                                   # many: the form the number takes
            noun = lang.objects[q.key]
            form = noun.get(lang.count_form(q.n))
            right = bool(form) and said.endswith(form) and noun["nom"].lower() in asked.lower()
        if not right or "{" in text:
            found.append(f"words: «{text}»")
    return found


LETTERS_SPELT = re.compile(r"[^\W\d_](?:-[^\W\d_])+")     # «Т-к-а-ч-е-н-к-о», as written


def applications(lang: Language) -> list[str]:
    """Read back the options and the question without the generator's answer."""
    passages = {}
    labels = word_records.headwords(lang)
    for source in ("scenes", "clues", "practice", "unseen"):
        for i, group in enumerate(application.groups(source)):
            for role in group:
                if source == "scenes":
                    texts = lang.application[role]["scenes"]
                    questions = (lang.application[role]["ask"],)
                else:
                    texts = [lang.words[source][role]]
                    frames = [lang.words["match"], *lang.words["match_also"]]
                    questions = tuple(frame.format(labels[role]) for frame in frames)
                for passage in texts:
                    passages[passage] = ((source, i), questions)

    def correct(text: str) -> bool:
        rows = text.splitlines()
        if not 4 <= len(rows) <= 6 or not rows[-2].startswith("> "):
            return False
        group = set()
        answers = {}
        copy = " " + lang.words["copy"]
        prompt = rows[-2][2:]
        for letter, line in zip("ABCD", rows[:-2]):
            passage = line[3:]
            if not line.startswith(f"{letter}. ") or passage not in passages:
                return False
            family, questions = passages[passage]
            if any(question in answers for question in questions):
                return False
            group.add(family)
            for question in questions:
                answers[question] = passage if prompt.endswith(copy) else letter + "."
        answer = answers.get(prompt.removesuffix(copy))
        return len(group) == 1 and answer is not None and rows[-1] == "< " + answer

    found = []
    for _, text in records_of(application, lang):
        if not correct(text):
            found.append(f"application: «{text}»")
    return found


def vocabularies(lang: Language) -> list[str]:
    """Each vocabulary record read back: its statement is the sentence of
    one fact of the book senses and no other, its answer what that fact
    gives, and its question offers the answer; a genus asked of is one the
    sense has, and the other option one it has not (core/vocabulary.py)."""
    from nsm.core import vocabulary
    from nsm.lexicon import senses as book
    answers: dict[str, set[str]] = {}
    for r in vocabulary.made():
        if r.fact == "forms":
            continue
        try:
            statement, _, answer = vocabulary.render(lang, r).split("\n")
        except book.Missing:
            continue
        answers.setdefault(statement, set()).add(answer)
    # a word said to mean what another means: that other the language
    # knows, a word of its NSM or of a card it defines
    known = vocabulary.known(lang.code)
    t = lang.vocabulary.get("same", {})
    for r in vocabulary.synonyms(lang.code):
        said = {"word": r.word, "same": r.arg}
        answers.setdefault(vocabulary.capitalized(t["say"].format(**said)), set()).add(
            "< " + t["answer"].format(**said))
    found = [f"vocabulary: «{r.word}» means «{r.arg}», a word the language does not define"
             for r in vocabulary.synonyms(lang.code)
             if not all(w in known for w in r.arg.lower().split())]
    for r, text in vocabulary.records(lang):
        lines = text.split("\n")
        if r.fact == "forms":
            word = book.word_of(lang.code, r.sense)
            forms = {f.lower() for _, f in word.forms} | {word.word.lower()}
            asked = re.findall(r"[«“„] ?([^»”“]+?) ?[»”“]", lines[0])
            if len(lines) != 2 or not asked or asked[0].lower().removeprefix("to ") not in forms:
                found.append(f"vocabulary: a forms question that does not quote its word: «{text}»")
            elif text != vocabulary.render(lang, r):
                found.append(f"vocabulary: forms other than the language's data gives: «{text}»")
            continue
        if len(lines) != 3 or not lines[1].startswith("> ") or not lines[2].startswith("< "):
            found.append(f"vocabulary: not a statement, a question and an answer: «{text}»")
            continue
        statement, ask, answer = lines
        said = answers.get(statement, set())
        if len(said) != 1:
            found.append(f"vocabulary: a statement {len(said)} facts say: «{text}»")
        elif answer not in said:
            found.append(f"vocabulary: an answer the statement does not give: «{text}»")
        elif r.fact == "is" and answer[2:].rstrip(".").lower() not in ask.lower():
            found.append(f"vocabulary: a question that does not offer its answer: «{text}»")
        if r.fact == "is" and (r.arg not in vocabulary.lineage(r.sense)
                               or r.other in vocabulary.lineage(r.sense)
                               or r.arg in vocabulary.lineage(r.other)):
            found.append(f"vocabulary: a genus question both options of which can be true: «{text}»")
    return found


def spellings(lang: Language) -> list[str]:
    """Each spelling record against the word or the letters its question
    quotes, read as code points: what its operation gives of them, by the
    language's alphabets (`twins`: which letter looks like which), its
    marks (`plain`) and its places (`ordinals`), worked out here again."""
    table = lang.spelling
    pairs = table.get("twins", {})
    back = {v: k for k, v in pairs.items()}
    plain = table.get("plain", {})
    scripts = table["scripts"]
    numbers = {tuple(WORD.findall(say(lang, n).lower())): n
               for say in (spelling.counted, word_records.count) for n in range(1, 40)}
    yes, no = (lang.answers[k].rstrip(".") for k in ("yes", "no"))

    def alphabet(letter: str) -> str:
        return "own" if letter in pairs else "other" if letter in back else ""

    def place(line: str) -> int:
        """The place a line names by its ordinal word, from 1; 0 if none."""
        found = {i + 1 for words in table["ordinals"].values() for i, p in enumerate(words)
                 if re.search(rf"(?<![\w'’]){re.escape(p)}(?![\w'’])", line, re.I)}
        return found.pop() if len(found) == 1 else 0

    def says(line: str, alphabet: str) -> bool:
        """Whether a line names the alphabet, in any of its forms."""
        return any(re.search(rf"\b{re.escape(form)}\b", line, re.I)
                   for form in scripts[alphabet].values())

    found = []
    for r, text in records_of(spelling, lang):
        asked, said = text.split("\n")
        said = said[2:-1]                          # «< » and the stop
        quoted, told = QUOTED.findall(asked), QUOTED.findall(said)
        word = max(quoted, key=len) if quoted else ""
        op = r.op
        if op == "spell":
            right = said == "-".join(word)
        elif op == "join":
            spelt = LETTERS_SPELT.search(asked)
            right = bool(spelt) and said == spelt.group().replace("-", "")
        elif op in ("first", "last"):
            right = told == [word[0] if op == "first" else word[-1]]
        elif op == "nth":
            n = place(asked)
            right = 0 < n <= len(word) and place(said) == n and told == [word[n - 1]]
        elif op == "length":
            right = all(c.isalpha() for c in word) and _numbers(said, numbers) == [len(word)]
        elif op == "count":
            letter = min(quoted, key=len)
            right = (len(quoted) == 2 and len(letter) == 1
                     and _numbers(said, numbers) == [sum(c.lower() == letter for c in word)])
        elif op in ("upper", "lower", "capital"):
            right = said == (word.upper() if op == "upper" else word.lower() if op == "lower"
                             else word[:1].upper() + word[1:]) != word
        elif op == "strip":
            right = said == "".join(
                (plain[c.lower()][:1].upper() + plain[c.lower()][1:] if c.isupper() else plain[c])
                if c.lower() in plain
                else c for c in word) != word
        elif op == "twin":
            twin = pairs.get(word) or back.get(word, "")
            right = len(word) == 1 and told == [twin] and says(said, alphabet(twin))
        elif op == "ascii":
            at = next((i for i, c in enumerate(word) if ord(c) > 127), -1)
            right = (said == yes if at < 0 else
                     said.startswith(no) and told == [word[at]] and place(said) == at + 1)
        else:                                       # marked
            marks = list(dict.fromkeys(c for c in word if c.lower() in plain))
            right = told == marks if marks else not told and said == table["none"]
        if not right or "{" in text:
            found.append(f"spelling: «{text}»")
    return found


def symbolics(lang: Language) -> list[str]:
    """Each symbolic record against the data its questions print — the
    sequence, the expression, the n=/target=/ins=/value=/char=/k=/pos=
    it names, the moves of a walk told a move a turn — worked out again
    by `symbolic.read_question` and `compute`, in every format a kind
    writes its sequence (spaces, commas, dashes, arrows, packed,
    numbered), and for a kind in words its numbers read back from the
    language's words (core/number_words.py) and whether it asks for
    digits, or for digits first: each answer the text gives must be the one the text's own
    data gives, and a record is one line a turn."""
    found = []
    for r, text in records_of(symbolic, lang):
        lines = text.split("\n")
        asked = [line[2:] for line in lines if line.startswith("> ")]
        said = [line[2:] for line in lines if line.startswith("< ")]
        back = symbolic.read_question(r.kind, "\n".join(asked), lang) if asked else None
        expected = symbolic.compute(back) if back else None
        if not isinstance(expected, tuple):
            expected = (expected,)
        right = (back is not None and len(asked) + len(said) == len(lines)
                 and len(said) == len(asked) == len(expected)
                 and all(isinstance(e, (str, bool, symbolic.words.Said, symbolic.words.Via))
                         and s == f"{symbolic.answer_text(lang, e)}."
                         for s, e in zip(said, expected))
                 and "{" not in text)
        if not right:
            found.append(f"symbolic: «{text}»")
    return found


def _numbers(line: str, phrases: dict[tuple[str, ...], object]) -> list:
    """The numbers a line says, the longest phrase first: «тридцять
    один» is 31, not 30 and 1; «treinta y uno» too."""
    words, found, i = WORD.findall(line.lower()), [], 0
    longest = max(map(len, phrases))
    while i < len(words):
        for size in range(longest, 0, -1):
            if (n := phrases.get(tuple(words[i:i + size]))) is not None:
                found.append(n)
                i += size
                break
        else:
            i += 1
    return found


def talks(lang: Language, library: Library, seed: int) -> list[str]:
    """Every layout of every kind in turn: what each talk says must follow
    from who said what, and the cause be told in the first person."""
    rng = random.Random(seed)
    found = []
    kinds = list(talk.KINDS)
    for i in range(TALKS):
        layout = talk.LAYOUTS[i % len(talk.LAYOUTS)]
        said = talk.draw(library, rng, layout, kinds[i // len(talk.LAYOUTS) % len(kinds)])
        text = talk.render(roster.marked(lang), said, random.Random(rng.getrandbits(64)))
        found += _talk(lang, said, roster.plain(lang, text))
        found += typed_back(lang, f"talk ({said.layout}, {said.pattern})", text, f"talk/{i}")
        found += asked_each(f"talk ({said.layout}, {said.pattern})", text, said.questions)
    # a scene's feeling told as a short text (`cause`), never drawn with
    # a layout given: talks of feeling drawn as a release draws them
    told = 0
    while told < TALKS // len(talk.LAYOUTS):
        said = talk.draw(library, rng, kind="feeling")
        if said.layout == "cause":
            text = talk.render(roster.marked(lang), said, random.Random(rng.getrandbits(64)))
            found += _cause_told(lang, said, roster.plain(lang, text))
            told += 1
    return sorted(set(found))


def _cause_told(lang: Language, said: talk.Talk, text: str) -> list[str]:
    """A scene's feeling told as a short text: one cause and the feeling,
    each told, joined into one sentence or two; how one feels by a word
    the language has for it; why by that cause, «Чому?» only right after
    «how does X feel»; a yes-no of the cause as told."""
    where = f"talk (cause, {said.pattern})"
    lines = text.split("\n")
    found = [f"{where}: unfilled slot «{text}»"] if "{" in text or "}" in text else []
    cause, feeling = said.story[:-1], said.story[-1]
    if len(cause) != 1 or not feeling.pred.startswith("feel_") or lines[0].count(". ") > 1:
        found.append(f"{where}: not one cause and a feeling, briefly: «{lines[0]}»")
    named = {v for v in lang.answers.get("feelings", {}).values()
             for v in ([v] if isinstance(v, str) else v.values())}
    good = laws().polarity[feeling.pred]
    for before, q in zip([None, *said.questions], said.questions):
        if q.kind is Ask.FEEL:
            answer = lines[1 + 2 * said.questions.index(q) + 1][2:]
            if answer not in named | {lang.answers["good" if good else "bad"]}:
                found.append(f"{where}: a feeling the language has no word for: «{answer}»")
        if q.bare and (before is None or before.kind is not Ask.FEEL or q.kind is not Ask.WHY):
            found.append(f"{where}: a bare «why» not right after «how does X feel»")
        if q.kind is Ask.WHY and q.cause is not cause[-1]:
            found.append(f"{where}: «why» answered by something else than what was told")
        if q.kind is Ask.YESNO and q.yes != (q.about.pred == cause[-1].pred):
            found.append(f"{where}: a yes-no answer against what was told")
    if [q.kind for q in said.questions][:2] != [Ask.FEEL, Ask.WHY]:
        found.append(f"{where}: not how one feels, then why")
    return found


def _talk(lang: Language, said: talk.Talk, text: str) -> list[str]:
    where = f"talk ({said.layout}, {said.pattern})"
    found = [f"{where}: unfilled slot «{text}»"] if "{" in text or "}" in text else []
    speakers = [who.key for who, _ in said.turns]
    if any(a == b for a, b in zip(speakers, speakers[1:])):
        found.append(f"{where}: one speaker twice in a row")
    if said.kind == "group":
        return found + _group(lang, said, where) + _clock(said, text, where)
    told = [p for p in said.props if p.pred not in talk.ACTS]
    acts = {p.pred: p for p in said.props if p.pred in talk.ACTS}
    people = {e.name_index for p in told for e in p.args.values()
              if e.concept is Concept.PERSON}
    if said.kind == "feeling" and (said.friend.name_index in people
                                   or said.friend.name_index == said.speaker.name_index):
        found.append(f"{where}: the friend was in the scene")
    if said.kind == "apology" and (told[-1].arg("agent").key != said.speaker.key
                                   or told[-1].arg("recipient").key != said.friend.key):
        found.append(f"{where}: the one who says sorry is not the one who did the wrong")
    # «Петро не дав мені груші»: the teller says «я», never their own name;
    # nor the name of the one they speak to: «Я не дав тобі груші»
    if said.layout != "reported" and told:
        whose = [said.speaker, *([said.friend] if said.kind == "apology" else [])]
        names = {form for e in whose for key, form in lang.word(e).items() if key != "gender"}
        line = " ".join(talk._said(lang, said, said.speaker, told, random.Random(0)))
        if names & set(WORD.findall(line)):
            found.append(f"{where}: the teller named in their own words «{line}»")
    first = said.turns[0][1][0]
    for before, q in zip([None, *said.questions], said.questions):
        # «Чому?» alone asks of the one the question before it asked of
        if q.bare and (before is None or before.kind is not Ask.FEEL or q.kind is not Ask.WHY
                       or before.about.arg("experiencer") != q.about.arg("experiencer")):
            found.append(f"{where}: a bare «why» not right after «how does X feel» of the same one")
        if q.kind is Ask.GREETED and (first.pred != "hello" or q.entity != first.arg("agent")):
            found.append(f"{where}: «who said hello first» is not who did")
        if q.kind is Ask.FEEL and q.good != ("answer_good" in acts):
            found.append(f"{where}: «how does X feel» against what X said")
        if q.kind is Ask.WHO:           # who said sorry, who asked
            act = acts.get("apologize") or acts.get("please_give")
            if act is None or q.entity != act.arg("agent"):
                found.append(f"{where}: «who» answered by someone who did not say it")
        if q.kind is Ask.WHY and said.kind != "request" and q.cause is not told[-1]:
            found.append(f"{where}: «why» answered by something else than what was told")
        if q.kind is Ask.WHY and said.kind == "request" and q.cause.pred != (
                "give" if "agree_give" in acts else "not_want"):
            found.append(f"{where}: «why» against what was answered")
        if q.kind is Ask.YESNO:
            true = {"feeling": q.about.pred == (told[-1].pred if told else ""),
                    "apology": "forgive" in acts,
                    "request": (q.about.pred == "give") == ("agree_give" in acts)}[said.kind]
            if q.yes != true:
                found.append(f"{where}: a yes-no answer against what was told")
    return found + _clock(said, text, where)


def _clock(said: talk.Talk, text: str, where: str) -> list[str]:
    """A chat lasts a few minutes, in the part of the day it was."""
    if said.layout != "chat":
        return []
    first = said.turns[0][1][0]
    minutes = [int(h) * 60 + int(m) for h, m in re.findall(r"^\[(\d\d):(\d\d)\]", text, re.M)]
    low, high = talk.HOURS[first.day] if first.day else (0, 23)
    if (len(minutes) != len(said.turns) or minutes != sorted(minutes)
            or not low <= minutes[0] // 60 <= high or minutes[-1] // 60 > high + 1):
        return [f"{where}: a chat clock out of order or out of its time «{text}»"]
    return []


def _group(lang: Language, said: talk.Talk, where: str) -> list[str]:
    """A group talk replayed from its lines: each question's answer must
    be what the lines give."""
    found = []
    lines = [(who, p) for who, turn in said.turns for p in turn]
    kids = {who.key for who, _ in said.turns}

    def first(pred: str, **args: str):
        """The first line with this act (and these games), or None."""
        return next(((who, p) for who, p in lines if p.pred == pred and all(
            p.args[role].object == game for role, game in args.items())), None)

    def key(found) -> str:
        return found[0].key if found else ""

    # «У що будемо грати?» may come first, from another child, and only first
    asked = [i for i, (_, p) in enumerate(lines) if p.pred == "what_play"]
    opened = lines[len(asked)][1]
    if (opened.pred != "lets_play" or asked not in ([], [0])
            or asked and lines[0][0].key == lines[1][0].key):
        found.append(f"{where}: a group talk that does not open with a game")
        return found
    g = opened.args["game"].object
    against = first("not_want_play", game=g)
    h = next((p.args["game"].object for who, p in lines
              if p.pred == "rather" and against and who.key == against[0].key), "")
    both = first("first_then", game=g, game2=h) if h else None
    gave_in, left = first("give_in", game=g), first("go_home")
    alone = first("look_alone")
    invited = first("come_play")
    played = {g, h} if both else {g}
    stayed = kids - ({left[0].key} if left else set())
    # «Тоді я йду додому»: the last word; one who left says nothing more
    if left and said.turns[-1][0].key != left[0].key:
        found.append(f"{where}: a child speaks after going home")
    if left and gave_in:
        found.append(f"{where}: one both gave in and went home")
    # the opening: the children who came out together, not the one alone
    together = {k.key for k in said.people}
    expected = kids - ({alone[1].arg("other").key} if alone else set())
    if together != expected:
        found.append(f"{where}: the opening names other children than played together")
    for who, p in lines:
        # «з нами»: the group one calls into is one's own (`group0`…)
        if any(e.key == who.key for role, e in p.args.items()
               if role != "agent" and not role.startswith("group")):
            found.append(f"{where}: a child speaks to or about themself ({p.pred})")
        if {e.key for e in p.args.values() if e.concept is Concept.PERSON} - kids:
            found.append(f"{where}: a line about a child who is not in the talk")
    # «Петре, ходи…» said by Петро would be a child naming themself
    for who, turn in said.turns:
        line = " ".join(talk._said(lang, said, who, turn, random.Random(0)))
        names = {form for k, form in lang.word(who).items() if k != "gender"}
        if names & set(WORD.findall(line)):
            found.append(f"{where}: a child says their own name «{line}»")
    who_did = {
        "propose_game": (key(first("lets_play")), g),
        "agree_first": (key(first("agree")), ""),
        "not_want_game": (key(against), g),
        "also_want_game": (key(first("me_too", game=h)) if h else "", h),
        "propose_both": (key(both), ""),
        "be_alone": (alone[1].arg("other").key if alone else "", ""),
        "invite_play": (key(invited), ""),
    }
    for q in said.questions:
        about = q.about
        group = {e.key for role, e in about.args.items() if role.startswith("group")}
        game = about.args["game"].object if "game" in about.args else ""
        if q.kind is Ask.WHO:
            right, of = who_did.get(about.pred, ("", ""))
            if not right or q.entity.key != right or (of and game != of):
                found.append(f"{where}: «who» ({about.pred}) answered by another child")
        elif q.kind is Ask.WHY:
            # she changed her mind as all the others wanted her game;
            # he went home as nobody else wanted his
            did = {"change_mind": gave_in, "go_home": left}.get(about.pred)
            cause, why = q.cause, {"change_mind": ("others_want", g),
                                   "go_home": ("others_not_want", h)}.get(about.pred)
            others = {e.key for role, e in cause.args.items() if role.startswith("group")}
            if (not did or about.arg("agent").key != did[0].key or why is None
                    or (cause.pred, cause.args["game"].object) != why
                    or others != kids - {did[0].key}):
                found.append(f"{where}: «why» ({about.pred}) against the talk")
        elif q.kind is Ask.YESNO:
            if about.pred == "all_played":
                true = group == kids and game in played and stayed == kids
            elif about.pred == "played":
                true = game in played
                if group != stayed:
                    found.append(f"{where}: «did they play» about other children than stayed")
            else:
                found.append(f"{where}: an unknown yes-no question {about.pred}")
                continue
            if q.yes != true:
                found.append(f"{where}: a yes-no answer against the talk ({about.pred})")
        else:
            found.append(f"{where}: a question the replay does not know ({q.kind})")
    return found


def _leaves(table) -> list[str]:
    """Every form of a numeral: by case, by gender, or just one."""
    if isinstance(table, dict):
        return [form for value in table.values() for form in _leaves(value)]
    return [table]


def drawn(library: Library, name: str, seed: int) -> tuple[list[str], list]:
    """What does not depend on the language: the scenario's own findings,
    and SAMPLES scenes with the findings of their replays. No check
    changes a scene, so one draw serves every language (`check`)."""
    scenario = library.scenarios[name]
    found = (dead_steps(scenario, library.actions) + dead_facts(scenario, library.actions)
             + goal_plots(scenario, library))
    if any(problem.startswith("goal:") for problem in found):
        return found, []                # a sample would stop at the same start
    rng = random.Random(seed)
    scenes = [generate(library, rng, name) for _ in range(SAMPLES)]
    for scene in scenes:
        found += (repeats(scene) + family(scene)
                  + counts(scene, library.actions, library) + names(scene, library.actions)
                  + spaces(scene, library.actions) + knowledge(scene)
                  + times(scene, library.actions) + needs(scene, library.actions))
    return found, scenes


def check(lang: Language, library: Library, name: str, seed: int,
          shared: dict | None = None) -> list[str]:
    """Every finding of a scenario in a language. `shared` — a dict
    that keeps `drawn` by scenario, for a caller that checks every
    language with one seed: the scenes are drawn once, not per language."""
    if shared is None:
        found, scenes = drawn(library, name, seed)
    else:
        if name not in shared:
            shared[name] = drawn(library, name, seed)
        found, scenes = shared[name]
    found = list(found)
    for scene in scenes:
        # rendering is the costly part, and without a `rng` it is the same
        # every time: once for all the checks that read the text
        told = roster.marked(lang).render(scene)
        text = roster.plain(lang, told.split("\n> ", 1)[0])
        found += (traits(lang, scene, library, text)
                  + kinds(lang, scene, library, text)
                  + early_pronouns(lang, scene, text)
                  + thin_text(lang, scene, text) + broken_slots(lang, scene, text)
                  + layouts(lang, scene)
                  + typed_back(lang, f"{name}", told, repr(scene.props))
                  + asked_each(name, told, scene.questions))
    return sorted(set(found))


def asked_each(where: str, told: str, questions) -> list[str]:
    """A story or a talk told plain asks each of its questions once, in
    their order: so the tellings of one scene in two languages ask the
    same questions one by one, and a record asked in two languages
    (`translate.crossed`) answers each question with the other
    telling's answer to it."""
    n = len(forms.pairs(told))
    return [] if n == len(questions) else [f"{where}: told, it asks {n} of its {len(questions)} questions"]


def typed_back(lang: Language, where: str, told: str, key: str) -> list[str]:
    """A story's or a talk's questions typed (core/typos.py), each read
    back as the question written: the same line in lower case with no
    final mark, or one that differs from it by one slip in one frame
    word, and no other question of the record; the rest as written.
    `told` — the marked text as written."""
    marked = roster.marked(lang)
    written = roster.plain(lang, typos.typed(marked, told, key, always=True, slips=False)).split("\n")
    said = roster.plain(lang, typos.typed(marked, told, key, always=True)).split("\n")
    reader = typos.Reader([line[2:] for line in written if line.startswith("> ")], typos.asked(lang.code))
    found = []
    if len(said) != len(written):
        return [f"{where}: typed questions change the lines"]
    for a, b in zip(written, said):
        if a.startswith("> ") and reader.read(b[2:]) != a[2:]:
            found.append(f"{where}: a typed question not read back as written: «{b}» for «{a}»")
        elif not a.startswith("> ") and a != b:
            found.append(f"{where}: a line not a question changed when typed: «{b}»")
    return found


def instructions(lang: Language, seed: int) -> list[str]:
    """Read fresh training questions alongside the released form records.
    Exercise both sides of the pair split before training filters out probes.
    """
    errors = []
    for testing in (False, True):
        stream = choices.cases([lang], seed, testing=testing, accept=lambda *_: True)
        for _, task, prompt, answer in itertools.islice(stream, 64):
            try:
                wanted = choices.read_answer(lang, prompt)
            except ValueError as exc:
                errors.append(f"{task}: {exc}: «{prompt}»")
            else:
                if answer != wanted:
                    errors.append(f"{task}: «{prompt}» gives «{wanted}», got «{answer}»")
    return errors


def chatted(lang: Language, kind: str) -> list[str]:
    """Read a chat record (core/chatfacts.py) back: its facts among every
    fact the grammar can say, its instruction or system wording among
    every one there is, each question among every one it can ask; check
    the text is what the grammar says of what was read — which for the
    answers means recomputing them from the facts — and, for `followup`
    and a one-word `form`, that the person named is the one person the
    facts allow, asked of next by their own pronoun."""
    module = {"unknown": unknown_records, "followup": followup_records,
              "form": form_records, "hello": hello_records}[kind]
    everyone = logic.Record("", False, tuple(range(len(lang.names))), (), ())
    facts_by_sentence, logic_asks, plain_asks = {}, {}, {}
    said_too = chatfacts.ChatRecord(kind, everyone.people, ())
    # every predicate in each of its forms (core/logic.py `words`): a
    # question's form is read with it, a fact's with the fact
    forms = {p: range(logic.count(lang, p)) for p in logic.PREDICATES}
    for p in logic.PREDICATES:
        for k in forms[p]:
            for i in everyone.people:
                for yes in (True, False):
                    f = logic.Fact(i, p, yes, k)
                    facts_by_sentence.setdefault(lang.fill(logic.fact(lang, everyone, f)), f)
                    if "too" in lang.followup:          # «Оксана теж має собаку.»
                        facts_by_sentence.setdefault(lang.fill(chatfacts.too(lang, said_too, f)), f)
                logic_asks.setdefault(logic.ask(lang, everyone, logic.Question(i, p, form=k)), (i, p, k))
                if "yesno" in lang.followup:            # «Іван має собаку?»
                    plain_asks.setdefault(lang.fill(lang.followup["yesno"].format(
                        name=chatfacts.name_of(lang, i), p=logic.words(lang, p, k))), (i, p, k))
    who_asked: dict[str, tuple[str, int, int]] = {}
    for p in logic.PREDICATES:
        for k in forms[p]:
            for j, (asked, _) in enumerate(chatfacts.who_wordings(lang, p, k)):
                who_asked.setdefault(lang.fill(asked), (p, j, k))

    def who_answer(pred: str, j: int, k: int, line: str) -> int | None:
        """The person a who-question's answer names, in that wording's form."""
        _, answer = chatfacts.who_wordings(lang, pred, k)[j]
        return next((i for i, e in enumerate(lang.names)
                     if line == "< " + lang.fill(answer.format(name=e["name"], gen=e.get("gen", e["name"])))), None)

    def paired_read(sentence: str):
        """Two people's facts of one predicate in one sentence («Іван і
        Оксана мають собаку», «Іван має собаку, а Оксана ні»): each pair
        of the names in it, each predicate and sign, said again."""
        if "both" not in lang.followup:
            return None
        named = [i for i, e in enumerate(lang.names) if i < chatfacts.PEOPLE
                 and re.search(rf"(?<!\w){re.escape(e['name'])}(?!\w)", sentence)]
        for i, j in itertools.permutations(named, 2):
            pair = chatfacts.ChatRecord("", (i, j), ())
            for p in logic.PREDICATES:
                for k in forms[p]:
                    for a, b in itertools.product((True, False), repeat=2):
                        first, second = logic.Fact(0, p, a, k), logic.Fact(1, p, b, k)
                        if any(lang.fill(chatfacts.paired(lang, pair, first, second, n)) == sentence
                               for n in range(2)):
                            return [logic.Fact(i, p, a, k), logic.Fact(j, p, b, k)]
        return None
    wordings = {lang.fill(text): (section, n) for section, variants in lang.chat.items()
                for n, text in enumerate(variants)}
    instructions = {lang.fill(lang.form[k]): k for k in chatfacts.FORMS}
    where_by = {}
    for i, entry in enumerate(lang.names):
        for n, where in enumerate(chatfacts.variant_list(lang.unknown["where"])):
            where_by.setdefault(lang.fill(where.format(name=entry["name"], gen=entry.get("gen", entry["name"]))),
                                (i, n))
    name_of = {}
    for i, entry in enumerate(lang.names):
        name_of.setdefault(entry["name"], i)

    g = lang.followup
    and_by = {chatfacts.and_asked(lang, i, n): (i, n)
              for i in range(len(lang.names)) for n in range(2)} if "and" in g else {}
    else_by = {lang.fill(chatfacts.variant(g["else"], n)): n for n in range(2)} if "else" in g else {}
    correct_by = {chatfacts.corrected(lang, i, n): (i, n)
                  for i in range(len(lang.names)) for n in range(len(chatfacts.variant_list(g["correct"])))
                  } if "correct" in g else {}

    # `hello`: every opening the grammar can say, every reply to it, and
    # every closer with each reply it may get
    h = lang.hello

    def hello_said(**opened) -> list[str]:
        return chatfacts.hello_lines(lang, chatfacts.ChatRecord("hello", (), (), **opened))

    def count(key: str) -> int:
        found = h.get(key, [])
        return 1 if isinstance(found, str) else len(found)

    greetings = [-1, *range(count("greetings"))]
    openings = {hello_said(greeting=gi, opener=op, wording=w, typed=t)[0]: (gi, op, w, t)
                for gi in greetings for op in chatfacts.OPENERS for t in (False, True)
                for w in range(count(op) if op else 1) if gi >= 0 or op} if h else {}
    replies = {(gi, op, hello_said(greeting=gi, opener=op, reply=(d, a))[1]): (d, a)
               for gi in greetings for op in chatfacts.OPENERS if gi >= 0 or op
               for d in range(max(count(key) for key in chatfacts.REPLIES))
               for a in range(count("asks"))} if h else {}
    closings = {tuple(chatfacts.closing_lines(lang, chatfacts.ChatRecord(
                    "hello", (), (), closer=c, closing=(n, m)))): (c, (n, m))
                for c in chatfacts.CLOSERS for n in range(count(c))
                for m in range(count(chatfacts.CLOSINGS[c]) if c != "bye" else 1)} if h else {}

    def who_by(template: str | list[str]) -> dict[str, tuple[str, int, int]]:
        found: dict[str, tuple[str, int, int]] = {}
        for p in logic.PREDICATES:
            for k in forms[p]:
                for n, t in enumerate(chatfacts.variant_list(template)):
                    found.setdefault(lang.fill(t.format(p=logic.words(lang, p, k)["sg"])), (p, n, k))
        return found

    pronoun_asks = {}
    for pronoun in sorted(set(lang.pronouns["subj"].values())):
        for p in logic.PREDICATES:
            for k in forms[p]:
                pronoun_asks.setdefault(lang.fill(logic.asked_of(lang, p, k, {"name": pronoun})),
                                        (p, pronoun, k))
    true_asks = {}
    for i in range(len(lang.names)):
        for p in logic.PREDICATES:
            for k in forms[p]:
                true_asks.setdefault(lang.fill(lang.form["true_ask"].format(
                    name=chatfacts.name_of(lang, i), p=logic.words(lang, p, k)["sg"])), (i, p, k))

    def same(read: chatfacts.ChatRecord, text: str) -> bool:
        """Whether the record read back says exactly the text, in some form
        of its questions' predicates and, for `unknown`, some answer."""
        answers = range(len(chatfacts.answers_of(lang, read))) if read.kind == "unknown" else (0,)
        if any(chatfacts.render(lang, replace(read, asks=n, answer=a)) == text
               for n in range(12) for a in answers):
            return True
        # a who-question in the predicate's own wording reads the same in
        # every form, so the wording read may not be the one drawn
        if not read.pred or not ("who" in (read.asking, read.form) or read.pred2):
            return False
        return any(chatfacts.render(lang, replace(read, asks=n, answer=a, phrasing=j)) == text
                   for j in range(len(chatfacts.who_wordings(lang, read.pred)))
                   for n in range(12) for a in answers)

    def said_of_one(facts) -> str:
        return lang.fill(" ".join(logic.facts_said(lang, everyone, facts)))

    # a typed first question, in lower case with no final mark and maybe
    # one slip in a frame word (core/typos.py), is read back as written
    if kind == "hello":
        firsts = {k[2:]: k[2:] for k in openings}
    else:
        written = [*logic_asks, *plain_asks, *who_asked, *where_by, *true_asks,
                   *(who_by(lang.followup["who"]) if "who" in lang.followup else {}),
                   *(who_by(lang.form["who"]) if "who" in lang.form else {})]
        firsts = {casual(w): w for w in written} | {w: w for w in written}
    reader = typos.Reader(firsts, chatfacts.frame(lang.code, kind))

    def untyped(text: str) -> str:
        lines = text.split("\n")
        at = next((n for n, line in enumerate(lines) if line.startswith("> ")), None)
        if at is None:
            return text
        clean = reader.read(lines[at][2:]) or reader.read(lines[at][2:].lower())
        if clean is not None:
            lines[at] = "> " + firsts[clean]
        return "\n".join(lines)

    found = []
    for _, text in records_of(module, lang):
        text = untyped(text)
        lines, at, system, form = text.split("\n"), 0, ("", -1), ""
        if kind == "form":
            form = instructions.get(lines[0], "")
            if not form:
                found.append(f"form: no instruction opens it: «{text}»")
                continue
            at = 1
        elif kind == "hello":
            # the closer last, if any: «Дякую!» — «Будь ласка!», a goodbye
            # with the same words back
            closed = closings.get(tuple(lines[-2:])) if len(lines) >= 2 else None
            body = lines[:-2] if closed else lines
            hello = dict(closer=closed[0], closing=closed[1]) if closed else {}
            # «Привіт! Як справи?» — «Привіт! Я відповідаю…»: the same
            # greeting back where greeted, what it does, an invitation
            if body:
                opened = openings.get(body[0])
                reply = replies.get((opened[0], opened[1], body[1])) if opened and len(body) > 1 else None
                if opened is None or reply is None:
                    found.append(f"hello: an opening or a reply the grammar does not say: «{text}»")
                    continue
                hello |= dict(greeting=opened[0], opener=opened[1], wording=opened[2], reply=reply,
                              typed=opened[3])
            if len(body) <= 2:
                if not hello or chatfacts.render(lang, chatfacts.ChatRecord(kind, (), (), **hello)) != text:
                    found.append(f"hello: not what the grammar says: «{text}»")
                continue
            lines, at = body, 2                # the facts and the question, before the closer
        elif lines[0] in wordings:
            system, at = wordings[lines[0]], 1
        if kind == "unknown" and lines[at:at + 1] and lines[at].startswith("> "):
            # no text at all: of someone, or who does something, nothing
            # is said, so the answer can only be «невідомо»
            asked = lines[at][2:]
            got = ([chatfacts.ChatRecord(kind, (), (), absent=i, system=system, asking="where", wording=n)
                    for t, (i, n) in where_by.items() if t == asked]
                   + ([chatfacts.ChatRecord(kind, (), (), absent=logic_asks[asked][0], system=system,
                                            pred=logic_asks[asked][1], asking="yesno")]
                      if asked in logic_asks else [])
                   + [chatfacts.ChatRecord(kind, (), (), absent=0, system=system, pred=p, asking="who",
                                           phrasing=n)
                      for t, (p, n, _) in who_by(lang.followup["who"]).items() if t == asked])
            # the answer is one of the grammar's for what is not known
            if len(lines) != at + 2 or not got or not same(got[0], text):
                found.append(f"unknown: no text, but not asked or not «unknown»: «{text}»")
            continue
        if len(lines) < at + 3:
            found.append(f"{kind}: too short to read: «{text}»")
            continue
        told = [f for s in re.split(r"(?<=\.) ", lines[at])
                for f in together.read(s, facts_by_sentence, said_of_one, lambda f: f.who)
                or paired_read(s) or [None]]
        people = tuple(dict.fromkeys(f.who for f in told if f)) if None not in told else ()
        if None in told or len(people) not in ((2, 3) if kind == "followup" else (2,)):
            found.append(f"{kind}: not what the grammar says: «{text}»")
            continue
        facts = tuple(replace(f, who=people.index(f.who)) for f in told)
        qa = lines[at + 1:]

        def fact(who: int, pred: str):
            return next((f for f in facts if f.who == who and f.pred == pred), None)

        def named(line: str) -> int | None:
            return name_of.get(line[2:].removesuffix(".")) if line.startswith("< ") else None

        def alone(asked: int, pred: str) -> bool:
            return (fact(asked, pred) is not None and fact(asked, pred).yes
                    and fact(1 - asked, pred) is not None and not fact(1 - asked, pred).yes)

        read = None
        if kind == "hello":
            # the user's facts and question after the greeting: who alone
            # has it, or a yes-no of a person
            asked_who = who_asked.get(qa[0][2:]) if len(qa) == 2 else None
            plain = len(qa) == 2 and qa[0][2:] in plain_asks
            asked_yesno = (logic_asks.get(qa[0][2:]) or plain_asks.get(qa[0][2:])) if len(qa) == 2 else None
            whom = who_answer(*asked_who, qa[1]) if asked_who else None
            if asked_who is not None and whom in people and alone(people.index(whom), asked_who[0]):
                read = chatfacts.ChatRecord(kind, people, facts, people.index(whom), pred=asked_who[0],
                                             asking="who", phrasing=asked_who[1], asks=asked_who[2],
                                             **hello)
            elif asked_yesno is not None and asked_yesno[0] in people and fact(
                    people.index(asked_yesno[0]), asked_yesno[1]) is not None:
                read = chatfacts.ChatRecord(kind, people, facts, people.index(asked_yesno[0]),
                                             pred=asked_yesno[1], asking="yesno", plain=plain, **hello)
            else:
                found.append(f"hello: a question the facts do not answer: «{text}»")
                continue
        elif kind == "unknown":
            # where someone lives, which no fact says (and of one of them,
            # not one who lives by the sea); a yes-no of what is not said
            # of that person; who does what is said of no one
            asked = qa[0][2:] if qa[0].startswith("> ") and len(qa) == 2 else None
            where, yesno = where_by.get(asked), logic_asks.get(asked)
            who = who_by(lang.followup["who"]).get(asked)
            if where is not None and (where[0] not in people
                                      or not (fact(people.index(where[0]), "town") or logic.Fact(0, "", False)).yes):
                i = where[0]
                read = chatfacts.ChatRecord(kind, people, facts, people.index(i) if i in people else 0,
                                             absent=-1 if i in people else i, system=system,
                                             asking="where", wording=where[1])
            elif yesno is not None and yesno[0] in people and fact(people.index(yesno[0]), yesno[1]) is None:
                read = chatfacts.ChatRecord(kind, people, facts, people.index(yesno[0]), system=system,
                                             pred=yesno[1], asking="yesno")
            elif who is not None and all(fact(x, who[0]) is None for x in range(len(people))):
                read = chatfacts.ChatRecord(kind, people, facts, 0, system=system, pred=who[0],
                                             asking="who", phrasing=who[1])
            else:
                found.append(f"unknown: not asked what no sentence answers: «{text}»")
                continue
        elif kind == "followup" and (qa[0][2:] in logic_asks or qa[0][2:] in plain_asks) and len(qa) in (4, 6):
            # «Чи має Іван собаку? — Так. — А Мар'ям?» or «— А хто ще?»
            plain = qa[0][2:] in plain_asks
            i, pred, _ = logic_asks.get(qa[0][2:]) or plain_asks[qa[0][2:]]
            then = qa[2][2:] if qa[2].startswith("> ") else ""
            if i not in people or (then not in and_by and then not in else_by and then not in correct_by):
                found.append(f"followup: not what the grammar says: «{text}»")
                continue
            asked = people.index(i)
            if then in and_by or then in correct_by:
                # «А Мар'ям?», or the user correcting whom they asked of:
                # «Ні, я про Мар'ям.» — the same question of the other one
                shape = "and" if then in and_by else "correct"
                other, n = and_by[then] if then in and_by else correct_by[then]
                if other not in people or other == i or len(qa) != 4 or len(people) != 2:
                    found.append(f"followup: «{shape}» not of the other one: «{text}»")
                    continue
                read = chatfacts.ChatRecord(kind, people, facts, asked, pred=pred, system=system,
                                             shape=shape, other=people.index(other), wording=n, plain=plain)
            else:
                read = chatfacts.ChatRecord(kind, people, facts, asked, pred=pred, system=system,
                                             shape="else", again=len(qa) == 6, wording=else_by[then],
                                             plain=plain)
                # who else is known only where it is said of everyone, and
                # is one name or nobody; «А ще?» only after a name
                if (len(people) != 3 or any(fact(k, pred) is None for k in range(3))
                        or fact(asked, pred).yes is not True or len(chatfacts.also(read)) > 1
                        or (read.again and not chatfacts.also(read))):
                    found.append(f"followup: «who else» the facts do not answer: «{text}»")
                    continue
        elif kind == "followup" and len(qa) == 6 and len(people) == 2:
            # «Хто має собаку? — Іван. — Чи співає Мар'ям у хорі? — Так. —
            # Чи ходить він до музичної школи?»: the pronoun is the first
            # answer's, two turns back, and not the other one's
            asked_who = who_asked.get(qa[0][2:]) if qa[0].startswith("> ") else None
            name_at = who_answer(*asked_who, qa[1]) if asked_who else None
            between = (logic_asks.get(qa[2][2:]) or plain_asks.get(qa[2][2:])) if qa[2].startswith("> ") else None
            got = pronoun_asks.get(qa[4][2:]) if qa[4].startswith("> ") else None
            if asked_who is None or name_at not in people or between is None or got is None \
                    or between[0] not in people or between[0] == name_at:
                found.append(f"followup: not what the grammar says: «{text}»")
                continue
            asked, other = people.index(name_at), people.index(between[0])
            pred2, pronoun, _ = got
            own = lang.pronouns["subj"][lang.names[name_at]["gender"]]
            theirs = lang.pronouns["subj"][lang.names[between[0]]["gender"]]
            if not alone(asked, asked_who[0]) or fact(asked, pred2) is None or fact(other, between[1]) is None \
                    or pronoun != own or pronoun == theirs:
                found.append(f"followup: the pronoun does not reach the first answer alone: «{text}»")
                continue
            read = chatfacts.ChatRecord(kind, people, facts, asked, pred=asked_who[0], pred2=pred2, system=system,
                                         phrasing=asked_who[1], shape="back", other=other, between=between[1],
                                         plain=qa[2][2:] in plain_asks)
        elif kind == "followup":
            asked_who = who_asked.get(qa[0][2:]) if qa[0].startswith("> ") and len(qa) == 4 and len(people) == 2 else None
            pred = asked_who[0] if asked_who else None
            name_at = who_answer(*asked_who, qa[1]) if asked_who else None
            got = pronoun_asks.get(qa[2][2:]) if name_at is not None and qa[2].startswith("> ") else None
            if pred is None or name_at is None or name_at not in people or got is None:
                found.append(f"followup: not what the grammar says: «{text}»")
                continue
            asked = people.index(name_at)
            pred2, pronoun, _ = got
            own = lang.pronouns["subj"][lang.names[name_at]["gender"]]
            if not alone(asked, pred) or fact(asked, pred2) is None or pronoun != own:
                found.append(f"followup: the pronoun does not follow the answer: «{text}»")
                continue
            read = chatfacts.ChatRecord(kind, people, facts, asked, pred=pred, pred2=pred2, system=system,
                                         phrasing=asked_who[1])
        elif form == "one_word":
            pred = (who_by(lang.form["who"]).get(qa[0][2:]) or ("", 0, 0))[0] if qa[0].startswith("> ") and len(qa) == 2 else None
            pred = pred or None
            name_at = named(qa[1]) if pred else None
            if pred is None or name_at is None or name_at not in people:
                found.append(f"form: not what the grammar says: «{text}»")
                continue
            asked = people.index(name_at)
            if not alone(asked, pred):
                found.append(f"form: one word, but more than one could be meant: «{text}»")
                continue
            read = chatfacts.ChatRecord(kind, people, facts, asked, pred=pred, form=form)
        elif form == "full_sentence":
            got = logic_asks.get(qa[0][2:]) if qa[0].startswith("> ") and len(qa) == 2 else None
            if got is None or got[0] not in people or fact(people.index(got[0]), got[1]) is None:
                found.append(f"form: not what the grammar says: «{text}»")
                continue
            read = chatfacts.ChatRecord(kind, people, facts, people.index(got[0]), pred=got[1], form=form)
        else:                              # yes_no
            got = true_asks.get(qa[0][2:]) if qa[0].startswith("> ") and len(qa) == 2 else None
            if got is None or got[0] not in people or fact(people.index(got[0]), got[1]) is None:
                found.append(f"form: not what the grammar says: «{text}»")
                continue
            read = chatfacts.ChatRecord(kind, people, facts, people.index(got[0]), pred=got[1], form=form)
        if read is not None and not same(read, text):
            found.append(f"{kind}: not what the grammar says: «{text}»")
        if "{" in text:
            found.append(f"{kind}: «{text}»")
    return found


def abouts(lang: Language) -> list[str]:
    """Read each record of what it knows (core/about.py) back by its two
    lines. The question is found among every one the grammar can ask of
    every card and country, written and typed, or among the ways to ask
    for a fact. A card's reply is its explication as the definitions say
    it, then the one sentence the worlds give of its thing, if any, two
    to four sentences in all; a country's, its continent, capital and
    language as the geography world has them; a fact's, one sentence of
    a fact the worlds hold. A «why» asked bare is found among every one
    the explanations and the science records answer, and answered as
    they answer it; one no world answers must get «I don't know», and
    must be none of those."""
    A, g = about_records, lang.about
    both = (False, True)
    asked: dict[str, tuple[str, str]] = {}
    for kind, keys in (("card", A.cards()), ("country", tuple(geography.CAPITAL))):
        for key in keys:
            form = A.about_form(lang, A.Record(kind, key))
            for frame in A.variant_list(g["ask"]):
                for typed in both:
                    asked.setdefault(A.written(lang, frame.format(about=form), typed), (kind, key))
    for_fact = {A.written(lang, f, typed) for f in A.variant_list(g["fact"]) for typed in both}
    facts = {A.fact(lang, key, k) for key in A.facts() for k in range(geography.FORMS // 10)}
    because = {A.written(lang, A.why(lang, key)[0], typed): A.told(lang, A.why(lang, key)[1])
               for key in A.whys() for typed in both}
    unknown = {A.written(lang, q, typed) for q in A.variant_list(g["why_unknown"]) for typed in both}
    dont_know = set(A.variant_list(lang.known["dont_know"]))
    # a typed question may have one slip in a frame word (core/typos.py)
    reader = typos.Reader([*asked, *for_fact, *because, *unknown], A.frame(lang.code))
    entries = {e.id: e for e in meaning.entries(lang.code) if e.index == 0}
    found = [f"about: «{q}» is answered, but asked as one no world answers" for q in unknown & set(because)]
    for r, text in records_of(A, lang):
        lines = text.split("\n")
        if len(lines) != 2 or not lines[0].startswith("> ") or not lines[1].startswith("< ") or "{" in text:
            found.append(f"about: «{text}»")
            continue
        q, said = lines[0][2:], lines[1][2:]
        q = reader.read(q) or q
        if q in because:
            if said != because[q]:
                found.append(f"about: «{q}» answered «{said}», the worlds give «{because[q]}»")
            continue
        if q in unknown:
            if said not in dont_know:
                found.append(f"about: «{q}» no world answers, but it is answered «{said}»")
            continue
        if q in for_fact:
            if said not in facts:
                found.append(f"about: «{said}» is no fact the worlds hold")
            continue
        if q not in asked:
            found.append(f"about: a question the grammar does not ask: «{q}»")
            continue
        kind, key = asked[q]
        if kind == "country":
            expected = next((c for c in (A.country(lang, key, k) for k in range(geography.FORMS // 10))
                             if c == said), A.country(lang, key))
        else:
            expected = " ".join([meaning.sentences(lang, entries[key].lines), *A.world_of(lang, key)])
            if not A.LINES[0] <= len(A.split(said)) <= A.LINES[1]:
                found.append(f"about: «{said}» is not two to four sentences")
        if said != expected:
            found.append(f"about: «{q}» answered «{said}», the card and the worlds give «{expected}»")
    return found


def knowing(lang: Language) -> list[str]:
    """Read each record with no text (core/known.py) back by its lines
    alone, and answer every question again from the world of the
    geography records. A question asked outright is found among every
    one the grammar can ask of every place, written and typed: a
    capital, the country of a capital, a capital's continent, language
    and river. A fact offered for a yes or no is found among every
    value the grammar can offer of every place, and is answered yes if
    the world holds it, else no and the world's value. A follow-up asks
    the same fact of another place by its name alone, and may then ask
    the continent, the language or whose capital that place is. A
    country the world does not hold, and «now», must be answered «I
    don't know», and never a country the world does hold."""
    K = known_records
    world = {"capital": lambda k: geography.CAPITAL[k], "capital_of": lambda k: k,
             "continent": lambda k: geography.CONTINENT[K.country_of(k)],
             "language": lambda k: geography.LANGUAGE[K.country_of(k)],
             "river": lambda k: K.river_of(k)}
    both = (False, True)
    asked: dict[str, tuple[str, str]] = {}
    for rel in K.FACTS:
        for key in K.keys(rel):
            for n in range(len(K.variant_list(lang.known[rel]))):
                for typed in both:
                    asked.setdefault(K.written(lang, K.asked(lang, rel, key, n), typed), (rel, key))
    for kind, keys, wordings in (("elsewhere", K.ELSEWHERE, K.WORDINGS), ("now", K.NOW, K.WORDINGS)):
        for key in keys:
            for n in range(wordings):
                for typed in both:
                    asked.setdefault(K.question(lang, K.Record(kind, key, n, typed)), (kind, key))
    offered: dict[str, tuple[str, str, str]] = {}
    for rel in K.CHECKS:
        values = sorted(set(map(world[rel], K.keys(rel))))
        for key in K.keys(rel):
            for other in values:
                for n in range(len(K.variant_list(lang.known["check"][rel]))):
                    for typed in both:
                        offered.setdefault(K.written(lang, K.offered(lang, rel, key, other, n), typed),
                                           (rel, key, other))
    elided = {(rel, K.written(lang, K.elided(lang, rel, key), typed)): key
              for rel in K.FACTS for key in K.keys(rel) for typed in both}
    then = {K.written(lang, t, typed): rel for rel in {r for rs in K.THEN.values() for r in rs}
            for t in K.variant_list(lang.known["then"][rel]) for typed in both}
    dont_know = set(K.variant_list(lang.known["dont_know"]))
    yes = lang.answers["yes"]
    found = [f"known: «{c}» is elsewhere, but the world has it"
             for c in K.ELSEWHERE if c in geography.CAPITAL]
    # a typed first question may have one slip in a frame word (core/typos.py)
    reader = typos.Reader([*asked, *offered], K.frame(lang.code))
    for r, text in records_of(K, lang):
        lines = text.split("\n")
        pairs = list(zip(lines[::2], lines[1::2]))
        if (len(lines) % 2 or len(pairs) > 3 or "{" in text
                or not all(q.startswith("> ") and a.startswith("< ") for q, a in pairs)):
            found.append(f"known: not questions and answers: «{text}»")
            continue
        q, said = pairs[0][0], [a[2:] for _, a in pairs]
        q = "> " + (reader.read(q[2:]) or q[2:])
        if len(pairs) == 1 and q[2:] in offered:
            rel, key, other = offered[q[2:]]
            right = world[rel](key)
            if (said[0] == yes) != (other == right) or said[0] != K.checked(lang, rel, key, other):
                found.append(f"known: an answer the world does not give: «{text}»")
            continue
        rel, key = asked.get(q[2:], ("", ""))
        if not rel or (len(pairs) > 1 and rel not in K.FACTS):
            found.append(f"known: not what the grammar asks: «{text}»")
            continue
        if rel in ("elsewhere", "now"):
            if said[0] not in dont_know:
                found.append(f"known: an answer the world does not give: «{text}»")
            continue
        places = [(rel, key)]
        if len(pairs) > 1:
            second = elided.get((rel, pairs[1][0][2:]))
            if second is None or second == key:
                found.append(f"known: not a follow-up the grammar asks: «{text}»")
                continue
            places.append((rel, second))
        if len(pairs) > 2:
            more = then.get(pairs[2][0][2:])
            if more is None or more == rel:
                found.append(f"known: not a follow-up the grammar asks: «{text}»")
                continue
            city = K.city(rel, places[1][1])
            places.append((more, K.country_of(city) if more == "capital_of" else city))
        for (rel, key), answer in zip(places, said):
            if not world[rel](key) or answer != K.said(lang, rel, key):
                found.append(f"known: an answer the world does not give: «{text}»")
                break
    return found


def translations(lang: Language) -> list[str]:
    """Read each record with two languages (core/translate.py) back. Its
    request is one the grammar makes, and names one language, the one
    the record translates into; the text and its translation are the two
    tellings of one scene (`translate.tellings`), whole and each one
    line, in the record's shape; a sentence asked of in quotes is one of
    the scene's questions or answers in one language, answered by the
    same one in the other; a question after the text is one of the
    scene's in the record's own language, answered as that telling
    answers it; and no marker or slot is left. A word asked of is a
    card's word in its language and no other card's, answered with that
    card's word in the language asked for, and explained with this
    language's word and the card's explication; a sentence whose
    language is asked is one of a scene's in that language, answered as
    this language names it."""
    T, spec = translate_records, lang.translate
    named = spec["languages"]
    found = []
    for t, text in T.records(roster.marked(lang)):
        where = f"translate {t.draw} ({t.source} to {t.target}, {t.shape})"
        if t.shape in ("word", "means", "which"):
            found += worded_back(lang, t, text, where)
            continue
        said_src, said_dst = T.tellings(t)
        src, dst = forms.body(said_src), forms.body(said_dst)
        asked_src, asked_dst = forms.pairs(said_src), forms.pairs(said_dst)
        if len(src) != 1 or len(dst) != 1 or len(asked_src) != len(asked_dst):
            found.append(f"{where}: the two tellings differ in shape")
            continue
        lines = text.split("\n")
        if roster.MARKER.search(text) or "{" in text:
            found.append(f"{where}: a marker or slot is left")
        slots = {"in": named[t.target]["in"], "into": named[t.target].get("into", named[t.target]["in"])}
        if t.shape == "say":
            sentences = [*zip((q for q, _ in asked_src), (q for q, _ in asked_dst)),
                         *zip((a for _, a in asked_src), (a for _, a in asked_dst))]
            made = {T._said(r.format(s=s, **slots), s): f"< {s_dst}"
                    for r in spec["say"] for s, s_dst in sentences}
            if len(lines) != 2 or made.get(lines[0][2:]) != lines[1]:
                found.append(f"{where}: «{lines[0]}» is no sentence of the scene asked, "
                             f"or is not answered by the same one: «{lines[-1]}»")
            request = lines[0][2:]
        else:
            made = {r.format(**slots) for r in spec[t.shape]}
            head = (["> ", src[0], f"< {dst[0]}"] if t.shape == "ask"
                    else [src[0], "> ", f"< {dst[0]}"])
            asking = lines[0] if t.shape == "ask" else lines[1] if len(lines) > 1 else ""
            if len(lines) < 3 or asking[2:] not in made or \
                    [line if not line.startswith("> ") else "> " for line in lines[:3]] != head:
                found.append(f"{where}: the request, the text and its translation are not "
                             f"the two tellings in its shape")
            request = asking[2:]
            mine = asked_src if t.source == lang.code else asked_dst
            after = lines[3:]
            if after and (len(after) != 2 or not after[0].startswith("> ")
                          or (after[0][2:], after[1][2:]) not in mine):
                found.append(f"{where}: the question after the text is not one of the scene's "
                             f"in {lang.code}, answered as its telling answers it")
        quoted = re.sub(r"[«„“][^»”“]*[»”“]", "", request)
        names_it = {code for code, f in named.items()
                    if f["in"] in quoted or f.get("into", "\0") in quoted}
        if names_it != {t.target}:
            found.append(f"{where}: the request names {sorted(names_it)}, not {t.target}")
    return found


def worded_back(lang: Language, t, text: str, where: str) -> list[str]:
    """A record with no text (`translate.worded`) read back from its two
    lines: the quoted word or sentence, then what answers it."""
    T, named = translate_records, lang.translate["languages"]
    lines = text.split("\n")
    # «…», “…”, German „…“, French « … » with its spaces inside
    quoted = re.findall(r"[«„“]\s*(.+?)\s*[»”“](?!.*[»”“])", lines[0])
    if len(lines) != 2 or len(quoted) != 1:
        return [f"{where}: not one request quoting one thing, then its answer: «{text}»"]
    said = quoted[0]
    if t.shape == "which":
        whose = [c for c in Language.available() if t.scenario in T._scenarios(c, c)
                 and {said, said + "."} & set(T.which_sentences(replace(t, source=c)))]
        expect = f"< {capitalized(named[t.source]['in'])}."
        return ([] if whose == [t.source] and lines[1] == expect
                else [f"{where}: «{said}» is no sentence of its scene in {t.source} alone, "
                      f"or its language is not named: «{lines[1]}»"])
    cards = [card for card, w in T._words(t.source).items() if w == said]
    if len(cards) != 1:
        return [f"{where}: «{said}» is the word of {len(cards)} cards in {t.source}"]
    w = T._words(t.target)[cards[0]]
    expect = (f"< {capitalized(w)}." if t.shape == "word"
              else f"< {capitalized(w)}. {T._explained(t.target)[cards[0]]}")
    asked = named[t.target] if t.shape == "word" else named[t.source]
    made = {T._said(r.format(w=said, **{"in": asked["in"]}, into=asked.get("into", asked["in"]),
                             of=asked.get("of", "")), said) for r in lang.translate[t.shape]}
    return ([] if lines[1] == expect and lines[0][2:] in made
            else [f"{where}: «{lines[0]}» answered «{lines[1]}», not «{expect[2:]}»"])


def pretends(lang: Language) -> list[str]:
    """Read each record of a fact turned around (core/pretend.py) back
    from its five lines. The question is found among every one the
    grammar asks, and names the family, the fact and the place or thing.

    Geography: the text is the frame saying that fact of that place with
    one value, which must not be the world's; the question about the text
    is answered with that value, the turn to the world is one of the
    grammar's, and it is answered with the world's value as `known`
    answers it. Science: the text tells a fact of the same thing, yes or
    no, in the question's own story; asked of that fact or of its
    opposite, the text answers as it tells, and the world as the science
    records' world says it. A named pet: the text puts the pet the
    question names somewhere, the answer is that place, and the city of
    that name is where the world puts it."""
    P = pretend_records
    if not lang.pretend:
        return []
    g = lang.pretend
    stories = len(g["stories"])
    width = 12      # more than any list of wordings the grammar gives
    asked: dict[str, tuple[str, str]] = {}
    for rel in P.RELS:
        for key in known_records.keys(rel):
            for f in range(stories):
                for n in range(width):
                    asked.setdefault(P.asked(lang, P.Pretend(rel, key, "", f, n, 0, "")), (rel, key))
    things = sorted({*science.ALIVE, *science.NOT_ALIVE, *science.MADE_OF})
    facts = ("alive", *science.TRAITS, *sorted(set(science.BEHAVES.values())))
    told: dict[str, tuple[str, str, bool, int]] = {}
    sasked: dict[str, tuple[str, str, int]] = {}
    if "science" in g:
        for thing in things:
            for what in facts:
                for f in range(stories):
                    for yes in (True, False):
                        told.setdefault(P.stated(lang, P.Pretend(what, thing, "yes" if yes else "no", f, 0, 0, "")),
                                        (thing, what, yes, f))
                    for n in range(width):
                        sasked.setdefault(P.asked(lang, P.Pretend(what, thing, "", f, n, 0, "", asked=what)),
                                          (thing, what, f))
    where: dict[str, str] = {}
    put: dict[str, tuple[str, int]] = {}
    if P.NAMED in g:
        for key in known_records.keys("continent"):
            for n in range(width):
                where.setdefault(P.asked(lang, P.Pretend(P.NAMED, key, "", 0, n, 0, "")), key)
                for pet in P.PETS:
                    for d in range(width):
                        for at in range(width):
                            put.setdefault(P.stated(lang, P.Pretend(P.NAMED, key, "", n, 0, 0, "", pet=pet,
                                                                     does=d, place=at)), (key, at))
    found = []
    for r, text in records_of(P, lang):
        lines = text.split("\n")
        at = f"pretend {r.draw}"
        q = lines[1][2:] if len(lines) == 5 else None
        if q in asked:
            rel, key = asked[q]
            values = [v for v in known_records.values(rel) for f in range(stories)
                      if P.stated(lang, P.Pretend(rel, key, v, f, 0, 0, "")) == lines[0]]
            right = known_records.value(rel, key)
            if len(set(values)) != 1 or values[0] == right:
                found.append(f"{at}: the text says {sorted(set(values))} of {key}, not one value other than the world's")
                continue
            if lines[2] != f"< {P.answered(lang, rel, values[0])}":
                found.append(f"{at}: the question about the text is answered otherwise: «{lines[2]}»")
            if lines[3][2:] not in known_records.variant_list(g["real"]) or \
                    lines[4] != f"< {known_records.said(lang, rel, key)}":
                found.append(f"{at}: the turn to the world is not answered with the world's value: «{lines[4]}»")
        elif q in sasked:
            thing, what, f = sasked[q]
            if lines[0] not in told or told[lines[0]][0] != thing or told[lines[0]][3] % stories != f % stories:
                found.append(f"{at}: the text does not tell a fact of {thing} in the question's story")
                continue
            _, fact, yes, _ = told[lines[0]]
            if what not in (fact, science.OPPOSITE.get(fact)):
                found.append(f"{at}: the question asks {what}, which the text's {fact} does not answer")
                continue
            says = yes if what == fact else not yes
            if lines[2] != f"< {g['science']['answer']['yes' if says else 'no']}":
                found.append(f"{at}: the question about the text is answered otherwise: «{lines[2]}»")
            world = P.science_real(lang, P.Pretend(fact, thing, "", 0, 0, 0, "", asked=what))
            if lines[3][2:] not in known_records.variant_list(g["real"]) or lines[4] != f"< {world}":
                found.append(f"{at}: the turn to the world is not answered as the world says: «{lines[4]}»")
        elif q in where:
            key = where[q]
            if put.get(lines[0], ("",))[0] != key:
                found.append(f"{at}: the text does not put the pet the question names")
                continue
            if lines[2] != f"< {P.place(lang, P.Pretend(P.NAMED, key, '', 0, 0, 0, '', place=put[lines[0]][1]))}":
                found.append(f"{at}: where the pet is is answered otherwise: «{lines[2]}»")
            turns = [P.turned(lang, P.Pretend(P.NAMED, key, "", 0, 0, n, "")) for n in range(width)]
            if lines[3][2:] not in turns or lines[4] != f"< {known_records.said(lang, 'continent', key)}":
                found.append(f"{at}: the city is not where the world puts it: «{lines[4]}»")
        else:
            found.append(f"{at}: not a text, a question the grammar asks and two answers")
    return found


# --- instruction records (core/instruct.py) -----------------------------------

_INS_SLOT = re.compile(r"\{(\w+)\}")
_INS_SENTENCE = re.compile(r"(?<=[.!?]) (?=[A-ZÀ-ÖØ-ÞĀ-ſА-ЯЄІЇҐ])")
_INS_ITEM = {"words": r"[^\s,;«»„“”\"]+", "numbers": r"\d+"}
_INS_GROUPS = {"nom": "m", "obj": "o", "new": "n", "after": "a", "before": "b", "after_to": "a",
               "before_to": "b", "absent": "z", "bare": "x"}


def _ins_low(text: str) -> str:
    return text[:1].lower() + text[1:]


def _ins_regex(template: str, slots: dict[str, str]) -> re.Pattern:
    """A template as a pattern: its words as they are, each slot what
    `slots` says it may be (a slot it does not name: anything)."""
    out, at = [], 0
    for m in _INS_SLOT.finditer(template):
        out.append(re.escape(template[at:m.start()]))
        out.append(slots.get(m.group(1), rf"(?P<{m.group(1)}>.+?)"))
        at = m.end()
    out.append(re.escape(template[at:]))
    return re.compile("".join(out))


def _ins_list(x) -> list:
    return x if isinstance(x, list) else [x]


class _InstructReader:
    """What a record of `instruct` asks, read from its text alone with the
    grammar's wordings, and each answer worked out again: the list or
    the text kept turn by turn, as the turns say to change it."""

    def __init__(self, lang: Language):
        self.lang, self.g = lang, lang.instruct
        L = self.g["list"]
        self.items = {what: {slot: _ins_regex(t, {"w": f"(?P<{_INS_GROUPS[slot]}>{_INS_ITEM[what]})"}).pattern
                             for slot, t in L["item"][what].items()} for what in ("words", "numbers")}
        self.nth = L["nth"]
        nth = "(?P<nth>" + "|".join(map(re.escape, self.nth)) + ")"
        self.clauses: dict[str, list] = {"words": [], "numbers": []}
        for what in ("words", "numbers"):
            slots = {**self.items[what], "nth": nth, "letter": r"(?P<letter>\w)", "n": r"(?P<n>\d+)"}
            for op, wordings in L["ops"].items():
                if isinstance(wordings, dict):
                    for key, ws in wordings.items():
                        if key in ("words", "numbers") and key != what:
                            continue
                        for w in _ins_list(ws):
                            self.clauses[what].append((op, key, re.compile(_ins_regex(w, slots).pattern + r"\Z")))
                else:
                    for w in _ins_list(wordings):
                        self.clauses[what].append((op, "", re.compile(_ins_regex(w, slots).pattern + r"\Z")))
        abc, same = lang.words["alphabet"], lang.words.get("same", {})
        self.order = lambda w: tuple(abc.index(same.get(c, c)) for c in w.lower())

    # -- a list's edits
    def clause(self, what: str, text: str) -> tuple | None:
        """An edit, as (op, a, b), from its clause; None if no wording or more than one fits."""
        found = set()
        for op, key, pattern in self.clauses[what]:
            m = pattern.fullmatch(_ins_low(text))
            if not m:
                continue
            d = m.groupdict()
            if op in ("sort", "sort_down"):
                found.add((op, None, None))
            elif op in ("keep", "drop"):
                found.add((op, key, d.get("letter") or (int(d["n"]) if d.get("n") else None)))
            elif op == "remove_at":
                found.add((op, self.nth.index(d["nth"]), None))
            elif op in ("after", "before"):
                found.add((op, d["o"], d[op[0]]))
            elif op == "replace":
                found.add((op, d["o"], d["n"]))
            else:
                found.add((op, d.get("o"), None))
        return found.pop() if len(found) == 1 else None

    def edit(self, what: str, items: list[str], step: tuple) -> list[str] | None:
        op, a, b = step
        key = (lambda w: self.order(w)) if what == "words" else int
        if op == "sort":
            return sorted(items, key=key)
        if op == "sort_down":
            return sorted(items, key=key, reverse=True)
        if op == "reverse":
            return items[::-1]
        if op == "remove_at":
            return items[:a] + items[a + 1:] if a < len(items) else None
        if op == "remove_last":
            return items[:-1]
        if op == "remove":
            return [x for x in items if x != a] if a in items else None
        if op == "add_start":
            return None if a in items else [a] + items
        if op == "add_end":
            return None if a in items else items + [a]
        if op in ("after", "before"):
            if b not in items or a in items:
                return None
            at = items.index(b) + (op == "after")
            return items[:at] + [a] + items[at:]
        if op == "replace":
            return [b if x == a else x for x in items] if a in items and b not in items else None
        if op in ("keep", "drop"):
            def kept(x: str) -> bool:
                if a == "letter":
                    return x.startswith(b)
                n = int(x)
                if a in ("even", "odd"):
                    return n % 2 == (a == "odd")
                return n > b if a == "above" else n < b
            return [x for x in items if kept(x) == (op == "keep")]
        return None

    def said(self, items: list[str], mode: str) -> str:
        k = self.g["keep"]
        if mode == "upper":
            return ", ".join(x.upper() for x in items) + "."
        if mode == "numbered":
            return ", ".join(f"{n}) {x}" for n, x in enumerate(items, 1)) + "."
        if mode == "semicolon":
            return capitalized(k["semicolon"].join(items)) + "."
        return capitalized(", ".join(items)) + "."

    def count(self, n: int, items: bool = False) -> str:
        said = self.g["list"].get("counts", {}).get(str(n)) if items else None
        return said or capitalized(arithmetic.number(self.lang, n)) + "."

    def opening(self, line: str) -> tuple[str, list[str]] | None:
        for what in ("words", "numbers"):
            for w in self.g["list"]["open"][what]:
                m = _ins_regex(w, {"list": r"(?P<list>.+)"}).fullmatch(line)
                if m:
                    items = m["list"].split(", ")
                    if all(re.fullmatch(_INS_ITEM[what], x) for x in items) and len(set(items)) == len(items):
                        if what == "numbers" or not all(x.isdigit() for x in items):
                            return what, items
        return None

    def ruled(self, ask: str, mode: str) -> tuple[str, str | None] | str:
        """What a turn asks past a rule it drops, sets or puts in place of
        another, and the rule after it (None: as it was); a problem as a string."""
        k = self.g["keep"]
        rest, change = ask, None
        for c in k["cancel"]:
            if ask.startswith(c + " "):
                if not mode:
                    return f"«{ask}» drops a rule no one gave"
                rest, change = ask[len(c) + 1:], ""
                break
        for m, wordings in k["set"].items():
            s = next((s for s in wordings if rest.startswith(s + " ")), None)
            if s:
                if change is None and mode:
                    return f"«{ask}» gives a rule over another without dropping it"
                return rest[len(s) + 1:], m
        return rest, change

    def read_list(self, text: str) -> list[str]:
        lines = text.split("\n")
        k = self.g["keep"]
        modes = {s: m for m, ws in k["set"].items() for s in ws}
        mode = ""
        if lines[0] in modes:
            mode = modes[lines.pop(0)]
        opened = self.opening(lines[0])
        if opened is None:
            return [f"not a list the grammar opens with: «{lines[0]}»"]
        what, items = opened
        history = [items]
        seen = set(items)
        turns = lines[1:]
        if len(turns) % 2 or not all(a.startswith("> ") and b.startswith("< ")
                                     for a, b in zip(turns[::2], turns[1::2])):
            return ["the turns are not a question and an answer each"]
        for ask, answer in zip(turns[::2], turns[1::2]):
            ask, answer = ask[2:], answer[2:]
            ruled = self.ruled(ask, mode)
            if isinstance(ruled, str):
                return [ruled]
            rest, change = ruled
            then = mode if change is None else change
            expect = self.turn(what, rest, history, then, seen, change is None)
            if isinstance(expect, str):
                return [f"«{ask}»: {expect}"]
            if expect is None:
                return [f"a turn no wording of the grammar asks: «{ask}»"]
            want, action, plain = expect
            if action == "undo":
                history.pop()
            elif action is not None:
                history.append(action)
            if plain and then == "count":                # every answer ends with the count
                want = [f"{w} {k['total'].format(n=len(history[-1]))}" for w in want]
            mode = then
            seen |= set(history[-1])
            if answer not in want:
                return [f"«{ask}» answered «{answer}», not «{want[0]}»"]
        return []

    def refused(self, what: str, items: list[str], step: tuple) -> str | None:
        """Why the list cannot take an edit, as the grammar says it; None if it can."""
        op, a, _ = step
        R = self.g["list"]["refuse"]
        if op in ("remove", "replace") and a not in items:
            return R["absent"].format(absent=self.g["list"]["item"][what]["absent"].format(w=a))
        if op == "remove_at" and a >= len(items):
            return R["past"].format(n=len(items))
        return None

    def turn(self, what: str, ask: str, history: list, then: str, seen: set, bare: bool):
        """The answers a turn may take, what it does to the lists so far
        ("undo", a new list or None), and whether a rule shapes it; a
        problem as a string; None for a turn no wording asks."""
        L, B, k = self.g["list"], self.g["branch"], self.g["keep"]
        items = history[-1]
        short = then == "one_word"
        if ask in L["undo"]:
            if len(history) < 2:
                return [L["refuse"]["nothing"]], None, True
            return (k["done"] if short else [self.said(history[-2], then)]), "undo", True
        if ask in L["count"]:
            return [self.count(len(items), True)], None, True
        if ask in L["start"]:
            return [self.said(history[0], then)], None, True
        if ask.endswith(".") and (step := self.clause(what, ask[:-1])):
            no = self.refused(what, items, step)
            if no:
                return [no], None, True
            done = self.edit(what, items, step)
            if done is None or done == items:
                return None
            return (k["done"] if short else [self.said(done, then)]), done, True
        for kind, wordings in k["ask"].items():
            for w in wordings:
                m = _ins_regex(w, {"nom": self.items[what]["nom"]}).fullmatch(ask)
                if not m:
                    continue
                if kind == "has_still" and m["m"] not in seen:
                    return f"asks if {m['m']} is still in a list that never held it"
                if kind in ("has", "has_still"):
                    yes = m["m"] in items
                    return [self.lang.answers["yes" if yes else "no"] if short
                            else k["has"]["yes" if yes else "no"]], None, True
                item = items[0] if kind == "first" else items[-1]
                bare = self.g["list"]["item"][what]["bare"].format(w=item)
                return [capitalized(item) + "." if short else k[kind].format(bare=bare)], None, True
        if not bare:
            return None
        low = _ins_low(ask)
        conds = [("has", None, w) for w in B["if"]["has"]] + [("first_more", None, w) for w in B["if"]["first_more"]]
        conds += [("more", int(n), w) for n, ws in B["if"]["more"].items() for w in ws]
        for kind, n, w in conds:
            m = _ins_regex(_ins_low(w) + ".", {"nom": self.items[what]["nom"]}).fullmatch(low)
            if not m:
                continue
            a, b = self.clause(what, m["a"]), self.clause(what, m["b"])
            if not a or not b:
                return None
            if kind == "has":
                yes = m["m"] in items
            elif kind == "more":
                yes = len(items) > n
            else:
                yes = what == "numbers" and int(items[0]) > int(items[-1])
            done = self.edit(what, items, a if yes else b)
            return ([self.said(done, "")], done, False) if done else None
        for key in ("two", "three"):
            for w in B["steps"][key]:
                m = _ins_regex(_ins_low(w) + ".", {}).fullmatch(low)
                if not m:
                    continue
                done = items
                for part in "abc"[:2 if key == "two" else 3]:
                    step = self.clause(what, m[part])
                    done = self.edit(what, done, step) if step and done else None
                if done:
                    return [self.said(done, "")], done, False
        for form in ("count_only", "first_only", "last_only"):
            for w in B[form]:
                m = _ins_regex(_ins_low(w), {"op": r"(?P<op>.+?)"}).fullmatch(low)
                step = m and self.clause(what, m["op"])
                done = step and self.edit(what, items, step)
                if done:
                    if form == "count_only":
                        return [f"{len(done)}."], done, False
                    return [capitalized(done[0] if form == "first_only" else done[-1]) + "."], done, False
        for key in ("yes_no", "yes_no_still"):
            for w in B[key]:
                m = _ins_regex(w, {"nom": self.items[what]["nom"]}).fullmatch(ask)
                if m:
                    if key == "yes_no_still" and m["m"] not in seen:
                        return f"asks if {m['m']} is still in a list that never held it"
                    return [self.lang.answers["yes" if m["m"] in items else "no"]], None, False
        return None

    # -- a text's edits
    def read_text(self, text: str) -> list[str]:
        T = self.g["text"]
        lines = text.split("\n")
        opened = None
        for w in sorted(T["open"], key=len, reverse=True):
            m = _ins_regex(w, {"text": r"(?P<text>.+)"}).fullmatch(lines[0])
            if m:
                opened = m["text"]
                break
        if not opened or len(lines) % 2 == 0:
            return [f"not a text the grammar opens with: «{lines[0]}»"]
        current = _INS_SENTENCE.split(opened)
        self.edited = False
        for ask, answer in zip(lines[1::2], lines[2::2]):
            if not (ask.startswith("> ") and answer.startswith("< ")):
                return ["the turns are not a question and an answer each"]
            ask, answer = ask[2:], answer[2:]
            want = self.text_turn(ask, current)
            if want is None:
                return [f"a turn no wording of the grammar asks: «{ask}»"]
            expect, after = want
            if not expect(answer):
                return [f"«{ask}» answered «{answer}»"]
            current = after(answer)
            self.edited |= not any(ask in T[k] for k in ("sentences", "words", "sentences_start", "words_start"))
        return []

    def text_turn(self, ask: str, current: list[str]):
        """What an answer must be, as a test, and the sentences after it."""
        T = self.g["text"]
        joined = " ".join(current)
        nth = "(?P<{}>" + "|".join(map(re.escape, T["nth"])) + ")"
        same = lambda answer: current

        def exact(sents: list[str]):
            return (lambda answer: answer == " ".join(sents)), (lambda answer: sents)

        for w in T["rename"]:
            m = _ins_regex(w, {"a": r"(?P<a>[^\s«»„“”\"]+)", "b": r"(?P<b>[^\s«»„“”\"]+)"}).fullmatch(ask)
            if m:
                return self.renamed(m["a"], m["b"], joined)
        for w in T["delete"]:
            m = _ins_regex(w, {"nth": nth.format("i")}).fullmatch(ask)
            if m:
                i = T["nth"].index(m["i"])
                return exact(current[:i] + current[i + 1:]) if i < len(current) and len(current) > 1 else None
        for w in T["swap"]:
            m = _ins_regex(w, {"a": nth.format("i"), "b": nth.format("j")}).fullmatch(ask)
            if m:
                i, j = T["nth"].index(m["i"]), T["nth"].index(m["j"])
                if not i < j < len(current):
                    return None
                out = list(current)
                out[i], out[j] = out[j], out[i]
                return exact(out)
        for n, ws in enumerate(T["keep"], 1):
            if ask in ws:
                return exact(current[:n]) if n < len(current) else None
        for key in ("add_start", "add_end"):
            for w in T[key]:
                m = _ins_regex(w, {"s": r"(?P<s>.+)"}).fullmatch(ask)
                if m and len(_INS_SENTENCE.split(m["s"])) == 1 and m["s"][-1:] in ".!?":
                    return exact([m["s"]] + current if key == "add_start" else current + [m["s"]])
        for w in T["upper"]:
            m = _ins_regex(w, {"w": r"(?P<w>\w+)"}).fullmatch(ask)
            if m:
                either = "|".join(map(re.escape, dict.fromkeys((m["w"], capitalized(m["w"])))))
                pattern = rf"(?<!\w)(?:{either})(?!\w)"
                if not re.search(pattern, joined):
                    return None
                return exact([re.sub(pattern, m["w"].upper(), s) for s in current])
        if ask in T["number"]:
            numbered = " ".join(f"{n}. {s}" for n, s in enumerate(current, 1))
            return (lambda answer: answer == numbered), same
        # a count before any edit asks of the text as it is, after one of
        # the text «now»
        counts = {"sentences": len(current), "words": sum(any(c.isalnum() for c in t) for t in joined.split())}
        for key, n in counts.items():
            if ask in T[key if self.edited else key + "_start"]:
                return (lambda answer: answer == self.count(n)), same
        return None

    def renamed(self, a: str, b: str, joined: str):
        """The text with every form of one first name the same form of
        another of the same gender; euphony may say «у» for «в» next to it."""
        of = {g: {e["name"]: e for e in self.lang.first_names.get(g, ())} for g in ("m", "f")}
        g = next((g for g in ("m", "f") if a in of[g] and b in of[g]), None)
        if g is None:
            return None                            # two names of no one gender
        old = roster.declined(self.lang, "{first}", {"first": of[g][a]})
        new = roster.declined(self.lang, "{first}", {"first": of[g][b]})
        forms = {}
        for case, form in old.items():
            if forms.setdefault(form, new[case]) != new[case]:
                return None                        # a form that stands for two of the new name
        pattern = re.compile("(?<!\\w)(" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + ")(?!\\w)")
        if not pattern.search(joined):
            return None
        expect = pattern.sub(lambda m: forms[m.group(1)], joined)
        variants = self.lang.naming.get("variants", {})
        alike = re.compile("(?<!\\w)(" + "|".join(map(re.escape, variants)) + ")(?!\\w)") if variants else None

        def plain(text: str) -> str:
            return alike.sub(lambda m: variants[m.group(1)], text) if alike else text

        return ((lambda answer: plain(answer) == plain(expect) and not pattern.search(answer)),
                (lambda answer: _INS_SENTENCE.split(answer)))


def instructed(lang: Language) -> list[str]:
    """Read each instruction record (core/instruct.py) back from its text:
    the list or the text it opens with, by the grammar's wordings; each
    turn's edit, condition, steps or question found among every wording
    the grammar has, and the list or text kept turn by turn — sorted by
    the language's alphabet, a condition tested on the list as it is
    then, an undo going back one change, a rule about the answers kept
    until a turn drops it. Every answer must be the one that gives: the
    whole list or text, a count, an item, yes or no. A renamed person
    must be the same text with each form of the old first name the same
    form of the new one."""
    if not lang.instruct:
        return []
    from nsm.core import instruct as instruct_records
    reader = _InstructReader(lang)
    found = []
    for r, text in records_of(instruct_records, lang):
        problems = reader.read_text(text) if r.kind == "text" else reader.read_list(text)
        found += [f"instruct {r.draw}: {p}" for p in problems]
    return found


def conversing(lang: Language) -> list[str]:
    """Split each conversation (core/conversation.py) back into its parts:
    a greeting and its reply, if any, among every one `hello` can say;
    a closer and its reply, if any; and between them two or three
    records, each found whole among the records of a topic's type, which
    their own checks read back. Two topics in a row are of different
    types, and at most one is a text. A chat that switches language
    (`conversation.switched`) tells each topic from the switch on as a
    record of the other language, and asks for the switch with a
    request of this language and the other's reply, or not at all; its
    question about the chat and its closer are in the other language.

    Lever L4: a chat may have four topics; a fact of its text of
    people's facts asked again by name at the end, two topics or more
    after it, answered from that text's facts; and which capital its
    answers named first or last, answered from its `known` topic."""
    C = conversation_records
    marked = roster.marked(lang)
    pools = C.drawn_in(marked)
    # the texts of people's facts, read with their names, by text: what
    # a question at the end may go back to
    texts = {roster.plain(lang, told): r for kind in ("followup", "unknown") for r, told in pools[kind]}
    knowns = [(roster.plain(lang, told), r) for r, told in pools["known"]]
    # a story told without one question, kept for the end: its lines, and
    # the whole story they stand for, by the question and its answer
    stories: dict[tuple[str, ...], list[tuple[str, str]]] = {}
    for s, told in pools["story"]:
        for shown, moved in conversation_records.story_splits(marked, s):
            stories.setdefault(tuple(roster.plain(lang, x) for x in moved), []).append(
                (roster.plain(lang, "\n".join(shown)), roster.plain(lang, told)))
    capital_asks = {asked: (which, n) for which in C.CAPITALS
                    for n, (asked, _) in enumerate(lang.conversation.get("capital", {}).get(which, []))}
    of: dict[str, str] = {}
    for code in Language.available():
        theirs = roster.marked(Language.load(code))
        for kind, told in C.drawn_in(theirs).items():
            for _, text in told:
                of.setdefault(roster.plain(Language.load(code), text), kind)
    blank = chatfacts.ChatRecord("hello", (), ())
    openings = {tuple(chatfacts.hello_lines(lang, replace(blank, greeting=g, opener=o, wording=w,
                                                          reply=(d, a))))
                for g in range(12) for o in chatfacts.OPENERS for w in range(8)
                for d in range(3) for a in range(3)}
    found = []
    for c, text in records_of(C, lang):
        last = Language.load(C.other(lang, c).code) if c.switch else lang
        closings = {tuple(chatfacts.closing_lines(last, replace(blank, closer=k, closing=(n, m))))
                    for k in chatfacts.CLOSERS for n in range(4) for m in range(2)}
        lines = text.split("\n")
        if tuple(lines[:2]) in openings:
            lines = lines[2:]
        if tuple(lines[-2:]) in closings:
            lines = lines[:-2]
        if c.switch and c.asked >= 0:
            asking = C.asking(marked, c)
            at = next((k for k in range(len(lines) - 1) if lines[k:k + 2] == asking), None)
            if at is None:
                found.append(f"conversation: no request to switch language: «{text}»")
            else:
                lines = lines[:at] + lines[at + 2:]
        # a question about the chat itself, answered again from the lines
        # before it, in the language the chat ends in: «Що я спитав?» — «Ти спитав: «…»»
        recall = next(((kind, n) for kind in C.RECALLS
                       for n, (asked, _) in enumerate(last.conversation.get(kind, []))
                       if len(lines) > 2 and lines[-2] == f"> {asked}"), None)
        if recall is not None:
            if C.recalled(last, *recall, lines[:-2]) != lines[-2:]:
                found.append(f"conversation: a question about the chat answered otherwise: «{text}»")
            lines = lines[:-2]
        # which capital the chat named first or last, from its `known` topics
        if c.capital and len(lines) > 2 and lines[-2][2:] in capital_asks:
            joined = "\n".join(lines[:-2])
            said = sorted(((joined.find(told), k) for k, (told, _) in enumerate(knowns)
                           if f"\n{told}\n" in f"\n{joined}\n"))
            capitals = C.capitals_of([("known", knowns[k][1]) for _, k in said])
            if len(capitals) < 2 or C.capital_lines(lang, *capital_asks[lines[-2][2:]], capitals) != lines[-2:]:
                found.append(f"conversation: which capital came first or last answered otherwise: «{text}»")
            lines = lines[:-2]
        # a fact of the chat's text asked again at the end, two topics on
        kept = next(((shown_story, whole) for shown_story, whole in stories.get(tuple(lines[-2:]), [])
                     if f"\n{shown_story}\n" in "\n" + "\n".join(lines[:-2]) + "\n"), None)
        if c.back >= 0 and len(lines) > 2 and kept is not None:
            # a story's question kept for the end: the story, two topics or more before it
            shown_story, whole = kept
            joined = "\n".join(lines[:-2])
            if joined[joined.find(shown_story) + len(shown_story):].count("\n> ") < 2:
                found.append(f"conversation: a story asked again with fewer than two topics after it: «{text}»")
            lines = joined.replace(shown_story, whole, 1).split("\n")
        elif c.back >= 0 and len(lines) > 2:
            joined = "\n".join(lines[:-2])
            back = [(told, r) for told, r in texts.items() if f"\n{told}\n" in f"\n{joined}\n"]
            fits = [told for told, r in back for n in range(len(r.facts))
                    if [roster.plain(lang, x) for x in C.back_lines(marked, r, n)] == lines[-2:]]
            after = joined[joined.find(fits[0]) + len(fits[0]):].count("\n> ") if fits else 0
            if not fits or after < 2:
                found.append(f"conversation: a question at the end not of its text two topics before: «{text}»")
            else:
                lines = lines[:-2]
        # the other language's topics, told of its own people: read with
        # its slots' own names, as its records are
        if c.switch:
            joined = "\n".join(lines)
            for *_, theirs, told in C.switched(marked, c):
                joined = joined.replace(told, roster.plain(last, theirs), 1)
            lines = joined.split("\n")

        def splits(at: int) -> list[list[str]]:
            """Every way the lines from `at` on are whole records, by type."""
            if at == len(lines):
                return [[]]
            return [[of[part], *rest] for end in range(at + 1, len(lines) + 1)
                    if (part := "\n".join(lines[at:end])) in of for rest in splits(end)]

        if not any(2 <= len(kinds) <= 4 and all(a != b for a, b in zip(kinds, kinds[1:]))
                   and sum(k in conversation_records.TEXTS for k in kinds) <= 1
                   for kinds in splits(0)):
            found.append(f"conversation: not two to four records of other types: «{text}»")
    return found


def transferred(lang: Language) -> list[str]:
    """Read each transfer record (core/transfer.py) back from its text
    and answer it again. Each opening is found among every one the
    language can say, of any people, days, cities, things and colours,
    and must tell what the world holds: a city in the half of the Earth
    it lies in, a thing of its own material doing what that material
    does, a living thing alive, a colour the thing comes in.

    A note: the day it names is the day written moved by its word, which
    is of the note's tense. Seasons: the north's are the calendar's and
    the south's two on, by the half the text puts each city in. An
    analogy: the missing term is the one the world pairs with the third,
    the one option that fits. A transfer: a thing of the first one's
    material does what it does, one sharing only a colour or a size
    cannot be told; one alive as the living thing does what it does, one
    not alive as the other does not. A sample: all are of the colour once
    all were seen so, not once one is not, else not known; the next is
    probably of the colour seen. A rule: of this basket, the colour, or
    probably so for «most»; of another, not known."""
    T = transfer_records
    if not lang.transfer:
        return []
    t = lang.transfer
    said = T.said
    width = range(T.WIDTH)
    people = range(roster.PEOPLE)
    found: list[str] = []

    # a note, what is asked of it, and the other day
    notes = {T.note(lang, T.Day(i, e, w, a, 0, f, 0, "")): (i, e, w, a)
             for i in people for e in T.EVENTS for w in T.WORDS for a in range(T.WEEK) for f in width}
    asks: dict[str, set[tuple[str, int]]] = {}
    for e in T.EVENTS:
        for i in people:
            for k in width:
                ask = said(lang, known_records.variant(t["events"][e]["ask"], k).format(name=T.name(lang, i)))
                asks.setdefault(ask, set()).add((e, i))
    others = {said(lang, known_records.variant(t["other"], k).format(on=T.on_day(lang, b))): b
              for b in range(T.WEEK) for k in width}
    whys = {said(lang, known_records.variant(t["why_day"], k)) for k in width}

    # the halves of the Earth: every city, told in either half
    cities = sorted(geography.COORDS)
    halves = {}
    for a in cities:
        for b in cities:
            for south_first in (False, True):
                for f in width:
                    north, south = (b, a) if south_first else (a, b)
                    r = T.Season(north, south, 0, south_first, False, f, 0, "")
                    halves.setdefault(T.halves(lang, r), (north, south))
    seasons = {said(lang, known_records.variant(t["season_ask"], k).format(
        in_city=T.city(lang, c, "in"), in_month=T.month(lang, m))): (c, m)
        for c in cities for m in range(calendar.YEAR) for k in width}
    other_cities = {said(lang, t["season_other"].format(in_city=T.city(lang, c, "in"))): c for c in cities}
    season_whys = {said(lang, known_records.variant(t["why_season"], k).format(in_month=T.month(lang, m)))
                   for m in range(calendar.YEAR) for k in width}

    # an analogy: every pair of every relation, and the words of its options
    pairs = {T.pairs(lang, rel, a, c, s): (rel, a, c)
             for rel in T.RELATIONS for a in T.firsts(rel) for c in T.firsts(rel) for s in width}
    missing = {said(lang, known_records.variant(t["missing"], k)) for k in width}
    words = {rel: {T.word(lang, T.SORTS[rel][1], o): o for o in T.seconds(rel)} for rel in T.RELATIONS}
    linked = {said(lang, known_records.variant(t["linked"], k)) for k in width}

    # a transfer: every sentence its opening may have
    things = sorted({*T.MADE_OF, *T.OPEN, *T.ALIVE, *T.NOT_ALIVE} & {k for k in {*T.MADE_OF, *T.OPEN, *T.ALIVE,
                                                                               *T.NOT_ALIVE} if T.worded(k)})
    whats = sorted(T.DECIDES)
    decides = {said(lang, t["decides"][w]) + ".": w for w in whats}
    values = [*sorted({c for k in things for c in T.COLORS.get(k, ())}), "big", "small"]
    materials = sorted(set(science.MADE_OF.values()))
    made_with = {said(lang, T.feature_made(lang, k, v, m)) + ".": (k, v, m)
                 for k in things for v in values for m in materials}
    it_does: dict[str, tuple[set[str], str]] = {}
    for g in t["it"]:
        for w in whats:
            it_does.setdefault(said(lang, t["it_does"].format(it=t["it"][g], does=T.does(lang, w))) + ".",
                               (set(), w))[0].add(g)
    made_too = {said(lang, T.made_of(lang, k, m, too=True)) + ".": (k, m) for k in things for m in materials}
    feature_too = {said(lang, t["feature_too"].format(thing=T.the(lang, k), value=T.adjective(lang, v, k))) + ".": (k, v)
                   for k in things for v in values}
    alive_pairs = {said(lang, t["alive_pair"].format(
        a=T.the(lang, a), a_alive=T.alive(lang, a, True), a_does=T.does(lang, w),
        b=T.the(lang, b), b_alive=T.alive(lang, b, False), b_does=T.does(lang, w, False))) + ".": (a, b, w)
        for a in things for b in things for w in science.TRAITS}
    alive_too = {said(lang, T.by_answer(t["alive_too"], yes).format(thing=T.the(lang, k), alive=T.alive(lang, k, yes)))
                 + ".": (k, yes) for k in things for yes in (True, False)}
    does_asked = {T.asked_of(lang, k, w): (k, w) for k in things for w in whats}

    def does(material: str, what: str) -> bool:
        """What a thing of the material does: glass alone breaks easily;
        what floats does not sink."""
        return material == "glass" if what == "breaks" else science.BEHAVES[material] == what

    def may_be(key: str) -> set[str]:
        """The materials the world lets a thing be of."""
        return set(T.MAY_BE.get(key, ())) | ({T.MADE_OF[key]} if key in T.MADE_OF else set())

    # a sample and a rule: their first sentences, and what is asked
    sampled = T.SAMPLED
    there = {said(lang, T.by_count(lang, t["there_are"], n).format(**T.slots(lang, k, b, count=T.counted(lang, k, n))))
             + ".": (k, b, n) for k in sampled for b in T.CONTAINERS for n in range(2, 10)}
    alls = {said(lang, t["all_ask"].format(**T.slots(lang, k, b, color=T.colored(lang, c, k, "pl")))): (k, b, c)
            for k in sampled for b in T.CONTAINERS for c in T.COLORS[k]}
    ruled = {}
    for k in sampled:
        for b in T.CONTAINERS:
            for c in T.COLORS[k]:
                for most in (False, True):
                    ruled[T.rule_text(lang, T.Rule(k, b, 0, c, most, False, ""))] = (k, b, c, most)
    takes = {T.rule_ask(lang, T.Rule(k, b, i, T.COLORS[k][0], False, other, "")): (k, b, i, other)
             for k in sampled for b in T.CONTAINERS for i in people for other in (False, True)}

    @functools.cache
    def took(thing: str, g: str) -> dict[str, tuple[int, str, str, bool]]:
        """What one of gender `g` (the first such name) took of a thing:
        how many, of what colour, the one of another colour, all of them."""
        who = 0 if g == "m" else 1
        out = {}
        for total in range(4, 10):
            for seen in range(2, total + 1):
                for c in T.COLORS[thing]:
                    for o in ("", *T.COLORS[thing]):
                        if o != c:
                            r = T.Sample(thing, "basket", who, total, seen, c, o, "")
                            out.setdefault(T.sample_text(lang, r).split(". ", 1)[1].removesuffix("."), (seen, c, o, seen == total and not o))
        return out

    def asked(qa: list[str], expected: list[str], at: str) -> None:
        for line, want in zip(qa, expected):
            if line != want:
                found.append(f"transfer {at}: «{line}», what the text says gives «{want}»")

    for r, text in records_of(T, lang):
        lines = text.split("\n")
        head, at = lines[0], r.draw
        if "{" in text or "}" in text:
            found.append(f"transfer {at}: a slot left unfilled: «{text}»")
            continue
        turns = lines[1:]
        if not turns or len(turns) % 2 or not all(q.startswith("> ") and x.startswith("< ")
                                                  for q, x in zip(turns[::2], turns[1::2])):
            found.append(f"transfer {at}: a question with no answer, or turns out of order: «{text}»")
            continue
        if head in notes:
            i, e, w, a = notes[head]
            if w not in T.moved(e) or len(lines) != 7:
                found.append(f"transfer {at}: a note whose word does not fit what it says: «{head}»")
                continue
            shift = T.WORDS[w]
            b = others.get(lines[3][2:])
            if (e, i) not in asks.get(lines[1][2:], ()) or b is None or b == a or lines[5][2:] not in whys:
                found.append(f"transfer {at}: a question the note does not raise: «{text}»")
                continue
            asked(lines[2::2], [f"< {said(lang, T.on_day(lang, a + shift))}.",
                                f"< {said(lang, t['then'].format(on=T.on_day(lang, b + shift)))}",
                                f"< {said(lang, t['because_day'][w])}"], at)
        elif head in halves:
            north, south = halves[head]
            if not (geography.COORDS[north][0] > 0 > geography.COORDS[south][0]) or len(lines) != 7:
                found.append(f"transfer {at}: a city told in a half of the Earth it does not lie in: «{head}»")
                continue
            first, m = seasons.get(lines[1][2:], (None, None))
            second = other_cities.get(lines[3][2:])
            if {first, second} != {north, south} or lines[5][2:] not in season_whys:
                found.append(f"transfer {at}: a question of a city the text does not name: «{text}»")
                continue

            def season(c: str) -> str:
                s = (calendar.season(m) + (T.SOUTH_SHIFT if c == south else 0)) % calendar.SEASONS
                return f"< {said(lang, T.season_word(lang, s))}."
            because = t["because_season"].format(north=T.city(lang, north), south=T.city(lang, south))
            asked(lines[2::2], [season(first), season(second), f"< {said(lang, because)}"], at)
        elif head in pairs:
            rel, a, c = pairs[head]
            if a == c or len(lines) != 5 or lines[3][2:] not in linked:
                found.append(f"transfer {at}: not an analogy the language asks: «{text}»")
                continue
            right = T.term(rel, c)
            q = lines[1][2:]
            if q not in missing:
                # the terms the question names, in its order, and the
                # question said again of them
                named, taken = [], q
                for said_as, o in sorted(words[rel].items(), key=lambda w: -len(w[0])):
                    if (where := taken.find(said_as)) >= 0:
                        named.append((where, o))
                        taken = taken[:where] + "\x00" * len(said_as) + taken[where + len(said_as):]
                options = tuple(o for _, o in sorted(named))
                again = {said(lang, known_records.variant(t["missing_of"], k).format(
                    options=T.offered(lang, rel, options))) for k in width} if len(options) == 3 else set()
                if q not in again or [o for o in options if T.fits(rel, c, o)] != [right]:
                    found.append(f"transfer {at}: options not of one right term: «{q}»")
                    continue
            asked([lines[2], lines[4]], [f"< {said(lang, T.word(lang, T.SORTS[rel][1], right))}.",
                                         f"< {said(lang, t['relations'][rel])}"], at)
        elif head.split(". ", 1)[0] + "." in decides:
            told = re.split(r"(?<=\.) ", head)
            w = decides[told[0]]
            qa = lines[1:]
            # every question answered: two of an alive record, three of a material one
            if len(qa) != (4 if T.DECIDES[w] == "alive" else 6) \
                    or not all(q.startswith("> ") and x.startswith("< ") for q, x in zip(qa[::2], qa[1::2])):
                found.append(f"transfer {at}: not each question answered once: «{text}»")
                continue
            if T.DECIDES[w] == "alive":
                if len(told) != 4 or told[1] not in alive_pairs or not {told[2], told[3]} <= alive_too.keys():
                    found.append(f"transfer {at}: not what the language says: «{head}»")
                    continue
                a, b, trait = alive_pairs[told[1]]
                if trait != w or a not in T.ALIVE or b not in T.NOT_ALIVE:
                    found.append(f"transfer {at}: a thing told alive or not otherwise than the world: «{head}»")
                    continue
                shown = {k: (yes, a if yes else b) for k, yes in (alive_too[s] for s in told[2:])}
                if any((k in T.ALIVE) != yes for k, (yes, _) in shown.items()):
                    found.append(f"transfer {at}: a thing told alive or not otherwise than the world: «{head}»")
                    continue
                for q, answer in zip(qa[::2], qa[1::2]):
                    k, what = does_asked.get(q[2:], (None, None))
                    if k not in shown or what != w:
                        found.append(f"transfer {at}: «{q}» asks of what the text does not tell")
                        continue
                    yes, like = shown[k]
                    want = t["alive_answer"]["yes" if yes else "no"].format(
                        thing=T.the(lang, k), alive=T.alive(lang, k, yes), other=T.the(lang, like))
                    asked([answer], [f"< {said(lang, want)}"], at)
            else:
                if len(told) != 6 or told[1] not in made_with or told[2] not in it_does:
                    found.append(f"transfer {at}: not what the language says: «{head}»")
                    continue
                a, value, material = made_with[told[1]]
                g, shown = it_does[told[2]]
                if T.MADE_OF.get(a) != material or not does(material, shown) or T.gender_of(lang, a) not in g \
                        or T.DECIDES[w] != "material" or does(material, w) != (shown == w) \
                        or shown != science.BEHAVES[material]:
                    found.append(f"transfer {at}: a thing told otherwise than the world holds it: «{head}»")
                    continue
                same = {made_too[x][0]: made_too[x][1] for x in told[3:] if x in made_too}
                like = {feature_too[x][0]: feature_too[x][1] for x in told[3:] if x in feature_too}
                other = {made_with[x][0]: made_with[x][1:] for x in told[3:] if x in made_with}
                if len(same) != 1 or len(like) != 1 or len(other) != 1 or set(same.values()) != {material} \
                        or set(like.values()) != {value} or {v for v, _ in other.values()} != {value} \
                        or material in {m for _, m in other.values()} or len(same.keys() | like.keys() | other.keys()) != 3:
                    found.append(f"transfer {at}: not one thing of the material, one of the feature only and one "
                                 f"of another material: «{head}»")
                    continue
                (k_same,), (k_like,), ((k_other, (_, m_other)),) = same, like, other.items()
                if material not in may_be(k_same) or m_other not in may_be(k_other) or k_like not in T.MAY_BE:
                    found.append(f"transfer {at}: a thing whose material the world holds otherwise: «{head}»")
                    continue
                feature = "color" if value in T.COLORS.get(a, ()) else "size"
                for q, answer in zip(qa[::2], qa[1::2]):
                    k, what = does_asked.get(q[2:], (None, None))
                    if k not in (k_same, k_like, k_other) or T.DECIDES.get(what) != "material" \
                            or (what != "breaks" and (k in T.HOLLOW or a in T.HOLLOW)) \
                            or (shown == "breaks") != (what == "breaks"):
                        found.append(f"transfer {at}: «{q}» asks of what the text does not tell")
                        continue
                    if k == k_like:
                        # «can't tell» only where the materials it may be of answer both ways
                        if {does(m, what) for m in may_be(k)} != {True, False}:
                            found.append(f"transfer {at}: «{q}»: what {k} may be made of answers it one way")
                            continue
                        want = t["cannot"].format(feature=t["features"][feature], decides=t["decides_what"][what])
                    elif k == k_same:
                        want = t["same_answer"]["yes" if does(material, what) else "no"].format(
                            thing=T.the(lang, k), other=T.the(lang, a), so=T.so(lang, k, shown),
                            **{"from": lang.science["materials"][material]["from"]})
                    else:
                        want = t["other_answer"]["yes" if does(m_other, what) else "no"].format(
                            thing=T.the(lang, k), own=T.own(lang, m_other, what),
                            **{"from": lang.science["materials"][m_other]["from"]})
                    asked([answer], [f"< {said(lang, want)}"], at)
        elif head.split(". ", 1)[0] + "." in there:
            first, rest = head.split(". ", 1)
            thing, box, total = there[first + "."]
            if thing not in T.HOLDS[box]:
                found.append(f"transfer {at}: {thing} in a {box}, which holds no such thing: «{head}»")
                continue
            i = next((i for i in people if rest.startswith(T.name(lang, i) + " ")), None)
            g = roster.gender(i) if i is not None else ""
            model = T.name(lang, 0 if g == "m" else 1)
            seen = took(thing, g).get(model + rest[len(T.name(lang, i)):].removesuffix(".")) if i is not None else None
            if seen is None:
                found.append(f"transfer {at}: not what the language says: «{head}»")
                continue
            n, color, other, every = seen
            if n > total or n < 2 or (every and other):
                found.append(f"transfer {at}: more taken out than there are, or too few: «{head}»")
                continue
            if alls.get(lines[1][2:]) != (thing, box, color):
                found.append(f"transfer {at}: «{lines[1]}» asks of what the text does not tell")
                continue
            of = T.slots(lang, thing, box, name=T.name(lang, i), other=T.colored(lang, other, thing) if other else "")
            if other:
                want = t["all_no"]
            elif n == total:
                want = T.by_gender(t["all_yes"], g)
            else:
                want = t["all_unsure"]
            expected = [f"< {said(lang, want.format(**of))}"]
            if n < total:
                nxt = T.by_gender(t["next_ask"], T.gender_of(lang, thing)).format(**of)
                probably = t["next_mixed" if other else "next_same"].format(**of | {"color": T.colored(lang, color, thing)})
                expected += [f"> {said(lang, nxt)}", f"< {said(lang, probably)}"]
            if len(lines) != 2 + len(expected):
                found.append(f"transfer {at}: not the questions the sample raises: «{text}»")
                continue
            asked(lines[2:], expected, at)
        elif head in ruled:
            thing, box, color, most = ruled[head]
            if thing not in T.HOLDS[box]:
                found.append(f"transfer {at}: {thing} in a {box}, which holds no such thing: «{head}»")
                continue
            q = takes.get(lines[1][2:]) if len(lines) == 3 else None
            if q is None or q[:2] != (thing, box):
                found.append(f"transfer {at}: a question of what the rule does not name: «{text}»")
                continue
            if q[3]:
                want = t["only_this"].format(about=T.box(lang, box, "about"))
            else:
                c = T.colored(lang, color, thing)
                want = t["probably"].format(color=c) if most else f"{c}."
            asked([lines[2]], [f"< {said(lang, want)}"], at)
        else:
            found.append(f"transfer {at}: an opening the language does not say: «{head}»")
    return found


def by_lang(check):
    """A check that reads the language alone, as CHECKS calls it."""
    return lambda lang, library, seed: check(lang)


# the check of each record type that is no scenario (`kinds.RECORDS`),
# called with the language, the library and the seed
CHECKS = {
    "arithmetic": sums,
    "clock": by_lang(clocks),
    "calendar": by_lang(calendars),
    "explain": by_lang(explanations),
    "science": by_lang(sciences),
    "measure": by_lang(measures),
    "geography": by_lang(geographies),
    "history": by_lang(histories),
    "grid": by_lang(grids),
    "shape": by_lang(shapes),
    "numbers": by_lang(counted),
    "logic": by_lang(reasoned),
    "unknown": by_lang(lambda lang: chatted(lang, "unknown")),
    "followup": by_lang(lambda lang: chatted(lang, "followup")),
    "form": lambda lang, library, seed: chatted(lang, "form") + instructions(lang, seed),
    "hello": by_lang(lambda lang: chatted(lang, "hello")),
    "known": by_lang(knowing),
    "about": by_lang(abouts),
    "conversation": by_lang(conversing),
    "translate": by_lang(translations),
    "pretend": by_lang(pretends),
    "instruct": by_lang(instructed),
    "relation": by_lang(kinned),
    "sequence": by_lang(ruled),
    "mind": by_lang(minded),
    "episode": by_lang(episodes),
    "predict": by_lang(predicted),
    "steps": by_lang(stepped),
    "estimate": by_lang(estimates),
    "people": by_lang(peopled),
    "figure": by_lang(figures),
    "propername": by_lang(propernames),
    "game": by_lang(lambda lang: boards(lang) + chains(lang) + piles(lang)),
    "program": by_lang(programs),
    "words": lambda lang, library, seed: wordings(lang, library),
    "spelling": by_lang(spellings),
    "symbolic": by_lang(symbolics),
    "application": by_lang(applications),
    "vocabulary": by_lang(vocabularies),
    "access": by_lang(readback.check),
    "transfer": by_lang(transferred),
    "structured": by_lang(structured_check.check),
    "meaning": by_lang(meanings),
    "talk": talks,
}


def fresh(n: int, codes: list[str], only: str = "") -> None:
    """Check fresh pass `n` (`draws.salted`) of every one-pass type a pool draws
    (`training/pool.py` `DRAWN`: every one-pass type but access and structured,
    renewed in training by streams of their own): each record's question is
    answered again from its text, as the release's are."""
    from nsm.core import draws
    from nsm.release import ONE_PASS
    library = Library.load()
    total = 0
    with draws.salted(n):
        for code in codes:
            lang = Language.load(code)
            for kind in ONE_PASS:
                if kind in ("access", "structured") or only not in ("", kind):
                    continue
                problems = CHECKS[kind](lang, library, n)
                total += len(problems)
                if problems:
                    print(f"{code} / {kind} (fresh pass {n})")
                    for problem in problems[:20]:
                        print("   ", problem)
    print("clean" if not total else f"{total} findings")
    raise SystemExit(1 if total else 0)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="")
    ap.add_argument("--scenario", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fresh", type=int, default=0,
                    help="check fresh pass N of the one-pass types instead (core/draws.py), no scenario")
    a = ap.parse_args()
    if a.fresh:
        fresh(a.fresh, [a.lang] if a.lang else Language.available(), a.scenario)
        return

    library = Library.load()
    codes = [a.lang] if a.lang else Language.available()
    names = ([] if a.scenario in RECORDS
             else [a.scenario] if a.scenario else list(library.scenarios))
    total = len(problems := held(library.actions))
    for problem in problems:
        print("   ", problem)
    shared: dict = {}
    for code in codes:
        lang = Language.load(code)
        for name in names:
            if not lang.supports(library.scenarios[name], library.actions):
                continue
            problems = check(lang, library, name, a.seed, shared)
            total += len(problems)
            if problems:
                print(f"{code} / {name}")
                for problem in problems:
                    print("   ", problem)
        for kind in RECORDS:
            if a.scenario in ("", kind):
                problems = CHECKS[kind](lang, library, a.seed)
                total += len(problems)
                if problems:
                    print(f"{code} / {kind}")
                    for problem in problems:
                        print("   ", problem)
    print("clean" if not total else f"{total} findings")
    raise SystemExit(1 if total else 0)


if __name__ == "__main__":
    main()
