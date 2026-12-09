"""Group talk: three or four children choose a game.

One says «Давайте грати в м'яч!», half the time after another asked «У
що будемо грати?». Each line after it moves the group:
who agrees, who does not want that game and offers another, who takes
whose side. Then one gives in, or goes home, or someone finds a way for
both games — first one, then the other; or the group sees a child
standing alone and calls them to play. The questions ask about these
dynamics, read from who said what: who proposed the game, who agreed
first, who did not want it, why she changed her mind, why he went home,
whether all the children played.

A group talk is a kind of talk (`talk.KINDS`): told in the same layouts
with the words of the grammar's `talk` part. Its lines are all acts
(`ACTS`); a game is a slot of its own, `{game:inf}` — «грати в м'яч»,
"play ball" — from the grammar's `games`. A word that agrees with
several children takes `{A:key:group}`, the children as `group0`,
`group1`…: «wyszli» with a boy among them, «wyszły» if all are girls.

    from nsm.core import group
    t = group.draw(rng)
    print(talk.render(lang, t, rng))
"""

from __future__ import annotations

import random

from nsm.core.story import PEOPLE_IN_LANGUAGE, Ask, Concept, Entity, Prop, Question

GAMES = ("ball", "doll", "hide_and_seek")
# how the talk goes, and how often: all agree; one gives in; one goes
# home; first one game, then the other; a child alone is called to play
SHAPES = {"agree": 1, "give_in": 1, "leave": 1, "first_then": 1, "call": 1}
# what the children say: one act per line part, the words in the grammar
ACTS = ("what_play", "lets_play", "agree", "me_too", "not_want_play", "rather", "we_want",
        "give_in", "go_home", "first_then", "look_alone", "come_play", "coming")


def draw(rng: random.Random, layout: str = ""):
    """A group talk of a shape drawn by `SHAPES` weights."""
    from nsm.core.talk import HOURS, LAYOUTS, Talk

    shape = rng.choices(list(SHAPES), weights=list(SHAPES.values()))[0]
    n = 4 if shape == "call" else rng.choice((3, 4))
    kids = [Entity(f"K{i}", Concept.PERSON, index)
            for i, index in enumerate(rng.sample(range(PEOPLE_IN_LANGUAGE), n))]
    g, h = (Entity(game, Concept.GAME, object=game) for game in rng.sample(GAMES, 2))
    turns, questions, out = _SHAPES[shape](kids, g, h, rng)
    out = out or kids
    # who proposed, who agreed first, who did not want it: not by the
    # order the children are named in (retrospective 2 E7). Half the time
    # another child asks first what they will play, and the opening names
    # them in a drawn order
    if rng.random() < 0.5:
        asker = rng.choice([k for k in out if k is not turns[0][0]])
        turns = [(asker, [_say(asker, "what_play")]), *turns]
    out = rng.sample(out, len(out))
    played = {g.object, h.object} if shape == "first_then" else {g.object}
    stayed = [k for k in kids if k.key not in {x.key for x in _left(turns)}]
    # «Чи правда, що всі діти домовилися грати в м'яч?» — what they agreed
    # on, not that they played: the talk ends before the game; some game by
    # a draw. Where one says she goes home, «чи діти домовилися…» would
    # count her among them: all of them are asked of
    other = rng.choice(GAMES)
    asked = g if rng.random() < 0.5 else Entity(other, Concept.GAME, object=other)
    if rng.random() < 0.5 or len(stayed) < len(kids):
        questions.append(Question(Ask.YESNO, _of("all_played", kids, game=asked),
                                  yes=asked.object in played and len(stayed) == len(kids)))
    else:
        questions.append(Question(Ask.YESNO, _of("played", stayed, game=asked),
                                  yes=asked.object in played))
    clock = rng.randint(*HOURS[""]), rng.randrange(60)
    return Talk(f"group:{shape}", kids[0], kids[1], turns, questions,
                layout or rng.choice(LAYOUTS), clock, kind="group", people=tuple(out))


def _say(who: Entity, pred: str, **args: Entity) -> Prop:
    return Prop(pred, {"agent": who, **args})


def _of(pred: str, people: list[Entity], **args: Entity) -> Prop:
    """A proposition about several children: `group0`, `group1`…"""
    return Prop(pred, {**args, **{f"group{i}": k for i, k in enumerate(people)}})


def _left(turns) -> list[Entity]:
    return [who for who, said in turns for p in said if p.pred == "go_home"]


def _proposed(kids, g):
    """«Давайте грати в м'яч!» — «Так, давайте!»: the first two lines."""
    a, b = kids[0], kids[1]
    turns = [(a, [_say(a, "lets_play", game=g)]), (b, [_say(b, "agree")])]
    questions = [Question(Ask.WHO, _say(a, "propose_game", game=g), entity=a)]
    return turns, questions


def _agree(kids, g, h, rng):
    """Everyone wants the game: one proposes, the others agree."""
    turns, questions = _proposed(kids, g)
    for k in kids[2:]:
        turns.append((k, [_say(k, "me_too" if k is kids[2] else "agree", game=g)]))
    questions.append(Question(Ask.WHO, _say(kids[1], "agree_first"), entity=kids[1]))
    return turns, questions, None


def _objection(kids, g, h):
    """One does not want the game and offers another; the rest want it."""
    turns, questions = _proposed(kids, g)
    c = kids[2]
    for k in kids[3:]:
        turns.append((k, [_say(k, "me_too", game=g)]))
    turns.append((c, [_say(c, "not_want_play", game=g), _say(c, "rather", game=h)]))
    questions.append(Question(Ask.WHO, _of("not_want_game", [], experiencer=c, game=g),
                              entity=c))
    return turns, questions, c


def _give_in(kids, g, h, rng):
    """«А ми хочемо грати в м'яч» — «Добре, я теж буду».: all the others
    want it, so she changes her mind."""
    turns, questions, c = _objection(kids, g, h)
    others = [k for k in kids if k is not c]
    insists = rng.choice(others[:2])
    turns += [(insists, [_say(insists, "we_want", game=g)]), (c, [_say(c, "give_in", game=g)])]
    questions.append(Question(Ask.WHY, _say(c, "change_mind"),
                              cause=_of("others_want", others, game=g)))
    return turns, questions, None


def _leave(kids, g, h, rng):
    """«Тоді я піду додому»: nobody else wants her game, so she goes."""
    turns, questions, c = _objection(kids, g, h)
    others = [k for k in kids if k is not c]
    insists = rng.choice(others[:2])
    turns += [(insists, [_say(insists, "we_want", game=g)]), (c, [_say(c, "go_home")])]
    questions.append(Question(Ask.WHY, _say(c, "go_home"),
                              cause=_of("others_not_want", others, game=h)))
    return turns, questions, None


def _first_then(kids, g, h, rng):
    """Two want one game, two the other (or one against two): someone
    proposes both, one after the other, and the others agree."""
    a, b = kids[0], kids[1]
    turns = [(a, [_say(a, "lets_play", game=g)])]
    questions = [Question(Ask.WHO, _say(a, "propose_game", game=g), entity=a)]
    against = b if len(kids) == 3 else kids[2]
    if len(kids) == 4:
        turns.append((b, [_say(b, "agree")]))
    turns.append((against, [_say(against, "not_want_play", game=g),
                            _say(against, "rather", game=h)]))
    questions.append(Question(Ask.WHO, _of("not_want_game", [], experiencer=against, game=g),
                              entity=against))
    if len(kids) == 4:                  # the fourth takes her side
        d = kids[3]
        turns.append((d, [_say(d, "me_too", game=h)]))
        questions.append(Question(Ask.WHO, _of("also_want_game", [], experiencer=d, game=h),
                                  entity=d))
    last = turns[-1][0]
    maker = rng.choice([k for k in kids if k is not last and k is not against])
    turns.append((maker, [_say(maker, "first_then", game=g, game2=h)]))
    agreeing = [k for k in kids if k is not maker]
    rng.shuffle(agreeing)
    for k in agreeing[:2]:
        turns.append((k, [_say(k, "agree")]))
    questions.append(Question(Ask.WHO, _say(maker, "propose_both", game=g, game2=h),
                              entity=maker))
    return turns, questions, None


def _call(kids, g, h, rng):
    """Three are together and one stands alone: «Дивіться, Петро сам.» —
    «Петре, ходи гратися з нами!»"""
    a, b, c, d = kids
    turns, questions = _proposed(kids, g)
    turns.append((c, [_say(c, "look_alone", other=d)]))
    caller = rng.choice([a, b])
    group = {f"group{i}": k for i, k in enumerate((a, b, c))}
    turns += [(caller, [Prop("come_play", {"agent": caller, "addressee": d, **group})]),
              (d, [_say(d, "coming")])]
    questions += [Question(Ask.WHO, Prop("be_alone", {"experiencer": d}), entity=d),
                  Question(Ask.WHO, _say(caller, "invite_play", addressee=d), entity=caller)]
    return turns, questions, [a, b, c]


_SHAPES = {"agree": _agree, "give_in": _give_in, "leave": _leave,
           "first_then": _first_then, "call": _call}
