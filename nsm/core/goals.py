"""Plots from a goal: the shortest way there through the pack's actions.

A scenario with `goal` gives no steps. It says what the story starts
with (`start`, one of `one_of`, the `vary` branches) and where it ends
(`goal`: facts that must hold), and lists in `needs` the actions a plot
may use. A breadth-first search over those actions finds the shortest
sequence of steps that reaches the goal, so an obstacle in the start
(the thing lies up high, its owner is not kind, the one who wants it is
far away) turns into the steps that get round it, and two obstacles
into a longer plot nobody wrote down.

Equally short plots come out in turn: the moves are shuffled with the
scene's random stream, so after a refusal the owner thinks it over one
time and a friend speaks up another.

The search knows only facts, not amounts: `count` facts and the
counting actions (`move`) are for plots with fixed steps.
"""

from __future__ import annotations

import itertools
import random

from nsm.core.plan import Action, Fact, World

DEPTH = 8           # the longest plot searched for


def plan(world: World, goal: list[Fact], actions: list[Action],
         people: list[str], things: list[str], relations: list[str],
         rng: random.Random) -> list[dict] | None:
    """The steps from this world to the goal, or None if there is no
    way within DEPTH. A step is `{"action": id, role: key, ...}`, the
    form a scenario's own steps take."""
    if _reached(world.facts, goal):
        return []
    keys = {"person": people, "relation": relations}
    moves = [(action, binding) for action in actions
             for binding in _bindings(action, keys, things)]
    start = frozenset(world.facts)
    frontier: list[tuple[frozenset, list]] = [(start, [])]
    seen = {start}
    for _ in range(DEPTH):
        following = []
        for facts, steps in frontier:
            for action, binding in rng.sample(moves, len(moves)):
                after = World(set(facts))
                if not after.can(action, binding):
                    continue
                after.apply(action, binding)
                state = frozenset(after.facts)
                if state in seen:
                    continue
                seen.add(state)
                path = steps + [(action, binding)]
                if _reached(state, goal):
                    return _fill(path, people)
                following.append((state, path))
        frontier = following
    return None


def _reached(facts, goal: list[Fact]) -> bool:
    return all(tuple(f) in facts for f in goal)


def _bindings(action: Action, keys: dict[str, list[str]],
              things: list[str]) -> list[dict[str, str]]:
    """Every way to give the action's roles to the scenario's keys, one
    key per role. A role no fact mentions (whom one goes up to) is left
    open: the search cannot tell its choices apart."""
    roles = [r for r in action.roles if r not in _open(action)]
    choices = [keys.get(action.roles[r], things) for r in roles]
    return [dict(zip(roles, combo)) for combo in itertools.product(*choices)
            if len(set(combo)) == len(combo)]


def _open(action: Action) -> list[str]:
    named = {part for facts in (action.requires, action.forbids, action.add, action.delete)
             for fact in facts for part in fact} | set(action.move)
    return [r for r in action.roles if r not in named]


def _fill(path: list[tuple[Action, dict]], people: list[str]) -> list[dict]:
    """Steps with their open roles given: one goes up to whoever a
    later step deals with — to the owner one then asks, to the one who
    then helps."""
    steps = []
    for i, (action, binding) in enumerate(path):
        step = {"action": action.id, **binding}
        for role in _open(action):
            later = [key for _, b in path[i + 1:] for key in b.values()
                     if key in people and key not in step.values()]
            others = [key for key in people if key not in step.values()]
            step[role] = (later or others)[0]
        steps.append(step)
    return steps
