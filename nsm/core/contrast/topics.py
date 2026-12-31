"""Index fresh prompts with the release's concept vocabulary, outside release counts."""
from dataclasses import replace
from functools import lru_cache

from nsm import concepts
from nsm.core import logic, mind


# World ids for the particular question, independent of the answer.
ASK = {
    **concepts.MIND_ASKS, **concepts.PREDICT_ASKS,
    "initial": "ask:how_many", "now": "ask:how_many", "total": "ask:how_many",
    "acted": "ask:yesno", "imagined": "ask:would", "pieces": "ask:how_many",
    "left": "ask:left", "right": "ask:right", "was_left": "ask:left", "was_right": "ask:right",
    "position": "ask:where", "direction": "ask:where", "present": "ask:yesno", "departure": "time_point",
    "first_in": "ask:first", "first_out": "ask:first", "last_out": "ask:last",
    "earliest": "ask:first", "first_press": "ask:first", "light": "time_point",
    "cause": "ask:who", "effect": "cause", "without": "ask:would",
    "deduce": "ask:yesno", "seen": "ask:yesno", "begin": "ask:first", "finish": "ask:last",
    "first_wins": "ask:yesno", "starter": "ask:first", "winner": "ask:who",
    "rank": "ask:where", "shift": "ask:where", "giver": "ask:who", "recipient": "ask:who",
    "earlier_runner": "ask:first", "later_runner": "ask:last", "operation": "number",
    "chair": "ask:who", "scribe": "ask:who", "row_rank": "ask:where",
}


def story_ids(domain, trace, view, *, variant="base"):
    first = trace.facts[0]
    if domain == "dependency":
        from .dependency import play
        ids = {"game", "rule", "win", "clock", "before", "after"}
        action = play(view, variant)
        if action and action != "play_times":
            ids.add(action.removeprefix("play_"))
        return ids
    if domain == "journal":
        # The source scene has its own questions. Only its narrative is read.
        return concepts.world_ids(replace(trace.states[0], questions=[])) | {"read", "reader"}
    if domain == "domino":
        return concepts.predict_ids(first.args[0])
    if domain == "logic":
        rec = logic.Record("chain", True, (0, 1), first.args[0], tuple(e.args[0] for e in trace.events))
        return concepts.logic_ids(rec)
    if domain == "belief":
        events = tuple(mind.Event(e.kind, "ABC".index(p), to, where)
                       for e in trace.events for p, where, to in (e.args,))
        return concepts.mind_ids(mind.Record("moved", (0, 1, 2), view.thing, events))
    if domain == "transfer":
        modes = {"plan": "intention", "fulfilled": "intention", "refund": "give_back",
                 "imagine": "imagine"}
        return {"give", "number", view.obj} | {modes[e.kind] for e in trace.events if e.kind in modes}
    if domain == "visit":
        return {"enter", "room", "leave", "clock", "minute"}
    if domain == "space":
        return {"number_line", "left", "right", "move"}
    if domain == "circuit":
        # The existing 'button' card is a fastener.
        return {"press", "lamp", "light", "cause", "clock", "minute"}
    raise ValueError(domain)


@lru_cache(maxsize=4096)
def classify(ids):
    graph = concepts.loaded()
    items = {item for wid in ids for item in graph.says(wid) or ()}
    return tuple(sorted(items)), concepts.level_of(ids, graph)
