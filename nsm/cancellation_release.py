"""What does withdrawing one group free up when all places are taken?"""
from functools import cache
import random

from nsm import booking, booking_text, concepts
from nsm.chat import messages_of, system_lines_for
from nsm.core import yamlio
from nsm.core.contrast.world import Family
from nsm.core.corpus import Item
from nsm.core.realize import LANGS


@cache
def words(code):
    data, = yamlio.loads((LANGS / code / "cancellations.yaml").read_text(encoding="utf-8"))
    return data


def statuses(code, person, size, kind):
    fields = booking_text._people(code)[person]
    space = booking_text.words(code)["space"][size - 1]
    return [line.format(**fields, space=space) for line in words(code)[kind]]


@cache
def _reader(code):
    """Index visible statements, without consulting the sampled state or its answer."""
    meanings = {}
    for person in booking_text._people(code):
        for size in range(2, 6):
            for kind in ("confirmed", "pending"):
                for line in statuses(code, person, size, kind):
                    meaning = (person, size, kind)
                    if meanings.setdefault(line, meaning) != meaning:
                        raise ValueError(f"ambiguous booking status: {line}")
    return meanings


def validate_group(code, items):
    """Read both chats, including the question, and recover the same request on both sides."""
    data = words(code)
    requests = set()
    states = set()
    for item in items:
        body, _, answer = item.text.rpartition("\n< ")
        scene, _, question = body.rpartition("\n> ")
        opening, line, action = scene.splitlines()
        who, size, kind = _reader(code).get(line, (None, None, None))
        if (who is None or action not in data["withdraw"] or question not in data["ask"]
                or opening not in data["train"] + data["valid"] + data["probe"]):
            raise ValueError("unrecognized cancellation")
        expected = [dict(role="user", content=scene+"\n"+question),
                    dict(role="assistant", content=f"{size if kind == 'confirmed' else 0}.")]
        if (item.type != "composed" or not answer
                or messages_of(item.text, system_lines_for(code)) != expected):
            raise ValueError("invalid cancellation chat")
        requests.add((opening, who, size, action, question))
        states.add(kind)
    if len(items) != 2 or len(requests) != 1 or len(states) != 2:
        raise ValueError("expected one change of booking status")


def groups(code, seed):
    data = words(code)
    layer = concepts.level_of(["number", "rule"])
    for person in booking_text._people(code):
        for size in range(2, 6):
            family = Family(("withdrawal", person, size), {}, ())
            key = f"composed/cancellation/{family.id}"
            rng = random.Random(f"{key}/{seed}")
            opening = rng.choice(data[family.split])
            action = rng.choice(data["withdraw"])
            question = rng.choice(data["ask"])
            items = []
            for kind in ("confirmed", "pending"):
                line = rng.choice(statuses(code, person, size, kind))
                # All other seats are occupied and stay that way.
                state = booking.State(0) if kind == "pending" else booking.State(size)
                state = state.advance(booking.Event("apply", person, size), True)
                after = state.advance(booking.Event("withdraw", person), True)
                text = f"{opening}\n{line}\n{action}\n> {question}\n< {after.free}."
                items.append(Item("composed", text=text, layer=layer, tags={"composed:cancellation"},
                                  draw=f"{key}/{len(items)}"))
            validate_group(code, items)
            yield family.split, key, items