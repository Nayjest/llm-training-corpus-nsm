"""Add controlled waiting-list pairs to the standard composed records."""
from nsm import booking, booking_text, concepts
from nsm.chat import messages_of, system_lines_for
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved


COUNT = 320


def validate_group(code, items):
    """Recover two scenes and two questions each, without relying on record order."""
    rows = {}
    for item in items:
        text, mark, turn = item.text.rpartition("\n> ")
        q, reply, a = turn.partition("\n< ")
        expected = [dict(role="user", content=text+"\n"+q), dict(role="assistant", content=a)]
        if (item.type != "composed" or not mark or not reply
                or messages_of(item.text, system_lines_for(code)) != expected):
            raise ValueError("invalid booking chat")
        if q in rows.setdefault(text, {}):
            raise ValueError("duplicate booking question")
        rows[text][q] = a
    if len(rows) != 2 or len(items) != 4:
        raise ValueError("incomplete booking pair")
    a, b = rows.values()
    if a.keys() != b.keys():
        raise ValueError("booking questions differ")
    order = sorted(a, key=lambda q: a[q] == b[q])
    booking_text.check(code, [(text, [(q, turns[q]) for q in order]) for text, turns in rows.items()])


def groups(code, seed):
    held = reserved(code)
    layer = concepts.level_of(["number", "rule", "ask:yesno"])
    for i, pair in enumerate(booking.pairs(seed, COUNT)):
        family, axis, *_ = pair
        key = f"composed/booking/{family.id}/{i}"
        items = []
        for body, turns in booking_text.render(code, pair, seed):
            for q, a in turns:
                text = f"{body}\n> {q}\n< {a}"
                tags = {"composed:booking", f"intervention:{axis}"}
                items.append(Item("composed", text=text, layer=layer, tags=tags,
                                  draw=f"{key}/{len(items)}"))
        validate_group(code, items)
        if family.split != "probe" and any(held.shows(item) for item in items):
            raise ValueError(f"{code}: reserved surface in {key}")
        yield family.split, key, items
