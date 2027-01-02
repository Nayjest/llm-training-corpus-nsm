"""Add controlled waiting-list pairs to the standard composed records."""
import random

from nsm import booking, booking_text, concepts
from nsm.chat import messages_of, system_lines_for
from nsm.core.corpus import Item


COUNT = 320


def validate_group(code, items):
    """Recover both scenes and check the seat change independently of record order."""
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
    if len(rows) != 2 or len(items) not in (4, 6):
        raise ValueError("incomplete booking pair")
    a, b = rows.values()
    if a.keys() != b.keys():
        raise ValueError("booking questions differ")
    free = booking_text.words(code)["free"]
    counts = [booking_text.solve(code, text, free[0]) for text in rows]
    if counts[0] != counts[1]:
        # A change in the count adds a third question. The original control
        # is still required, even when the status and the number both change.
        questions = a.keys() & set(free)
        if len(questions) != 1 or len(a) != 3:
            raise ValueError("missing changed seat count")
        question, = questions
        if [turns.pop(question) for turns in rows.values()] != counts:
            raise ValueError("incorrect changed seat count")
    order = sorted(a, key=lambda q: a[q] == b[q])
    booking_text.check(code, [(text, [(q, turns[q]) for q in order]) for text, turns in rows.items()])


def groups(code, seed):
    layer = concepts.level_of(["number", "rule", "ask:yesno"])
    for i, pair in enumerate(booking.pairs(seed, COUNT)):
        family, axis, plans, _ = pair
        key = f"composed/booking/{family.id}/{i}"
        items = []
        rows = booking_text.render(code, pair, seed)

        def append(body, q, a):
            text = f"{body}\n> {q}\n< {a}"
            tags = {"composed:booking", f"intervention:{axis}"}
            items.append(Item("composed", text=text, layer=layer, tags=tags,
                              draw=f"{key}/{len(items)}"))

        for body, turns in rows:
            for q, a in turns:
                append(body, q, a)
        # Append rather than interleave to preserve the original four draw IDs.
        counts = [booking.play(p)[-1].free for p in plans]
        if counts[0] != counts[1]:
            _, salt = booking_text.cast(code, pair, seed)
            question = random.Random("vacancies/" + salt).choice(booking_text.words(code)["free"])
            for (body, _), n in zip(rows, counts, strict=True):
                append(body, question, f"{n}.")
        validate_group(code, items)
        yield family.split, key, items
