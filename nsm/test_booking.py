"""Causal effects, generated variety and visible-text replay for bookings."""
from collections import Counter
from dataclasses import replace
import unittest

from nsm import booking, booking_release, booking_text, release
from nsm.booking import Event, Plan, play
from nsm.core import corpus
from nsm.core.realize import Language


class Booking(unittest.TestCase):
    def test_priority_and_later_capacity(self):
        # Four places are already taken. A party of three waits for one more.
        # Only the flexible list can seat two newcomers at this point.
        events = (Event("apply", 0, 4), Event("apply", 1, 3), Event("apply", 2, 2),
                  Event("release", -1, 1), Event("reduce", 0, 2))
        strict, flexible = [play(Plan(6, rule, events)) for rule in (True, False)]
        self.assertEqual(strict[3].wait, ((1, 3), (2, 2)))
        self.assertEqual(flexible[3].wait, ((1, 3),))
        self.assertEqual(strict[4].wait, ((2, 2),))
        self.assertEqual(flexible[4].wait, ((1, 3),))
        for path in (strict, flexible):
            self.assertEqual(path[-1].wait, ())
            self.assertEqual(path[-1].free, 0)
            self.assertEqual(dict(path[-1].booked), {0: 2, 1: 3, 2: 2})

    def test_no_phantom_refunds(self):
        events = (Event("apply", 0, 4), Event("apply", 1, 3), Event("apply", 2, 2))
        for person, free in [(0, 1), (1, 0), (2, 2)]:
            plan = Plan(6, True, events + (Event("withdraw", person),))
            self.assertEqual(play(plan)[-1].free, free)
            for invalid in [Event("withdraw", person), Event("reduce", person, 2),
                            Event("apply", person, 3), Event("reduce", 5, 3)]:
                with self.assertRaises(ValueError):
                    play(replace(plan, events=plan.events + (invalid,)))

    def test_abstract_plans(self):
        owners = {}
        for seed in (0, 71):
            pairs = list(booking.pairs(seed, booking_release.COUNT))
            self.assertEqual(Counter(x[1] for x in pairs), {a: 80 for a in booking.AXES})
            seen, orders = set(), set()
            for key, axis, plans, queries in pairs:
                structures = {p.structure() for p in plans}
                self.assertTrue(seen.isdisjoint(structures))
                seen.update(structures)
                for plan in plans:
                    order = tuple(e.kind for e in plan.events)
                    orders.add(order)
                    self.assertEqual(owners.setdefault(order, key.split), key.split)
                    free = plan.seats
                    for e, state in zip(plan.events, play(plan)[1:], strict=True):
                        if e.kind == "release":
                            free += e.count
                        self.assertEqual(state.free + sum(dict(state.booked).values()), free)
                        self.assertFalse(dict(state.booked).keys() & dict(state.wait).keys())
                if axis == "size":
                    for a, b in zip(plans[0].events, plans[1].events, strict=True):
                        if a != b:
                            self.assertNotEqual(a.person, queries[0][1])
            self.assertGreater(len(orders), 180)

    def test_controls(self):
        labels, counts, sensitive = Counter(), Counter(), Counter()
        for key, _, plans, (changed, control) in booking.pairs(0, booking_release.COUNT):
            for p in plans:
                state = play(p)[-1]
                other = play(replace(p, strict=not p.strict))[-1]

                def answer(s, q):
                    kind, who = q
                    if kind == "free":
                        return s.free
                    return who in dict(s.booked if kind == "booked" else s.wait)

                for i, q in enumerate((changed, control)):
                    sensitive[i] += answer(state, q) != answer(other, q)
                if control[0] == "free":
                    counts[state.free] += 1
                else:
                    labels[key.split] += 1 if answer(state, control) else -1
        self.assertTrue(all(abs(v) <= 4 for v in labels.values()))
        self.assertGreaterEqual(sum(counts.values()), 100)
        self.assertGreaterEqual(len(counts), 4)
        self.assertGreaterEqual(sensitive[0], 250)
        self.assertGreaterEqual(sensitive[1], 100)

    def test_release_and_replay(self):
        previous = None
        for code in Language.available():
            groups = list(booking_release.groups(code, 0))
            body, turn = groups[0][2][0].text.split("\n> ")
            kept, = [s for s in booking_text.words(code)["kept"] if s in body]
            with self.assertRaisesRegex(ValueError, "missing booking terms"):
                booking_text.solve(code, body.replace(kept+" ", ""), turn.splitlines()[0])
            keys = [(p, k) for p, k, _ in groups]
            if previous:
                self.assertEqual(keys, previous)
            previous = keys
            for _, _, items in groups:
                booking_release.validate_group(code, corpus.loads(corpus.dumps(items))[::-1])
            records = []
            counts = release.add_groups(records, groups, release.Held.of(Language.load(code)))
            self.assertEqual(counts["composed"], dict(generated=1742, train=1302, valid=254, probe=186))

    def test_changed_counts_cover_every_axis(self):
        axes, splits = Counter(), Counter()
        for pair, (split, _, rows) in zip(booking.pairs(0, booking_release.COUNT),
                                         booking_release.groups("en", 0), strict=True):
            family, axis, plans, _ = pair
            self.assertEqual(family.split, split)
            original = [f"{body}\n> {q}\n< {a}" for body, turns in booking_text.render("en", pair, 0)
                        for q, a in turns]
            self.assertEqual([r.text for r in rows[:4]], original)
            left, right = (play(p)[-1].free for p in plans)
            if left == right:
                self.assertEqual(len(rows), 4)
                continue
            axes[axis] += 1
            splits[split] += 1
            for item, n in zip(rows[4:], (left, right), strict=True):
                self.assertEqual(item.text.rsplit("\n< ", 1)[1], f"{n}.")
        self.assertEqual(set(axes), set(booking.AXES))
        self.assertEqual(splits, dict(train=171, valid=37, probe=23))

    def test_missing_or_corrupted_seat_change(self):
        rows = next(g for _, _, g in booking_release.groups("uk", 0) if len(g) == 6)
        with self.assertRaisesRegex(ValueError, "missing changed seat count"):
            booking_release.validate_group("uk", rows[:4])
        broken = replace(rows[-1], text=rows[-1].text.rsplit("\n< ", 1)[0] + "\n< 99.")
        with self.assertRaisesRegex(ValueError, "incorrect changed seat count"):
            booking_release.validate_group("uk", [*rows[:-1], broken])

    def test_reject_damaged_records(self):
        _, _, rows = next(booking_release.groups("uk", 5))
        for bad in (rows[:-1], [rows[0], *rows[:-1]],
                    [replace(rows[0], text=rows[0].text+"?"), *rows[1:]]):
            with self.assertRaises(ValueError):
                booking_release.validate_group("uk", bad)
        text, turn = rows[0].text.split("\n> ")
        with self.assertRaises(ValueError):
            booking_text.solve("uk", text + "\n" + text.splitlines()[2], turn.splitlines()[0])
