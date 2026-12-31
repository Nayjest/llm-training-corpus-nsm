"""Source-dependent contrasts and their role reversals."""

from collections import Counter
from dataclasses import replace
from itertools import islice
import re
import unittest

from nsm.contrast import selected
from nsm.core import infer, relation
from nsm.core.contrast import DOMAINS, SPLITS, dependency, families, render, stream
from nsm.core.contrast.read import solve, validate
from nsm.core.contrast.surface import CODES, Surface, words
from nsm.core.contrast.world import f


class Roles(unittest.TestCase):
    def test_past_tense_agrees_with_the_second_player(self):
        trace = dependency.contest(600, 601, "beat").members["001"]
        for code, verbs in (("uk", ("зробив", "зробила")), ("pl", ("wykonał", "wykonała"))):
            for i in range(2):
                view = Surface(code, 1, cast=(1-i, i), order="AB")
                story = dependency.story(view, trace, variant="split")
                self.assertIn(f" {verbs[i]} {view.person('B')['name']}.", story)
                question = view.question(f("starter"))
                self.assertEqual(solve(code, story, question), view.person("B")["name"] + ".")
                with self.assertRaises(ValueError):
                    solve(code, story.replace(verbs[i] + " ", verbs[1-i] + " "), question)

    def test_fronted_elision_and_round_wording(self):
        family = dependency.contest(600, 601, "beat")
        before, after = (family.members[k] for k in ("000", "001"))
        view = Surface("fr", 1, cast=(11, 0), order="AB")
        for trace, start, answer in ((before, "Après qu’Isabelle", "Isabelle."),
                                     (after, "Avant qu’Isabelle", "Pierre.")):
            story = dependency.story(view, trace, variant="front")
            self.assertIn(start, story)
            self.assertNotIn("'", story)
            for version in (story, story.replace("qu’", "qu'")):
                self.assertEqual(solve("fr", version, view.question(f("starter"))), answer)
        view = Surface("es", 1, cast=(3, 0), order="AB")
        self.assertIn("Después de que Ana haga", dependency.story(view, before, variant="front"))
        self.assertIn("Antes jugó Juan.", dependency.story(view, after, variant="split"))
        view = Surface("uk", 1, cast=(17, 15), order="AB")
        for trace in (before, after):
            self.assertIn("Катерина та Ірина", dependency.story(view, trace, variant="closing"))

    def test_default_forms_preserve_gold_and_split(self):
        for code in CODES:
            for split in SPLITS:
                forms = ("base", "front", "split", "ordinal")
                if split == "probe":
                    forms += ("closing",)
                batches = islice(stream(code, "dependency", 7, split), len(forms))
                for form, batch in zip(forms, batches, strict=True):
                    self.assertEqual(batch.surface.form, form)
                    original = render(code, batch.family, 7, reading=batch.surface.reading)
                    self.assertEqual(len(batch.cases), 32)
                    for old, new in zip(original.cases, batch.cases, strict=True):
                        self.assertEqual(replace(new, story=old.story, story_ids=old.story_ids), old)
                        self.assertEqual(new.story == old.story, form == "base")
                        self.assertEqual(old.story.splitlines()[0], new.story.splitlines()[0])
                        if form != "base":
                            self.assertEqual(new.story_ids, old.story_ids - {"coin", "card"})
                        validate(code, new.messages)
                    # Check all single-answer edges, including each polarity of the held-out construction.
                    for pair in batch.pairs():
                        task = pair.left.queries[0].kind
                        changes = task == "winner" or (task == "first_wins") == (pair.axis == "source")
                        self.assertEqual(pair.changed, changes)
                    if split != "probe":
                        with self.assertRaises(ValueError):
                            render(code, batch.family, 7, form="closing")

    def test_probe_repeats_the_same_name_for_opposite_answers(self):
        for code in CODES:
            for split in SPLITS:
                batch = next(stream(code, "dependency", 7, split))
                pairs = [p for p in selected(batch) if p["axis"] == "closing"]
                if split != "probe":
                    self.assertFalse(pairs)
                    continue
                self.assertEqual(sorted(p["changed"] for p in pairs), [False, True])
                changed, = [p for p in pairs if p["changed"]]
                left, right = (changed[k]["messages"] for k in ("left", "right"))
                self.assertNotEqual(left[-1], right[-1])
                lhs, rhs = (x[0]["content"].splitlines() for x in (left, right))
                self.assertEqual(lhs[::2], rhs[::2])
                prefix, ending = lhs[1].split(". ")
                prefix2, beginning = rhs[1].split(". ")
                self.assertEqual(prefix, prefix2)
                self.assertEqual(ending.split()[0], beginning.split()[0])
                # The repeated name is a backreference, not a third free slot.
                other = batch.surface.person("C")["name"]
                forged = prefix + ". " + other + " " + ending.split(" ", 1)[1]
                with self.assertRaises(ValueError):
                    solve(code, lhs[0]+"\n"+forged, lhs[2])

    def test_clock_evidence_combines_with_both_orders(self):
        source = ("In this game, either the first move always wins or the last one always wins. "
                  "Last round, the move at 09:59 beat the one at 10:00.\n")
        for event, expected in (
                ("After Helen makes a move, Matthew makes a move.", "Helen."),
                ("Before Helen makes a move, Matthew makes a move.", "Matthew."),
                ("Helen makes a move. Earlier, Matthew made a move.", "Matthew."),
                ("Helen makes the first move and Matthew makes the last move.", "Helen."),
                ("Helen and Matthew play this round. Matthew opens the round with a move.", "Matthew.")):
            self.assertEqual(solve("en", source+event, "Who wins this round?"), expected)
            self.assertNotEqual(solve("en", source.replace("beat", "lost to")+event, "Who wins this round?"),
                                expected)

    def test_inverse_preserves_order_but_swap_reverses_it(self):
        def earlier(a, b, what):
            facts = relation.known((relation.Fact(a, b, what),))
            return infer.holds(facts, "before", 0, 1)

        self.assertIs(earlier(0, 1, "before"), True)
        self.assertIs(earlier(1, 0, "after"), True)
        self.assertIs(earlier(1, 0, "before"), False)

    def test_only_the_expected_conclusions_change(self):
        # Same words, different roles. Reversing both restores the original fact.
        for code in CODES:
            batch = next(stream(code, "dependency", 17))
            pairs = list(batch.pairs())
            self.assertEqual(len(pairs), 36)
            for p in pairs:
                task = p.left.queries[0].kind
                changes = {"source": {"first_wins", "winner"},
                           "role": {"winner", "starter"}, "condition": {"winner", "starter"}}
                self.assertEqual(p.changed, task in changes[p.axis])
                self.assertEqual(p.left.turns[0][0], p.right.turns[0][0])
                left, right = (c.story.split("\n") for c in (p.left, p.right))
                self.assertEqual(left[0] == right[0], p.axis != "source")
                self.assertEqual(left[1] == right[1], p.axis == "source")
                if p.axis in ("source", "role"):
                    def bag(lines):
                        return Counter(re.findall(r"\d\d:\d\d|\w+", " ".join(lines)))

                    self.assertEqual(bag(left), bag(right))
                if p.axis == "condition":
                    different = sum(a != b for a, b in zip(left[1].split(), right[1].split(), strict=True))
                    self.assertEqual(different, 1)
                edited = p.left.messages
                edited[0] = p.right.messages[0]
                if p.changed:
                    with self.assertRaises(ValueError):
                        validate(code, edited)
                else:
                    validate(code, edited)
            controls = list(batch.controls())
            self.assertEqual({p.axis for p in controls},
                             {"names", "words", "mention", "timed", "object", "context", "wording"})
            for p in controls:
                self.assertEqual(p.changed, p.axis == "names")
                self.assertNotEqual(p.left.messages, p.right.messages)
                validate(code, p.right.messages)

    def test_application_objects_and_exported_layers(self):
        batch = next(stream("en", "dependency", 7, "probe"))
        examples = list(batch.cases) + [pair.right for pair in batch.controls()]
        levels = {"card": 7, "coin": 6, "bell": 7}
        seen = set()
        for case in examples:
            objects = {word for word in levels if word in case.story.split()}
            seen.update(objects)
            self.assertEqual(case.story_ids.intersection(levels), objects)
            record = case.record()
            self.assertEqual(set(record["concepts"]).intersection(levels), objects)
            self.assertEqual(record["layer"], max((levels[w] for w in objects), default=4))
        self.assertEqual(seen, set(levels))

    def test_comparison_paraphrases_replace_direction_words(self):
        for code in CODES:
            forms = words(code)
            for key, inverse in (("earlier", "later"), ("later", "earlier")):
                plain, alternative = forms[key]
                direction = set(plain.split()) - set(forms[inverse][0].split())
                self.assertTrue(direction)
                self.assertTrue(direction.isdisjoint(alternative.split()), (code, key))
        self.assertEqual(words("de")["earlier"][0], "früher als")

    def test_rebinding_changes_the_name_answer(self):
        for code in CODES:
            batch = next(stream(code, "dependency", 47, "probe"))
            pair, = [r for r in selected(batch) if r["axis"] == "names"]
            self.assertTrue(pair["changed"])
            self.assertNotEqual(pair["left"]["messages"][1], pair["right"]["messages"][1])
            for side in ("left", "right"):
                self.assertEqual(pair[side]["queries"], ["winner"])
                validate(code, pair[side]["messages"])
            view = dependency.recast(batch.surface)
            for c in batch.cases:
                if c.queries != (f("winner"),):
                    continue
                trace = batch.family.members[c.member]
                new = view.answer(c.queries[0], trace.answers[c.queries[0]])
                self.assertNotEqual(new, c.turns[0][1])
                self.assertEqual(solve(code, view.story(trace), c.turns[0][0]), new)

    def test_independent_english_round(self):
        # No world is passed to the reader. Both verbs and both directions matter.
        header = "In this game, either the first move always wins or the last one always wins. "
        trial = "This round, Helen puts down a coin earlier than Matthew."
        question = "Who wins this round?"
        source = header + "Last round, the move at 09:59 lost to the one at 10:00."
        text = source + "\n" + trial
        self.assertEqual(solve("en", text, question), "Matthew.")
        self.assertEqual(solve("en", text.replace("lost to", "beat"), question), "Helen.")
        self.assertEqual(solve("en", text.replace("earlier", "later"), question), "Helen.")
        for bad in (trial, text.removeprefix(header), text.replace("09:59", "10:00"),
                    text.replace("09:59", "25:00"), text.replace("earlier than", "beside"),
                    text.replace("Helen", "Matthew"), text + "\n" + trial,
                    source + "\nThis round, Helen plays at 18:02 and Matthew at 18:02."):
            with self.assertRaises(ValueError):
                solve("en", bad, question)

    def test_ownership_and_default_recipe(self):
        self.assertIn("dependency", DOMAINS)
        seen = set()
        for split in SPLITS:
            for family in islice(families("dependency", 29, split), 128):
                _, x, y = family.key
                self.assertLess(x, y)
                self.assertNotIn((x, y), seen)
                seen.add((x, y))
                for verdict in dependency.VERDICTS:
                    mirror = dependency.contest(y, x, verdict)
                    self.assertEqual((mirror.id, mirror.split), (family.id, split))
            for code in CODES:
                batch = render(code, family, 33)
                self.assertEqual({c.split for c in batch.cases}, {split})
        with self.assertRaises(ValueError):
            dependency.contest(60, 60, "beat")

    def test_mixed_practice_keeps_the_same_supervision(self):
        practice = dependency.practice("en", 21)
        baseline = stream("en", "dependency", 21, forms=("base",))
        for expected in ("base", "words", "timed"):
            form, cases = next(practice)
            self.assertEqual(form, expected)
            for old, new in zip(next(baseline).cases, cases, strict=True):
                self.assertEqual(new.split, "train")
                self.assertEqual(replace(new, story=old.story, story_ids=old.story_ids), old)
                ids = old.story_ids - {"coin", "card"} if form == "timed" else old.story_ids
                self.assertEqual(new.story_ids, ids)
                self.assertEqual(old.story == new.story, form == "base")

    def test_the_reader_does_not_consult_the_trace(self):
        batch = next(stream("en", "dependency", 8))
        case = batch.cases[0]
        forged = replace(case, member="unknown", key=(), queries=(), family="wrong")
        validate("en", forged.messages)
        wrong = replace(forged, turns=((case.turns[0][0], "?"),))
        with self.assertRaises(ValueError):
            validate("en", wrong.messages)
