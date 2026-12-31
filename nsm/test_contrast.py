"""Counterexamples to role, order, state and answer shortcuts in the rendered chat."""
from collections import Counter
from copy import deepcopy
from itertools import islice
import json
import unittest

from nsm.chat import messages_of, system_lines_for
from nsm.concepts import loaded
from nsm.contrast import measure, selected, structure
from nsm.core.contrast import DOMAINS, SPLITS, families, journal, render, stream, world
from nsm.core.contrast.read import solve, validate
from nsm.core.contrast.surface import CODES, GOODS, Surface, noun
from nsm.core.dialogue.split import held
from nsm.core.dialogue.words import spelling
from nsm.core.realize import Language


class Contrast(unittest.TestCase):
    def test_control(self):
        family = world.transfer(3, 3, 2, 1)
        for code, cast, names in [("uk", (50, 1), ("Юра", "Оля")), ("en", (0, 1), ("John", "Mary"))]:
            for order in ("AB", "BA"):
                view = Surface(code, 1, cast=cast, order=order, obj="apple")
                seen = {}
                for c in view.cases(family):
                    chat = messages_of(c.text, system_lines_for(code))
                    self.assertEqual(c.messages, chat)
                    validate(code, chat)
                    if len(c.turns) != 1 or c.queries[0].kind != "now":
                        continue
                    self.assertEqual(chat[0], dict(role="user", content=c.story+"\n"+c.turns[0][0]))
                    self.assertEqual(chat[1]["role"], "assistant")
                    seen[c.member, c.queries[0].args[0]] = chat[1]["content"]
                self.assertIn(names[0], view.story(family.members["given"]))
                self.assertIn(names[1], view.story(family.members["reverse"]))
                for member, expected in dict(given=(1, 5), reverse=(5, 1), planned=(3, 3),
                                             done=(1, 5), returned=(2, 4), imagined=(3, 3)).items():
                    self.assertEqual([seen[member, p] for p in "AB"], [f"{n}." for n in expected])
        for args in [(1, 3, 2, 1), (4, 4, 3, 4), (0, 0, 0, 0)]:
            with self.assertRaises(ValueError):
                world.transfer(*args)

    def test_independent_read(self):
        stem = "John had 3 apples and Mary had 3. "
        for event, total in [("John gave Mary 2.", "1."), ("Mary gave John 2.", "5."),
                             ("John wanted to give Mary 2 but didn't.", "3."),
                             ("John gave Mary 2. Mary gave 1 back to John.", "2.")]:
            self.assertEqual(solve("en", stem+event, "How many does John have now?"), total)
        for bad in ["John gave Mary 5.", "John gave Mary 1. John gave 1 back to Mary.",
                    "John gave Mary 2. Mary gave 3 back to John.", "John gave John 1."]:
            with self.assertRaises(ValueError):
                solve("en", stem+bad, "How many does John have now?")
        with self.assertRaises(ValueError):
            solve("en", stem+"John gave Mary 1.", "How many does Helen have now?")

    def test_single_factor_and_provenance(self):
        base = dict(id="given", factors=dict(direction=False, intention=False))
        bad = dict(id="other", parent="given", factors=dict(direction=True, intention=True))
        for rows in ([base, bad], [base, {**base, "id": "copy", "parent": "given"}]):
            with self.assertRaises(ValueError):
                world.interventions(rows)
        for d in DOMAINS:
            batch = next(stream("en", d, 23))
            example = json.loads(json.dumps(batch.cases[0].record()))
            self.assertEqual(world.Family.from_record(example).key, batch.family.key)
            for key, value in (("domain", ""), ("family", "0"), ("split", "probe")):
                with self.assertRaises(ValueError):
                    world.Family.from_record({**example, key: value})
            with self.assertRaisesRegex(ValueError, "duplicate prompt"):
                measure([batch, batch])

    def test_edited_prompts(self):
        for d in DOMAINS:
            batch = next(stream("uk", d, 2))
            # Keep the entire request and change only the story to the other
            # member. A stale answer must fail only on a consequential edit.
            for changed in (False, True):
                pair = next(p for p in batch.pairs() if p.changed == changed and p.left.member != p.right.member)
                chat = pair.left.messages
                chat[0] = pair.right.messages[0]
                if changed:
                    with self.assertRaises(ValueError):
                        validate("uk", chat)
                else:
                    validate("uk", chat)

    def test_singles_multiturn_and_negatives(self):
        for code in CODES:
            for d in DOMAINS:
                batch = next(stream(code, d, 777))
                singles = set()
                for case in batch.cases:
                    chat = messages_of(case.text, system_lines_for(code))
                    self.assertEqual(case.messages, chat)
                    validate(code, chat)
                    if len(chat) == 2:
                        singles.add((case.story, case.turns[0]))
                    else:
                        for turn in case.turns:
                            self.assertIn((case.story, turn), singles)
                        # No prior answer (even if different) changes what the last question asks.
                        self.assertEqual(solve(code, case.story, chat[-2]["content"]), chat[-1]["content"])
                        broken = deepcopy(chat)
                        broken[-1]["content"] = "?"
                        with self.assertRaises(ValueError):
                            validate(code, broken)
                self.assertEqual(len(singles), sum(len(m.answers) for m in batch.family.members.values()))
                self.assertEqual({p.changed for p in batch.pairs()}, {False, True})
                for p in batch.controls():
                    self.assertEqual(p.changed, d == "dependency" and p.axis == "names")
                    self.assertNotEqual(p.left.messages, p.right.messages)
                    if d == "logic" and p.axis == "mention":
                        head, a, b = p.left.story.rsplit(". ", 2)
                        self.assertEqual(p.right.story, f"{head}. {b} {a}.")

    def test_ownership(self):
        for d in DOMAINS:
            groups = {}
            for split in SPLITS:
                for family in islice(families(d, 9, split), 36):
                    self.assertEqual(family.split, split)
                    self.assertNotIn(family.id, groups)
                    groups[family.id] = split
                    if d == "transfer":
                        self.assertEqual(held(family.key), split != "train")
                a = next(stream("en", d, 9, split))
                b = next(stream("uk", d, 9, split))
                self.assertEqual(a.family.key, b.family.key)
                for row in selected(a):
                    self.assertEqual(row["left"]["family"], row["right"]["family"])
                    self.assertEqual(row["right"]["split"], split)
                self.assertEqual(a.cases, next(stream("en", d, 9, split)).cases)
                self.assertEqual({c.family for c in render("de", a.family, 15).cases}, {a.family.id})
        self.assertEqual(world.transfer(7, 6, 3, 1).id, world.transfer(6, 7, 3, 2, 1).id)
        self.assertEqual(journal.group("false_belief"), journal.group("false_belief_resolved"))

    def test_fixed_world_varied_questions(self):
        family = world.transfer(7, 4, 2, 1)
        depths, wordings, orders, mentions = set(), set(), set(), set()
        for seed in range(60):
            view = Surface("en", seed, cast=(0, 1), obj="pear")
            cases = [c for c in view.cases(family) if c.member == "given"]
            multi = cases[-1]
            depths.add(len(multi.turns))
            orders.add(multi.queries[0])
            wordings.add(view.question(world.f("now", "A")))
            mentions.add(multi.story.index("John") < multi.story.index("Mary"))
        self.assertEqual((len(depths), len(wordings), len(orders), len(mentions)), (4, 3, 5, 2))

    def test_perspective_controls(self):
        for d, axis in (("space", "time"), ("belief", "perspective")):
            batch = next(stream("en", d, 7))
            pairs = [p for p in batch.pairs() if p.axis == axis]
            self.assertEqual({p.changed for p in pairs}, {False, True})
            for p in pairs:
                self.assertEqual(p.left.story, p.right.story)
                self.assertNotEqual(p.left.queries, p.right.queries)

    def test_return_order_changes_access_to_the_last_move(self):
        places = ["bag", "box", "basket", "drawer"]
        family = world.belief(places, [0, 1], 2, return_order=True)
        self.assertEqual(family.key, world.belief(places, [0, 1], 2).key)
        for code in CODES:
            batch = render(code, family)
            pairs = [p for p in batch.pairs() if p.axis == "return_order"]
            self.assertEqual(len(pairs), 14)
            for pair in pairs:
                self.assertEqual(Counter(pair.left.story.split()), Counter(pair.right.story.split()))
                question, = pair.left.queries
                self.assertEqual(pair.changed, question.kind != "where")
                if question.kind == "knows":
                    who, = question.args
                    self.assertEqual(family.members[pair.left.member].answers[question], who == "B")
        with self.assertRaises(ValueError):
            world.belief(places, [0, 1], 2, report=True, return_order=True)

    def test_joint_exit_keeps_the_same_evidence(self):
        family = world.belief(["bag", "box", "basket", "drawer"], [0, 1], 2, return_order=True)
        view = Surface("en", 1, cast=(0, 1, 2))
        for case in view.cases(family):
            joint = "John and Mary left the room."
            self.assertIn(joint, case.story)
            for exits in ("John left the room. Mary left the room.",
                          "Mary left the room. John left the room."):
                for question, answer in case.turns:
                    self.assertEqual(solve("en", case.story.replace(joint, exits), question), answer)
        with self.assertRaises(ValueError):
            solve("en", case.story.replace(joint, "Mary and Mary left the room."), case.turns[0][0])
        for cast, verb, wrong in [((1, 3, 0), "wyszły", "wyszli"), ((1, 0, 3), "wyszli", "wyszły")]:
            case = next(Surface("pl", 1, cast=cast).cases(family))
            self.assertIn(verb, case.story)
            validate("pl", case.messages)
            with self.assertRaises(ValueError):
                solve("pl", case.story.replace(verb, wrong), case.turns[0][0])

    def test_return_move_and_exit_share_one_subject(self):
        family = world.belief(["bag", "box", "basket", "drawer"], [1, 0], 2,
                              absences=[(0, 0, 0)])
        for code in CODES:
            case = next(Surface(code, 1, cast=(0, 1, 2)).cases(family))
            g = Language.load(code).mind
            start = spelling(code, g["back"]["m"].partition(" ")[2].removesuffix("."))
            actions = spelling(code, case.story).split(start + ", ", 1)[1].split(".")[0]
            self.assertEqual(actions.split().count(g["and"]), 1)
            validate(code, case.messages)

    def test_move_preposition_follows_the_object(self):
        family = world.belief(["backpack", "chest", "suitcase", "drawer"], [0, 1], 2,
                              return_order=True)
        view = Surface("uk", 1)
        for thing, prep in [("hat", "в"), ("ball", "у")]:
            view.thing = thing
            case = next(view.cases(family))
            for place in ("рюкзак", "скриню"):
                self.assertIn(f" {prep} {place}.", case.story)
            self.assertIn(" у валізу.", case.story)
            validate("uk", case.messages)

    def test_standard_belief_stream_includes_all_four_interventions(self):
        axes = {axis for family in islice(families("belief", 1), 64)
                for _, _, axis in family.edges}
        self.assertEqual(axes, {"report", "destination", "witness", "return_order"})

    def test_balance(self):
        counts = Counter()
        for d in DOMAINS:
            for family in islice(families(d, 1), 128):
                for trace in family.members.values():
                    for q, a in trace.answers.items():
                        if isinstance(a, bool):
                            counts[q.kind, a] += 1
        for key in ("knows", "acted", "falls", "present"):
            self.assertGreater(counts[key, True], 0)
            self.assertEqual(counts[key, True], counts[key, False])
        for code in CODES:
            batch = next(stream(code, "logic", 55))
            self.assertEqual(sorted(measure([batch])["answers"]["deduce"].values()), [8, 8, 8])

    def test_diversity(self):
        histories = {structure(f) for f in islice(families("belief", 7), 2048)}
        self.assertGreater(len(histories), 1200)
        boards = list(islice(families("domino", 7), 2048))
        fallen = Counter(t.answers[world.f("fallen")] for f in boards for t in f.members.values())
        self.assertGreaterEqual(len(fallen), 6)
        self.assertLess(max(fallen.values()), sum(fallen.values()) * .30)
        last = {t.answers[world.f("last")] for f in boards for t in f.members.values()}
        self.assertTrue({"A", "J"} <= last)

    def test_concepts_from_story_and_question(self):
        graph = loaded()
        for d in DOMAINS:
            batch = next(stream("en", d, 7))
            for c in batch.cases:
                row = c.record()
                self.assertTrue(row["concepts"])
                self.assertEqual(row["layer"], max(graph.levels.get(i, 0) for i in row["concepts"]))
                self.assertTrue(all(graph.says(wid) is not None for wid in c.story_ids))
                if d == "circuit":
                    self.assertIn("lamp", row["concepts"])
                    self.assertNotIn("button", row["concepts"])  # fastener
                if d == "transfer" and c.member == "planned":
                    self.assertIn("intention", row["concepts"])
                self.assertEqual(messages_of(c.text), row["messages"])
            audit = measure([batch])
            self.assertEqual(sum(audit["layers"].values()), audit["first_prompts"])

    def test_visible_dispatch(self):
        with self.assertRaisesRegex(ValueError, "unknown multiline"):
            solve("en", "Unexpected story.\nAnother line.", "Who came in first?")

    def test_durations_follow_names_in_either_order(self):
        arrival = "John came into the room at 09:55 and Mary at 09:53. "
        for stays in ("John stayed for 5 minutes and Mary for 38.",
                      "Mary stayed for 38 minutes and John for 5."):
            self.assertEqual(solve("en", arrival+stays, "Who left first?"), "John.")
        self.assertEqual(solve("en", arrival+"Mary stayed for 5 minutes and John for 38.",
                               "Who left first?"), "Mary.")
        for bad in ("Mary stayed for 5 minutes and Mary for 38.",
                    "John stayed for 5 minutes and Helen for 38.",
                    "John stayed for 5 minutes and Mary for 7.", ""):
            with self.assertRaises(ValueError):
                solve("en", arrival+bad, "Who left first?")

    def test_visit_layout_is_shared_by_the_duration_pair(self):
        visits = world.visit(595, 593, 600, 645, 631, 615)
        for code in CODES:
            orders = set()
            for seed in range(16):
                view = Surface(code, seed, order="AB", cast=(0, 1))
                short, long = (view.story(t) for t in visits.members.values())
                if short.index("09:53") < short.index(" 5"):
                    orders.add(short.index(" 5") < short.index(" 38"))
                    self.assertEqual(short.replace(" 5", " 50"), long)
                    for c in view.cases(visits):
                        validate(code, c.messages)
            self.assertEqual(orders, {False, True})

    def test_visit_and_press_wording(self):
        visits = world.visit(595, 593, 600, 645, 631, 615)
        press = world.circuit(530, 540, 27, 35, 83, 91)
        room = dict(en="room", uk="кімнати", pl="pokoju", de="Zimmer", es="sala", fr="pièce")
        for code in CODES:
            for order in ("AB", "BA"):
                view = Surface(code, 1, order=order, cast=(0, 1))
                for c in view.cases(visits):
                    self.assertEqual(c.story.count(room[code]), 1)
                    self.assertEqual(c.story.index("09:55") < c.story.index("09:53"), order == "AB")
                    validate(code, c.messages)
                for c in view.cases(press):
                    validate(code, c.messages)
                    for word in {"en": ["button"], "es": ["botón"], "fr": ["bouton"]}.get(code, []):
                        self.assertEqual(c.story.count(word), 4)
                    for word in ("натискає", "naciska", "вмикає", "włącza"):
                        self.assertNotIn(word, c.text.split(". ", 1)[-1])

    def test_forms_and_branches(self):
        for code in CODES:
            lang = Language.load(code)
            for good in GOODS:
                for n in range(2, 80):
                    self.assertTrue(noun(lang, good, n))
            batch = journal.sample(code, "day_off", 7)
            self.assertTrue(any(p.axis == "branch" and p.changed for p in batch.pairs()))
            for case in batch.cases:
                validate(code, messages_of(case.text, system_lines_for(code)))
        self.assertEqual(noun(Language.load("uk"), "apple", 21), "яблуко")
        self.assertEqual(noun(Language.load("pl"), "apple", 21), "jabłek")


if __name__ == "__main__":
    unittest.main()
