"""python -m unittest nsm.test_packs

The packs are read strictly (`plan.problems`, which `read_packs` runs):
the packs of `nsm/core/packs` have nothing it finds, and each thing it
looks for is found in a small pack written to break it — a misspelt
key, a duplicate, a step whose action its `needs` leaves out, a role
misspelt or left unbound, a `needs` or an `after` that names nothing, a
header of another file, an unknown pack name, a state without its lines
or a feeling neither good nor bad. The `state` and `pred` records are
read into `plan.laws`, as the questions take them.
"""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nsm.core import plan
from nsm.core.plan import PackError, problems, read_packs
from nsm.core.story import Scenario

GOOD = """\
- pack: {pack}
  about: a test
- action: give
  roles: {{agent: person, patient: thing, recipient: person}}
  requires: [[at, patient, agent]]
  add: [[at, patient, recipient]]
  del: [[at, patient, agent]]
  say: give
- scenario: hand_over
  needs: [give]
  people: [A, B]
  things: {{X: apple}}
  start: [[at, X, A]]
  opening:
    - {{pred: have, args: {{agent: A, patient: X}}}}
  steps:
    - {{action: give, agent: A, patient: X, recipient: B}}
"""
SLEEPY = """\
- state: sleepy
  holds: be_sleepy
  gone: not_sleepy
"""
LAWS = """\
  also_holds: [yawn]
  also_gone: [wake_up]
- pred: feel_calm
  feeling: good
- pred: be_kind
  trait: true
"""
BROKEN_LAWS = """\
- state: sleepy
  holds: be_sleepy
- pred: feel_odd
  feeling: odd
  cause: own
"""


class Packs(unittest.TestCase):

    def found(self, **packs: str) -> list[str]:
        """What `problems` finds in packs written from these texts."""
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in packs.items():
                (Path(tmp) / f"{name}.yaml").write_text(text, encoding="utf-8")
            return problems(Path(tmp))

    def test_the_packs_are_sound(self):
        self.assertEqual(problems(), [])

    def test_a_sequel_needs_its_whole_chain(self):
        def scenarios(*packs):
            return [s["scenario"] for s in read_packs(list(packs))[1]]

        self.assertNotIn("moved_resolved", scenarios("space", "belief"))
        self.assertIn("moved_resolved", scenarios("space", "belief", "places"))

    def test_a_missing_action_names_its_pack_and_the_path_to_it(self):
        reasons = {}
        read_packs(["space", "belief"], unavailable=reasons)
        self.assertEqual(reasons["moved_resolved"],
                         "moved_resolved -> moved_while_away -> leave (places), come_back (places)")

    def test_only_the_cli_exits_on_a_bad_selection(self):
        from nsm.__main__ import build, main

        for kind, packs in (("moved_resolved", ["space", "belief"]),
                            ("christmas_carols", None), ("define", None),
                            ("unknown_kind", None), ("stories", ["unknown_pack"])):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError) as caught:
                    build([kind], "en", 1, 99, 0, packs=packs)
                argv = ["nsm", "--lang", "en", "--types", kind, "--print"]
                if packs:
                    argv += ["--packs", ",".join(packs)]
                with patch("sys.argv", argv), self.assertRaises(SystemExit) as exit_:
                    main()
                self.assertEqual(exit_.exception.code, str(caught.exception))

    def test_a_sequel_can_only_narrow_the_earlier_languages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.yaml").write_text(
                "- scenario: first\n  people: [A]\n  langs: [uk, en]\n"
                "- scenario: second\n  people: [A]\n  after: first\n"
                "- scenario: third\n  people: [A]\n  after: second\n  langs: [uk, pl]\n"
                "- scenario: last\n  people: [A]\n  after: third\n  langs: [pl]\n",
                encoding="utf-8")
            _, scenarios, _ = read_packs(root=root)
        self.assertEqual([(s["scenario"], s["langs"]) for s in scenarios],
                         [("first", ["uk", "en"]), ("second", ["uk", "en"]), ("third", ["uk"])])

    def test_a_missing_pack_drops_even_a_sequels_sequel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.yaml").write_text(GOOD.format(pack="a"), encoding="utf-8")
            (root / "b.yaml").write_text(
                "- scenario: last\n  people: [A]\n  after: next\n"
                "- scenario: next\n  people: [A]\n  after: hand_over\n"
                "- scenario: alone\n  people: [A]\n", encoding="utf-8")
            self.assertEqual([s["scenario"] for s in read_packs(["b"], root)[1]], ["alone"])
            self.assertEqual([s["scenario"] for s in read_packs(["b", "a"], root)[1]],
                             ["last", "next", "alone", "hand_over"])

    def test_cycles_name_the_path_before_any_story_runs(self):
        found = self.found(a="- scenario: first\n  people: [A]\n  after: second\n"
                             "- scenario: second\n  people: [A]\n  after: first\n")
        self.assertEqual(found, ["packs/a.yaml:1: `after` cycle: first -> second -> first"])
        self.assertEqual(self.found(a="- scenario: solo\n  people: [A]\n  after: solo\n"),
                         ["packs/a.yaml:1: `after` cycle: solo -> solo"])

    def test_a_sound_pack_reads(self):
        self.assertEqual(self.found(a=GOOD.format(pack="a")), [])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.yaml").write_text(GOOD.format(pack="a"), encoding="utf-8")
            actions, scenarios, chosen = read_packs(root=Path(tmp))
        self.assertEqual((list(actions), [s["scenario"] for s in scenarios], chosen),
                         (["give"], ["hand_over"], ["a"]))

    def test_a_misspelt_key_is_found(self):
        found = self.found(a=GOOD.format(pack="a").replace("requires:", "requries:")
                           .replace("{pred: have,", "{pred: have, tence: past,")
                           .replace("  needs:", "  vary: [{of: [hungry, A]}]\n  needs:"))
        self.assertTrue(any("packs/a.yaml:3: action give has `requries`" in f for f in found), found)
        self.assertTrue(any("an opening line of hand_over has `tence`" in f for f in found), found)
        self.assertTrue(any("a `vary` branch of hand_over has `of`" in f for f in found), found)

    def test_a_duplicate_is_found(self):
        found = self.found(a=GOOD.format(pack="a"), b=GOOD.format(pack="b"))
        self.assertIn("packs/b.yaml:3: action give again; the first is at packs/a.yaml:3", found)
        self.assertIn("packs/b.yaml:9: scenario hand_over again; the first is at packs/a.yaml:9",
                      found)

    def test_a_step_its_needs_leave_out_is_found(self):
        found = self.found(a=GOOD.format(pack="a").replace("needs: [give]", "needs: [take]"))
        self.assertIn("packs/a.yaml:9: scenario hand_over needs take, which no pack has", found)
        self.assertIn("packs/a.yaml:9: a step of hand_over takes give, which its `needs` leaves out",
                      found)

    def test_steps_alone_supply_the_required_actions(self):
        source = GOOD.format(pack="a").replace("  needs: [give]\n", "")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            action, scenario = source.split("- scenario:")
            (root / "a.yaml").write_text(action, encoding="utf-8")
            (root / "b.yaml").write_text("- scenario:" + scenario, encoding="utf-8")
            self.assertNotIn("needs", plan._catalog(root).packs["b"][0])
            self.assertEqual(read_packs(["b"], root)[1], [])
            record, = read_packs(root=root)[1]
            self.assertEqual(record["needs"], ["give"])
        # A draft in the explorer can go straight to Scenario.of.
        del record["needs"]
        record["steps"] = [{"action": name} for name in ("give", "take", "give")]
        self.assertEqual(Scenario.of(record).needs, ["give", "take"])

    def test_scripted_packs_have_one_source_for_required_actions(self):
        for rows in plan._catalog(plan.PACKS).packs.values():
            for record in rows:
                if "scenario" in record and not record.get("goal") and "needs" in record:
                    used = {step["action"] for step in record.get("steps", ())}
                    self.assertTrue(set(record["needs"]) - used, record["scenario"])

    def test_an_explicit_empty_list_and_a_goal_without_actions_fail(self):
        found = self.found(a=GOOD.format(pack="a").replace("needs: [give]", "needs: []"))
        self.assertTrue(any("its `needs` leaves out" in f for f in found), found)
        found = self.found(a="- scenario: reach\n  people: [A]\n  goal: [[near, A]]\n")
        self.assertIn("packs/a.yaml:1: goal scenario reach has no actions in `needs`", found)

    def test_a_role_misspelt_or_unbound_is_found(self):
        found = self.found(a=GOOD.format(pack="a").replace("recipient: B}", "recepient: B}"))
        self.assertTrue(any("gives give `recepient`, no role of it" in f for f in found), found)
        self.assertTrue(any("leaves give's `recipient` unbound" in f for f in found), found)

    def test_names_of_nothing_are_found(self):
        found = self.found(a=GOOD.format(pack="b").replace("  needs:", "  after: lost\n  needs:")
                           .replace("{action: give,", "{action: hand,"))
        self.assertIn("packs/a.yaml:1: the header names pack b, the file is a", found)
        self.assertIn("packs/a.yaml:9: scenario hand_over comes after lost, which no pack has", found)
        self.assertIn("packs/a.yaml:9: a step of hand_over takes hand, which no pack has", found)

    def test_the_loader_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.yaml").write_text(GOOD.format(pack="a").replace("say:", "sya:"),
                                              encoding="utf-8")
            with self.assertRaisesRegex(PackError, "no such pack: b; there are a"):
                read_packs(["b"], Path(tmp))
            with self.assertRaisesRegex(PackError, "action give has `sya`"):
                read_packs(root=Path(tmp))

    def test_states_and_preds_are_checked(self):
        found = self.found(a=GOOD.format(pack="a") + BROKEN_LAWS,
                           b="- pack: b\n  about: a test\n" + SLEEPY)
        self.assertIn("packs/a.yaml:18: state sleepy has no `gone`", found)
        self.assertIn("packs/a.yaml:20: pred feel_odd is a feeling neither good nor bad", found)
        self.assertTrue(any("packs/a.yaml:20: pred feel_odd has `cause`" in f for f in found), found)
        self.assertIn("packs/b.yaml:3: state sleepy again; the first is at packs/a.yaml:18", found)

    def test_the_laws_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.yaml").write_text(GOOD.format(pack="a") + SLEEPY + LAWS, encoding="utf-8")
            self.assertEqual(problems(Path(tmp)), [])
            laws = plan.laws(Path(tmp))
        self.assertEqual(laws.body, {"sleepy": ("be_sleepy", "not_sleepy")})
        self.assertEqual(set(laws.said), {"be_sleepy", "not_sleepy", "yawn", "wake_up"})
        self.assertEqual(laws.gone, {"not_sleepy", "wake_up"})
        self.assertEqual((laws.polarity, laws.traits), ({"feel_calm": True}, {"be_kind"}))

    def test_the_states_of_the_packs(self):
        # what the questions read: a need as said and its opposite; a
        # line of two needs; a feeling good, bad or neither
        laws = plan.laws()
        self.assertEqual(laws.body["thirsty"], ("want_drink", "not_want_drink"))
        self.assertEqual(set(laws.said["want_eat_drink"]), {"hungry", "thirsty"})
        self.assertIn("get_fired", laws.gone)
        self.assertEqual((laws.polarity["feel_relieved"], laws.polarity["feel_angry"]), (True, False))
        self.assertNotIn("feel_surprised", laws.polarity)
        self.assertIn("feel_surprised", laws.own_cause)

    def test_the_keys_are_the_fields(self):
        # a field added to Scenario, Action or Entails is a key the loader
        # must let through, and a key it lets through is a field
        def fields(cls, renamed):
            return {renamed.get(f.name, f.name) for f in dataclasses.fields(cls)} - {None}
        self.assertEqual(set(plan.SCENARIO), fields(Scenario, {"id": "scenario", "pack": None}))
        self.assertEqual(set(plan.ACTION), fields(plan.Action, {"id": "action", "delete": "del"}))
        self.assertEqual(set(plan.ENTAILED), fields(plan.Entails, {}))


if __name__ == "__main__":
    unittest.main()
