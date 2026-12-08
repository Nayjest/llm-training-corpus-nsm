"""python -m unittest nsm.test_packs

The packs are read strictly (`plan.problems`, which `read_packs` runs):
the packs of `nsm/core/packs` have nothing it finds, and each thing it
looks for is found in a small pack written to break it — a misspelt
key, a duplicate, a step whose action its `needs` leaves out, a role
misspelt or left unbound, a `needs` or an `after` that names nothing, a
header of another file, an unknown pack name.
"""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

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


class Packs(unittest.TestCase):

    def found(self, **packs: str) -> list[str]:
        """What `problems` finds in packs written from these texts."""
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in packs.items():
                (Path(tmp) / f"{name}.yaml").write_text(text, encoding="utf-8")
            return problems(Path(tmp))

    def test_the_packs_are_sound(self):
        self.assertEqual(problems(), [])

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
