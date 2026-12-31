"""experiments.prereg: a sealed plan checks, a changed one does not, and the
sign-flip test and its power behave as the rule says.

    python -m unittest experiments.test_prereg
"""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

from experiments import prereg

PLAN = "# A plan\n\n**Primary key.** B − A > 0 over seeds 0–11.\n"


class TestSeal(unittest.TestCase):
    def write(self, tmp: str, text: str) -> Path:
        path = Path(tmp) / "PREREG.md"
        path.write_text(text, encoding="utf-8")
        return path

    def test_a_sealed_plan_checks_and_keeps_its_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, PLAN)
            when = dt.datetime(2026, 12, 30, 9, 0, tzinfo=dt.timezone(dt.timedelta(hours=1)))
            digest = prereg.seal(path, when)
            text = path.read_text(encoding="utf-8")
            first, body = text.split("\n", 1)
            self.assertEqual(body, PLAN)
            self.assertEqual(first, f"sha256 of every line after this one: {digest} · written "
                                    "2026-12-30 09:00+01:00, before any run of this launch")
            self.assertTrue(prereg.check(path)[0])

    def test_a_change_after_sealing_fails_the_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, PLAN)
            prereg.seal(path)
            path.write_text(path.read_text(encoding="utf-8").replace("0–11", "0–9"), encoding="utf-8")
            ok, said = prereg.check(path)
            self.assertFalse(ok)
            self.assertIn("changed after it was sealed", said)

    def test_line_endings_do_not_change_the_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, PLAN)
            prereg.seal(path)
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
            self.assertTrue(prereg.check(path)[0])

    def test_an_unsealed_plan_fails_the_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(prereg.check(self.write(tmp, PLAN))[0])

    def test_sealing_again_replaces_line_one_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, PLAN)
            prereg.seal(path)
            prereg.seal(path)
            self.assertEqual(path.read_text(encoding="utf-8").split("\n", 1)[1], PLAN)


class TestPower(unittest.TestCase):
    def test_the_exact_sign_flip_p(self):
        self.assertEqual(prereg.flip_p([1.0, 1.0, 1.0]), 1 / 8)    # only the observed pattern reaches it
        self.assertEqual(prereg.flip_p([3.0, -1.0]), 2 / 4)          # (3, -1) and (3, 1)

    def test_no_effect_passes_at_the_level_and_a_large_one_always(self):
        self.assertLess(abs(prereg.power(0.0, 1.0, 10, sims=4000) - 0.05), 0.02)
        self.assertGreater(prereg.power(3.0, 1.0, 10, sims=1000), 0.99)

    def test_the_mde_falls_with_more_seeds(self):
        self.assertGreater(prereg.mde(1.0, 6, sims=1000), prereg.mde(1.0, 12, sims=1000))


if __name__ == "__main__":
    unittest.main()
