"""Verify exact exposure, tokenization and pre-rotation replay with no model."""
from collections import Counter, defaultdict
from itertools import islice
import unittest
import torch

from nsm.contrast import extra_pairs
from nsm.core.contrast import dependency, equivalent, stream
from training import check_contrast, contrast, data, tokenizer


class EventForms(unittest.TestCase):
    def test_extra_probe_file_uses_existing_pair_scorer(self):
        tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits")
        pairs = [p for domain in ("dependency", *equivalent.COMPARISONS)
                 for p in extra_pairs(next(stream("uk", domain, 7, "probe")))]
        cells = check_contrast.score(pairs, tok, lambda items: [(gold, True) for _, gold in items], 512)
        self.assertEqual(len(cells), 9)
        self.assertTrue(all(c["both"] == c["pairs"] == 1 for c in cells.values()))

    def test_padding_redraws_both_wording_versions(self):
        tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits")
        eos = data.eos_id(tok)
        cases = []
        for state in ({"dependency_forms": dependency.FORMS}, None):
            def start(checkpoint, completed=()):
                return contrast.Padding(tok, 512, ["en"], 7919, [1, 2, 33],
                                        domains=("space", "visit", "circuit", "dependency"),
                                        forms=contrast.dependency_forms(checkpoint),
                                        wording=contrast.wording_version(checkpoint), completed=completed)

            def fill(pad, count):
                rows = torch.full((count, 512), -1, dtype=torch.int32)
                rows[:, 0] = eos
                mask = torch.zeros_like(rows)
                pad.fill(rows, mask, torch.ones(count, dtype=torch.bool), eos, "test")
                self.assertEqual(pad.history[-1]["targets"], int(mask.sum()))
                return rows, mask

            pad = start(state)
            # The first window is too small for even a single family. Resume
            # after that attempted draw, including all pending chats.
            fill(pad, 1)
            self.assertTrue(pad.pending)
            checkpoint = {"dependency_forms": pad.recipe["dependency_forms"]}
            if state is None:
                checkpoint["contrast_wording"] = pad.recipe["wording"]
            restored = start(checkpoint, pad.history)
            for a, b in zip(fill(pad, 1200), fill(restored, 1200), strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(pad.history, restored.history)
            self.assertFalse(restored.pending)
            cases.append(pad.history[-1])
        self.assertEqual(cases[0]["targets"], cases[1]["targets"])
        self.assertNotEqual(cases[0]["sha256"], cases[1]["sha256"])
        for domain in ("space", "visit", "circuit"):
            self.assertNotIn("reading_not", cases[0]["cells"]["en/"+domain])
            self.assertGreater(cases[1]["cells"]["en/"+domain]["reading_not"], 0)

    def test_resume_and_budget(self):
        tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits")
        current = contrast.dependency_forms()
        self.assertEqual(current, ("base", "front", "split", "ordinal"))
        self.assertEqual(contrast.dependency_forms({"dependency_forms": current}), current)
        old = contrast.dependency_forms({"contrast_windows": []})
        self.assertEqual(old, ("base",))

        def pack(forms, wording):
            pad = contrast.Padding(tok, 512, ["en"], 7919, [1], domains=("dependency",), forms=forms,
                                   wording=wording)
            recipe = dict(pad.recipe, journal=0)
            stats = defaultdict(Counter)
            batches = list(contrast.fresh(tok, 512, ["en"], recipe, 7919, stats))
            self.assertEqual(len(batches), 64)
            self.assertEqual(stats["en/dependency"]["chats"], 2048)
            self.assertEqual(stats["en/dependency"]["singles"], 1536)
            self.assertEqual(stats["en/dependency"]["over_context"], 0)
            return [b for b, _ in batches], stats["en/dependency"]["targets"]

        before, old_targets = pack(old, contrast.wording_version({}))
        after, new_targets = pack(current, contrast.wording_version())
        self.assertEqual(old_targets, new_targets)
        self.assertEqual(Counter(b.surface.form for b in after), {k: 16 for k in dependency.FORMS})
        self.assertEqual(Counter(b.surface.reading for b in after),
                         {None: 32, "first_wins": 8, "first_loses": 8, "last_wins": 8, "last_loses": 8})
        legacy = islice(stream("en", "dependency", "7919:en", forms=("base",), wording=1), 64)
        for original, a, b in zip(legacy, before, after, strict=True):
            self.assertEqual(original.cases, a.cases)
            self.assertEqual(a.family.id, b.family.id)
            self.assertEqual([c.turns for c in a.cases], [c.turns for c in b.cases])

    def test_checkpoints_without_padding_use_the_original_form(self):
        self.assertEqual(contrast.wording_version({"contrast_wording": None}), 1)
        for missing in (None, (), []):
            self.assertEqual(contrast.dependency_forms({"dependency_forms": missing}), ("base",))
        default = stream("en", "dependency", 0, forms=("base",))
        for batch in islice(stream("en", "dependency", 0, forms=()), 3):
            self.assertEqual(batch.cases, next(default).cases)


if __name__ == "__main__":
    unittest.main()
