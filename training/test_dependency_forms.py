"""Verify exact exposure, tokenization and pre-rotation replay with no model."""
from collections import Counter, defaultdict
from itertools import islice
import unittest

from nsm.core.contrast import dependency, stream
from training import contrast, tokenizer


class EventForms(unittest.TestCase):
    def test_resume_and_budget(self):
        tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits")
        current = contrast.dependency_forms()
        self.assertEqual(current, ("base", "front", "split", "ordinal"))
        self.assertEqual(contrast.dependency_forms({"dependency_forms": current}), current)
        old = contrast.dependency_forms({"contrast_windows": []})
        self.assertEqual(old, ("base",))

        def pack(forms):
            pad = contrast.Padding(tok, 512, ["en"], 7919, [1], domains=("dependency",), forms=forms)
            recipe = dict(pad.recipe, journal=0)
            stats = defaultdict(Counter)
            batches = list(contrast.fresh(tok, 512, ["en"], recipe, 7919, stats))
            self.assertEqual(len(batches), 64)
            self.assertEqual(stats["en/dependency"]["chats"], 2048)
            self.assertEqual(stats["en/dependency"]["singles"], 1536)
            self.assertEqual(stats["en/dependency"]["over_context"], 0)
            return [b for b, _ in batches], stats["en/dependency"]["targets"]

        before, old_targets = pack(old)
        after, new_targets = pack(current)
        self.assertEqual(old_targets, new_targets)
        self.assertEqual(Counter(b.surface.form for b in after), {k: 16 for k in dependency.FORMS})
        legacy = islice(stream("en", "dependency", "7919:en", forms=("base",)), 64)
        for original, a, b in zip(legacy, before, after, strict=True):
            self.assertEqual(original.cases, a.cases)
            self.assertEqual(a.family.id, b.family.id)
            self.assertEqual([c.turns for c in a.cases], [c.turns for c in b.cases])

    def test_checkpoints_without_padding_use_the_original_form(self):
        for missing in (None, (), []):
            self.assertEqual(contrast.dependency_forms({"dependency_forms": missing}), ("base",))
        default = stream("en", "dependency", 0, forms=("base",))
        for batch in islice(stream("en", "dependency", 0, forms=()), 3):
            self.assertEqual(batch.cases, next(default).cases)


if __name__ == "__main__":
    unittest.main()
