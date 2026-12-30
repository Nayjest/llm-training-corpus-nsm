"""training.composition: the probe's split and its lookups line up record for
record, and the final shares of a model sum to one in both layouts.

    python -m unittest training.test_composition
"""

from __future__ import annotations

import unittest

import torch

from training import composition, data, tokenizer
from training.model import build

LANGS = ["uk", "de"]          # de has no pretend grammar: no probe


class TestComposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load("bpe8k-d0.23.0-chat-digits")
        cls.eos = data.eos_id(cls.tok)
        cls.comp = composition.sets(cls.tok, LANGS, 512)

    def test_the_split_holds_the_languages_with_pretend(self):
        self.assertEqual(set(self.comp), {("uk", composition.SPLIT)})
        recs = self.comp[("uk", composition.SPLIT)]
        self.assertEqual(len(recs), len(composition.made("uk")))
        self.assertTrue(all(len(r.answers) == 2 for r in recs))      # the text's answer and the world's

    def test_each_lookup_changes_the_first_answer_only(self):
        alts = composition.lookups(self.tok, self.comp)
        recs = {r.index: r for r in self.comp[("uk", composition.SPLIT)]}
        pairs = alts[("uk", composition.LOOKUP)]
        self.assertEqual(len(pairs), sum(len(lookups) for _, lookups in composition.made("uk")))
        for (index, kind), alt in pairs:
            own, other = recs[index].text.split("\n"), alt.text.split("\n")
            self.assertEqual(own[:2] + own[3:], other[:2] + other[3:])
            self.assertNotEqual(own[2], other[2])
            self.assertIn(kind, ("world", "seen"))
        worlds = [i for (i, kind), _ in pairs if kind == "world"]
        self.assertEqual(sorted(worlds), sorted(recs))                # one world's value a record

    def test_the_shares_of_a_model_sum_to_one(self):
        torch.manual_seed(0)
        cfg = {"model": dict(arch="value_gated", hidden_size=32, layers=2, heads=2, kv_heads=2,
                             head_dim=16, ffn=64, context=512, rope_theta=10000, tie_embeddings=True)}
        model = build(cfg, self.tok.get_vocab_size(), self.eos, 0)
        small = {k: v[:24] for k, v in self.comp.items()}
        found = composition.report(model, small, self.tok, self.eos, 512, chat=True)
        self.assertEqual(set(found), {"corpus", "chat"})
        for layout in found.values():
            for lang, shares in layout.items():
                self.assertAlmostEqual(shares["rule"] + shares["world"] + shares["seen"], 1.0)
            self.assertEqual(layout["uk"]["records"], 24)


if __name__ == "__main__":
    unittest.main()
