"""Reconcile the NSM trace with physical records and shifted targets."""
from types import SimpleNamespace
import unittest

import torch

from training import contrast, data, tokenizer
from training.coverage import Coverage, Rows
from training.train import chat_batches


class CoverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits")
        cls.eos = data.eos_id(cls.tok)
        text = "> Test?\n< Yes."
        cls.recs = data.encode(cls.tok, "en", "train", {text: "dialogue"}, [text] * 1800)

    def test_static_sources(self):
        recs = [SimpleNamespace(type=k) for k in ("branch", "contrast", "dialogue", "talk")]
        self.assertEqual(data.training_sources(recs, False), [recs[0], recs[2], recs[3]])
        self.assertEqual(data.training_sources(recs, True), [recs[0], recs[3]])

    def test_checkpoint_counts_only_consumed_rows(self):
        recs = self.recs[:100]
        inventory = [dict(types={"dialogue": 120, "branch": 1}, groups={"dialogue": {"generated": 125}})]
        all_rows = [*recs, SimpleNamespace(type="branch")]
        published = {"dialogue": 100, "branch": 1, "missing": 2}
        usage = Coverage(inventory, all_rows, recs, published_train=published)
        seqs, _ = data.packed(recs, 64, self.eos, 1, 0, trace=usage.rows)
        usage.stop = 2
        checkpoint = usage.checkpoint()
        self.assertEqual(usage.report()["types"]["dialogue"]["supervised_tokens"],
                         int((seqs[:2, 1:] >= 0).sum()))
        resumed = Coverage(inventory, all_rows, recs, checkpoint, published_train=published)
        trace = resumed.begin(start=2)
        data.packed(recs, 64, self.eos, 1, 0, trace=trace)
        resumed.stop = len(seqs)
        report = resumed.report()
        self.assertEqual(resumed.report(), report)
        self.assertEqual(report["unused"], ["branch", "missing"])
        self.assertEqual(report["types"]["dialogue"], dict(generated=125, published=120,
                         published_train=100, tokenized=100,
                         fit=100, packed=100, trained=100, supervised_tokens=int((seqs[:, 1:] >= 0).sum()),
                         answer_tokens=sum(b-a for r in recs for a, b, _ in r.answers)))

    def test_replacement_offsets_and_step_cap(self):
        usage = Coverage([], [], [])
        block = Rows()
        recs = self.recs[:4]
        data.packed(recs, recs[0].size + 1, self.eos, 1, 0, trace=block)
        block.remap(torch.tensor([0, -1, 2, 3]).numpy())
        usage.rows.extend(block, offset=1)
        usage.rows.remap(torch.tensor([1, 2, 3, 5, 6]).numpy())
        usage.rows.replace([5])
        usage.stop = 4
        d = usage.report()["types"]["dialogue"]
        self.assertEqual((d["packed"], d["trained"]), (2, 1))

    def test_live_padding_matches_the_loss_mask(self):
        usage = Coverage([], [], [])
        pad = contrast.Padding(self.tok, 512, ["en"], 7919, [1], smoke=True, domains=("bind-position",))
        seqs = torch.full((200, 512), -1, dtype=torch.int32)
        seqs[:, 0] = self.eos
        masks = torch.ones_like(seqs)
        pad.fill(seqs, masks, torch.ones(len(seqs), dtype=torch.bool), self.eos, "epoch-1", trace=usage.rows)
        usage.stop = len(seqs)
        d = usage.report()["types"]["contrast"]
        self.assertGreater(d["trained"], 0)
        self.assertEqual(d["trained"], pad.report()["records"])
        self.assertEqual(d["supervised_tokens"], int(((seqs[:, 1:] >= 0) & masks[:, 1:].bool()).sum()))

    def test_chat_after_mix_and_row_replacement(self):
        usage = Coverage([], [], [])
        recipe = dict(each=2, quotas={}, max_share=.8)
        stats = {}
        batches = list(chat_batches(self.recs, self.tok, self.eos, 512, 97, 8, 4,
                                    languages=["en"], dialogue_config=recipe, dialogue_stats=stats,
                                    questions=self.recs[:100], question_share=.15, trace=usage.rows))
        usage.stop = sum(len(ids) for ids, _, _ in batches)
        d = usage.report()["types"]["dialogue"]
        charged = sum(int((t != -100).sum()) for _, t, _ in batches)
        self.assertGreater(d["answer_tokens"], stats["targets"])
        self.assertLess(d["answer_tokens"], charged)
        self.assertEqual(d["supervised_tokens"], d["answer_tokens"])


if __name__ == "__main__":
    unittest.main()
