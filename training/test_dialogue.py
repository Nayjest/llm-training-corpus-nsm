"""Full-row integration, masks and one real CPU optimiser step."""
from collections import defaultdict
from itertools import islice
from pathlib import Path
import tempfile
import tomllib
import unittest

import torch

from training import check_dialogue, common, data, dialogue, tokenizer
from training.model import build
from training.train import chat_batches, chat_phase, optimizer_of


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load("bpe8k-d0.23.0-chat-digits")
        cls.eos = data.eos_id(cls.tok)
        cls.recs = data.encode(cls.tok, "en", "train", texts=["> Test?\n< Yes."] * 1800)

    def test_profile(self):
        cfg = tomllib.loads(Path(__file__).with_name("configs").joinpath("experiments", "dialogue", "l-dialogue.toml").read_text())
        d = dialogue.options(cfg["chat"], cfg["data"]["languages"])
        self.assertGreaterEqual(d["each"], 2000)
        self.assertIn("dialogue", common.run_name(cfg))
        self.assertIsNone(dialogue.options({}, ["en"]))
        for bad in [{"quotas": {"when": 2}}, {"steps": 0}, {"max_share": 2}, {"each": -1}, {"typo": 1}]:
            with self.assertRaises(ValueError):
                dialogue.options(dict(enabled=True, dialogue={**d, **bad}), ["en"])

    def test_shifted_targets_and_quota(self):
        recipe = dict(each=3, quotas={"reverse": 5, "what_if": 0}, max_share=.8)

        def pack():
            stats = {}
            rows = list(chat_batches(self.recs, self.tok, self.eos, 512, 97, 8, 4,
                                     languages=["en", "uk"], dialogue_config=recipe, dialogue_stats=stats))
            return rows, stats

        rows, stats = pack()
        again, other = pack()
        self.assertEqual(stats, other)
        self.assertTrue(all(torch.equal(a, b) and torch.equal(x, y)
                            for (a, x, _), (b, y, _) in zip(rows, again, strict=True)))
        self.assertEqual(stats["records"], 2 * (8*3 + 5))
        self.assertEqual(stats["cells"]["uk/reverse"]["records"], 5)
        self.assertNotIn("en/what_if", stats["cells"])
        self.assertLess(stats["focal_targets"], stats["targets"])
        self.assertLessEqual(stats["share"], .8)
        ends = total = 0
        for ids, labels, _ in rows:
            keep = labels != -100
            self.assertTrue(torch.equal(ids[:, 1:][keep], labels[keep]))
            for tokens, mask in zip(ids, keep):
                if "Test?" in self.tok.decode(tokens.tolist()):
                    continue
                text = self.tok.decode(tokens.tolist(), skip_special_tokens=False)
                expected = "".join(turn.split(common.END)[0]+common.END
                                   for turn in text.split("<|assistant|>\n")[1:])
                learned = self.tok.decode(tokens[1:][mask].tolist(), skip_special_tokens=False)
                self.assertEqual(learned, expected)
                total += int(mask.sum())
                ends += learned.count(common.END)
        self.assertEqual(total, stats["targets"])
        self.assertEqual(ends, sum(int(n)*count for c in stats["cells"].values()
                                   for n, count in c["turns"].items()))

    def test_matched_replay(self):
        stats = {}
        rows = list(chat_batches(self.recs, self.tok, self.eos, 512, 97, 8, 4,
                                 languages=["en"], dialogue_config=dict(each=0, max_share=.5),
                                 dialogue_stats=stats))
        self.assertEqual(len(rows), 8)
        self.assertEqual(stats["total_rows"], 32)
        self.assertEqual(stats["targets"], 0)

    def test_underbudget_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "exceed"):
            list(chat_batches(self.recs, self.tok, self.eos, 512, 3, 1, 1, languages=["en"],
                              dialogue_config=dict(each=1, max_share=.5), dialogue_stats={}))

    def test_truncation_is_never_used(self):
        with self.assertRaisesRegex(ValueError, "cannot fill"):
            list(dialogue.fresh(self.tok, 8, 7, ["en"], {"each": 1},
                                defaultdict(dialogue.Cell), None))

    def test_probe_scores_only_the_indexed_reply(self):
        pairs = [[case.record() for case in pair] for pair in
                 islice(dialogue.stream("en", "clarify", 3, testing=True, contrast=True), 2)]
        for pair in pairs:
            for row, (ids, expected) in zip(pair, check_dialogue.inputs(pair, self.tok), strict=True):
                prompt = self.tok.decode(ids, skip_special_tokens=False)
                self.assertEqual(prompt.count(common.ROLE_TOKENS["user"]), row["focus"]+1)
                self.assertEqual(expected, row["messages"][2*row["focus"]+1]["content"])
        result = check_dialogue.score(pairs, self.tok, lambda batch: [(s, True) for _, s in batch])
        self.assertEqual(result["en/clarify"]["both"], 2)
        flat = check_dialogue.score(pairs, self.tok, lambda batch: [("?", True)] * len(batch))
        self.assertEqual(flat["en/clarify"]["unchanged"], 2)
        self.assertEqual(flat["en/clarify"]["both"], 0)

    def test_real_update_with_legacy_instructions(self):
        cfg = {"model": dict(arch="value_gated", hidden_size=32, layers=2, heads=2, kv_heads=2,
                             head_dim=16, ffn=64, context=512, rope_theta=10000, tie_embeddings=True)}
        t = dict(lr=.001, betas=[.9, .95], weight_decay=.1, clip=1, batch=8, log_every=1)
        model = build(cfg, self.tok.get_vocab_size(), self.eos, 0)
        opt = optimizer_of(model, t)
        initial = model.lm_head.weight.clone().detach()
        stats, old = {}, {}
        recs = data.encode(self.tok, "en", "train", texts=["> " + "test " * 275 + "\n< Yes."] * 8)
        with tempfile.TemporaryDirectory() as tmp:
            n, tokens = chat_phase(model, opt, recs, self.tok, self.eos, 512, 3, 1, t,
                                   lambda _: .001, Path(tmp) / "metrics.jsonl", 0, 0, 0,
                                   instruction_rate=1, languages=["en"], instruction_stats=old,
                                   dialogue_config=dict(each=1, max_share=.9), dialogue_stats=stats)
        self.assertEqual(n, 1)
        self.assertEqual(stats["records"], 10)
        self.assertGreater(old["records"], 0)
        self.assertGreater(tokens, stats["targets"] + old["answer_tokens"])
        self.assertFalse(torch.equal(model.lm_head.weight, initial))
