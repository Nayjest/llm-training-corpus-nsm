"""Exercise the same chat path as both training entry points."""

from collections import Counter
import itertools
from pathlib import Path
import tempfile
import unittest

import torch

from training import common, data, instructions, tokenizer
from training.model import build
from training.train import chat_phase, optimizer_of


LANGS = ("de", "en", "es", "fr", "pl", "uk")


class Cases(unittest.TestCase):
    def test_seed_balance_and_diversity(self):
        def draw(seed):
            return list(itertools.islice(instructions.cases(LANGS, seed), 6000))

        rows = draw(12)
        self.assertEqual(rows, draw(12))
        self.assertNotEqual(rows, draw(13))
        self.assertEqual(len(set(prompt for _, _, prompt, _ in rows)), len(rows))
        self.assertEqual(Counter(lang for lang, *_ in rows), dict.fromkeys(LANGS, 1000))
        tasks = Counter(task for _, task, _, _ in rows)
        self.assertEqual(len(tasks), 5)
        self.assertEqual(set(tasks.values()), {1200})
        for lang, task, prompt, answer in rows:
            self.assertTrue(answer.endswith("."))
            if answer not in ("A.", "B."):
                self.assertIn(answer[:-1], prompt)
            else:
                self.assertIn(answer + " ", prompt)
            if task == "repeat":
                self.assertIn(answer[0], prompt.splitlines()[-1])

    def test_partition(self):
        for kind in ("number", "name"):
            for i in range(500):
                self.assertEqual(instructions.held_out(kind, i, 999),
                                 instructions.held_out(kind, 999, i))
        for test in (False, True):
            examples = instructions.cases(["en"], 24, testing=test)
            for _, task, prompt, answer in itertools.islice(examples, 1200):
                if task in ("find_number", "repeat"):
                    options = [line[3:] for line in prompt.splitlines() if line.startswith(("A. ", "B. "))]
                    a, b = map(int, options)
                    self.assertEqual(test, instructions.held_out("number", a, b))
                    if task == "find_number":
                        needle = options["AB".index(answer[0])] if answer in ("A.", "B.") else answer[:-1]
                        self.assertIn(needle, " ".join(line for line in prompt.splitlines()
                                                      if not line.startswith(("A. ", "B. "))))

    def test_identity_and_validation(self):
        cfg = {"name": "q", "chat": {"enabled": True}}
        self.assertEqual(common.run_name(cfg), "q")
        cfg["chat"]["instruction_rate"] = .5
        self.assertEqual(common.run_name(cfg), "q-instructions0.5")
        for bad in (1.01, -.1, True, "0.5", float("nan")):
            cfg["chat"]["instruction_rate"] = bad
            with self.assertRaises(ValueError):
                common.run_name(cfg)
        with self.assertRaises(ValueError):
            common.instruction_rate({"chat": {"enabled": False, "instruction_rate": .1}})


class Packing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load("bpe8k-d0.23.0-chat-digits")
        cls.eos = data.eos_id(cls.tok)

    def test_preserve_inputs_and_supervise_only_complete_answers(self):
        seqs = torch.full((120, 512), -1, dtype=torch.int32)
        seqs[:, :100] = self.eos
        seqs[0, :] = self.eos
        seqs[1, :-5] = self.eos
        masks = torch.zeros_like(seqs)
        masks[:, 30:40] = 1
        original, targets = seqs.clone(), masks.clone()
        stats = instructions.insert(seqs, masks, self.tok, self.eos, LANGS, 321, 1)
        self.assertEqual(stats["records"], 118)
        self.assertEqual(set(stats["by_language"]), set(LANGS))
        self.assertTrue(torch.equal(seqs[original >= 0], original[original >= 0]))
        self.assertTrue(torch.equal(masks[original >= 0], targets[original >= 0]))
        self.assertEqual(stats["answer_tokens"], int((masks - targets).sum()))
        self.assertEqual(stats["tokens"], int((seqs != original).sum()))
        for ids, mask in zip(seqs[2:, 100:], masks[2:, 100:]):
            text = self.tok.decode(ids[ids >= 0].tolist(), skip_special_tokens=False)
            reply = self.tok.decode(ids[mask == 1].tolist(), skip_special_tokens=False)
            self.assertTrue(text.endswith(common.END + "\n" + common.EOS))
            self.assertTrue(reply.endswith("." + common.END))
            self.assertEqual(text.split("<|assistant|>\n")[1], reply + "\n" + common.EOS)

    def test_one_update(self):
        cfg = {"model": dict(arch="qwen3", hidden_size=32, layers=1, heads=2, kv_heads=2,
                             head_dim=16, ffn=64, context=128, rope_theta=10000, tie_embeddings=True)}
        t = dict(lr=.001, betas=[.9, .95], weight_decay=.1, clip=1, batch=2, log_every=1)
        recs = data.encode(self.tok, "en", "train", texts=["> Test?\n< Yes."] * 8)
        model = build(cfg, self.tok.get_vocab_size(), self.eos, 0)
        opt = optimizer_of(model, t)
        found = {}
        with tempfile.TemporaryDirectory() as tmp:
            n, tokens = chat_phase(model, opt, recs, self.tok, self.eos, 512, 3, 1, t,
                                   lambda _: .001, Path(tmp) / "metrics.jsonl", 0, 0, 0,
                                   instruction_rate=1, languages=["en"], instruction_stats=found)
        self.assertEqual(n, 1)
        self.assertGreater(found["records"], 0)
        self.assertGreater(tokens, found["answer_tokens"])


if __name__ == "__main__":
    unittest.main()
