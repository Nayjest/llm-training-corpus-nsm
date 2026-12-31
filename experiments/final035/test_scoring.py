"""CPU checks for the 0.35.0 study. Mock the GPU-only decoder loop."""

from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiments.final035 import scoring
from training import bench, common


class Tokens:
    def token_to_id(self, name):
        return 2 if name == common.END else None

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return bytes(ids).decode()


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = Path(cls.tmp.name)
        cls.file = cls.out / "access.json"
        scoring.write_inventory(cls.file)
        cls.rows = common.read_json(cls.file)

    def test_inventory(self):
        self.assertEqual(len(set(x["question"] for x in self.rows)), 480)
        self.assertEqual(Counter(x["lang"] for x in self.rows), dict.fromkeys("de en es fr pl uk".split(), 80))
        for lang in {x["lang"] for x in self.rows}:
            binary = [x["gold"] for x in self.rows if x["lang"] == lang and x["op"] == "verify"]
            self.assertEqual(sorted(Counter(binary).values()), [16, 16])
        with self.assertRaisesRegex(ValueError, "access sample"):
            scoring._prompts(self.rows[::-1])

    def test_chat_grading_and_replay(self):
        model = torch.nn.Sequential(torch.nn.Identity())
        model[0].eval()
        items = bench.items()
        answers = [""] * len(items)
        answers[items.index(next(i for i in items if i["lang"] == "en"))] = "under the bed"
        answers.extend(r["gold"] for r in self.rows)

        def greedy(net, encoded, max_new, stops, pad, batch):
            self.assertFalse(net.training)
            self.assertEqual((len(encoded), max_new, stops, pad, batch), (2578, 200, [1, 2], 1, 128))
            self.assertTrue(all(seq[0] == 1 for seq in encoded))
            self.assertTrue(bytes(encoded[0][1:]).decode().endswith("<|assistant|>\n"))
            return [(list(a.encode()), 1 if k == 0 else 2) for k, a in enumerate(answers)]

        with patch.object(scoring, "ACCESS", self.file), patch.object(bench, "_greedy", greedy):
            result = scoring.score(model, Tokens(), 1, self.out)
        self.assertTrue(model.training)
        self.assertFalse(model[0].training)
        self.assertEqual((result["passed"], result["total"], result["ended"]), (1, 2098, 2097))
        self.assertEqual(result["diagnostics"]["bench_count"], dict(passed=0, total=66))
        self.assertEqual(result["diagnostics"]["access_verify"], dict(passed=192, total=192))
        self.assertEqual(result["diagnostics"]["access_concepts"], dict(passed=96, total=96))
        self.assertEqual(scoring.verify(self.out), json.loads(json.dumps(result, allow_nan=False)))
        archive = self.out / scoring.REPLIES
        with gzip.open(archive, "rt", encoding="utf-8") as file:
            packet = json.load(file)
        packet["answers"].pop()
        with gzip.open(archive, "wt", encoding="utf-8") as file:
            json.dump(packet, file)
        with self.assertRaisesRegex(ValueError, "incomplete replies"):
            scoring.verify(self.out)

    def test_generation_failure_restores_model(self):
        model = torch.nn.Identity()
        with patch.object(scoring, "ACCESS", self.file), patch.object(bench, "_greedy", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                scoring.score(model, Tokens(), 1, self.out)
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
