"""Run the actual chat tokenizer, quota mix and shifted targets without model training."""
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

import torch

from nsm.contrast import selected
from nsm.core.contrast import stream
from training import access_pool, audit_contrast, audit_dialogue, check_contrast, common, contrast, data, tokenizer
from training.train import chat_batches


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits")
        cls.eos = data.eos_id(cls.tok)
        cls.cfg = tomllib.loads((Path(__file__).parent/"configs"/"qwen3-l-families.toml").read_text())
        cls.recipe = contrast.options(cls.cfg["chat"], cls.cfg["data"]["languages"])

    def test_control_and_rotation(self):
        cfg = self.cfg
        self.assertEqual(set(access_pool.pins(cfg["data"])), set(contrast.CODES))
        control = deepcopy(cfg)
        del control["chat"]["contrast"]
        self.assertIsNone(contrast.options(control["chat"], contrast.CODES))
        self.assertNotEqual(common.run_name(cfg), common.run_name(control))
        for bad in [dict(each=-1), dict(tokens=0), dict(max_share=2), dict(typo=True)]:
            with self.assertRaises(ValueError):
                contrast.options(dict(enabled=True, contrast={**self.recipe, **bad}), ["en"])

    def test_full_chat_path(self):
        recs = data.encode(self.tok, "en", "train", texts=["> Test?\n< Yes."]*10500)
        recipe = dict(self.recipe, each=1, journal=1, max_share=.98)
        stats, saved = {}, io.StringIO()
        batches = list(chat_batches(recs, self.tok, self.eos, 512, 97, 8, 32, languages=["en", "uk"],
                                    dialogue_config=dict(each=0, max_share=.2), instruction_rate=.1,
                                    contrast_config=recipe, contrast_stats=stats, save=saved))
        self.assertEqual(len(batches), 8)
        self.assertEqual(sum(r["targets"] for r in stats["cells"].values()), stats["targets"])
        self.assertEqual(len(stats["cells"]), 2*(len(contrast.DOMAINS)+1))
        self.assertLessEqual(stats["rows"], stats["row_cap"])
        self.assertLessEqual(stats["occupied_tokens"], recipe["tokens"])
        records = [json.loads(s) for s in saved.getvalue().splitlines()]
        self.assertEqual(len(records), stats["records"])
        self.assertEqual({r["split"] for r in records}, {"train"})
        # The model sees each complete single-question chat including the entire history.
        by_text = {data.chat_layout_text(r["messages"])[0]: r["family"] for r in records}
        self.assertEqual(len(by_text), len(records))
        for ids, targets, _ in batches:
            for row in ids.tolist():
                seen = set()
                for text in self.tok.decode(row, skip_special_tokens=False).split(common.EOS):
                    if text in by_text:
                        family = by_text.pop(text)
                        self.assertNotIn(family, seen)
                        seen.add(family)
        self.assertFalse(by_text)

    def test_matched_replay(self):
        cfg = deepcopy(self.cfg)
        cfg["chat"]["dialogue"]["steps"] = 1
        rows = torch.zeros((32, 511), dtype=torch.int32)
        with patch.object(audit_dialogue, "corpus", return_value=[]) as corpus, \
                patch.object(contrast, "rotation") as rotation, \
                patch.object(audit_dialogue, "chat_batches", return_value=[(rows, rows, 0.)]) as batches:
            for control in (False, True):
                with TemporaryDirectory() as folder:
                    report = audit_dialogue.measure(cfg, 7, Path(folder), replay_control=control)
                self.assertIs(report["replay_control"], control)
                self.assertIs(corpus.call_args.kwargs["rotation"], rotation.return_value)
                self.assertEqual(rotation.call_args.args[1], 7)
                self.assertEqual(batches.call_args.kwargs["contrast_config"], None if control else self.recipe)
            self.assertEqual(rotation.call_count, 2)
        del cfg["chat"]["contrast"]
        with self.assertRaisesRegex(ValueError, "needs a chat.contrast"):
            audit_dialogue.measure(cfg, 7, Path("."), replay_control=True)

    def test_limits_and_corruption(self):
        def mixed(context=512, **change):
            rows = torch.zeros((180, context), dtype=torch.int32)
            stats = {}
            recipe = {**self.recipe, "each": 1, "journal": 0, "max_share": 1, **change}
            ledger = contrast.insert(rows, rows.clone(), list(range(len(rows))), self.tok,
                                     self.eos, 17, ["en"], recipe, stats)
            return rows, ledger, stats
        for small in (dict(tokens=2), dict(max_share=.01), dict(context=10)):
            with self.assertRaises(ValueError):
                mixed(**small)
        rows, ledger, stats = mixed()
        other, _, meta = mixed()
        self.assertTrue(torch.equal(rows, other))
        self.assertEqual(meta, stats)
        self.assertEqual(int((rows[list(ledger)] >= 0).sum()), stats["occupied_tokens"])
        with self.assertRaisesRegex(ValueError, "supervision"):
            contrast.count(ledger, 0, torch.full_like(rows[:, 1:], -100), stats)

    def test_probe_labels_and_exact_pair_scoring(self):
        pairs = list(selected(next(stream("uk", "transfer", 9, "probe"))))
        def oracle(items):
            return [(gold, True) for _, gold in items]
        cells = check_contrast.score(pairs, self.tok, oracle, 512)
        self.assertEqual(sum(c["both"] for c in cells.values()), len(pairs))
        self.assertTrue(any(k.endswith("/same") for k in cells))
        missed = check_contrast.score(pairs, self.tok, oracle, 5)
        self.assertEqual(sum(c["over_budget"] for c in missed.values()), len(pairs))
        for key in ("split", "family"):
            bad = deepcopy(pairs[0])
            bad["left"][key] = "train"
            with self.assertRaises(ValueError):
                check_contrast.inputs(bad, self.tok)
        bad = deepcopy(pairs[0])
        for side in ("left", "right"):
            bad[side]["split"] = "valid"
        with self.assertRaisesRegex(ValueError, "identity"):
            check_contrast.inputs(bad, self.tok)

    @patch.object(common, "records", return_value=[])
    def test_exported_splits(self, published):
        batch = next(stream("en", "transfer", 9))
        with TemporaryDirectory() as folder:
            paths = {part: Path(folder)/part for part in ("train", "valid", "probe")}
            for part in ("valid", "probe"):
                pair = next(selected(next(stream("en", "transfer", 9, part))))
                paths[part].write_text(json.dumps(pair), "utf-8")
            paths["train"].write_text("\n".join(json.dumps(c.record()) for c in batch.cases), "utf-8")
            stats = audit_contrast.audit(paths, self.tok, 512)
            self.assertEqual(stats["standalone"], sum(len(c.turns) == 1 for c in batch.cases))
            published.side_effect = lambda lang, split: [batch.cases[0].text] if split == "valid" else []
            with self.assertRaisesRegex(ValueError, "overlaps"):
                audit_contrast.audit(paths, self.tok, 512)
            paths["train"].write_text(json.dumps(batch.cases[-1].record()), "utf-8")
            with self.assertRaisesRegex(ValueError, "standalone"):
                audit_contrast.audit(paths, self.tok, 512)


if __name__ == "__main__":
    unittest.main()
