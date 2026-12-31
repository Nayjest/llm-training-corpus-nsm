"""The generator's marks as training targets (training/targets.py):

    python -m unittest training.test_targets
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from nsm import release
from training import common, data, targets, tokenizer

TOKENIZER = "bpe8k-de-en-es-fr-pl-uk-d0.26.0-chat-digits"
CFG = {"targets": {"soft": True, "decision_weight": 64.0}}


class TestConfig(unittest.TestCase):
    def test_config(self):
        self.assertEqual(common.targets_config({}), {})
        self.assertEqual(common.targets_config(CFG), {"soft": True, "decision_weight": 64.0})
        with self.assertRaises(ValueError):
            common.targets_config({"targets": {"weight": 2}})

    def test_a_config_with_targets_has_a_name_of_its_own(self):
        """A run's id names its recipe, so a config that trains targets is named apart
        from the one it adds them to (training/README.md#run-ids)."""
        import tomllib
        names = {}
        for path in (common.HERE / "configs").glob("*.toml"):
            cfg = tomllib.loads(path.read_text(encoding="utf-8"))
            names.setdefault(cfg["name"], set()).add(bool(common.targets_config(cfg)))
        self.assertFalse({n for n, kinds in names.items() if len(kinds) > 1})


class TestLayouts(unittest.TestCase):
    def test_lines_as_variants_read_them(self):
        """Each layout's text is the one `data.variant` encodes, and each line
        of the record stands in it where the map says."""
        for lang in ("uk", "en", "pl"):
            for text in common.records(lang, "train")[::400][:120]:
                rec = data.Record(lang, "train", 0, text, [], [])
                for layout in targets.LAYOUTS:
                    mapped = targets.layout_lines(text, layout, lang)
                    if mapped is None:
                        continue
                    told, lines = mapped
                    with self.subTest(lang=lang, layout=layout, text=text[:60]):
                        self.assertEqual(told, targets._read_as(rec, layout))
                        for i, line in enumerate(text.split("\n")):
                            if i in lines:
                                at, cut = lines[i]
                                self.assertEqual(told[at:at + len(line) - cut], line[cut:])


class TestCodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load(TOKENIZER)
        items = []
        for types in (["pretend"], ["mind"], ["stories"], ["episode"], ["logic"]):
            items += release.closed(types, "uk", 30, [0], marks=True)[:30]
        cls.items = items
        cls.tmp = TemporaryDirectory()
        path = Path(cls.tmp.name) / "uk" / "marks.json.gz"
        cls.counts = targets.write(path, items)
        cls.marks = {"uk": targets.read(path)}
        cls.recs = data.encode(cls.tok, "uk", "train", texts=[i.text for i in items])
        cls.t = targets.Targets(CFG, cls.tok, cls.marks)
        cls.stats = cls.t.prepare(cls.recs)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        data.CODES = None

    def test_everything_placed(self):
        self.assertGreater(self.stats["free placed"], 100)
        self.assertFalse({k for k in self.stats if "unplaced" in k or "unaligned" in k or "untokenized" in k
                          or "off trie" in k or "differs" in k}, self.stats)
        for family in ("pretend:text", "pretend:world", "mind:belief", "episode:counterfactual", "logic:unknown"):
            self.assertIn(f"decision {family}", self.stats)

    def test_a_soft_target_holds_its_own_token(self):
        for rec in self.recs:
            for layout in targets.LAYOUTS:
                got = self.t.codes(rec, layout)
                if got is None:
                    continue
                ids, _ = data.variant(rec, self.tok, layout)
                for k, c in zip(*got):
                    if c >= 2:
                        tokens, probs = self.t.dists[c - 2]
                        self.assertIn(ids[k], tokens.tolist())
                        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
                        self.assertGreater(len(tokens), 1)

    def test_a_decision_token_is_where_the_answer_parts(self):
        """Corpus layout: the decision token covers the first character where
        the answer line and its shortcut differ."""
        for item, rec in zip(self.items, self.recs):
            got = self.t.codes(rec, "corpus")
            if got is None:
                continue
            decisions = sorted(int(k) for k, c in zip(*got) if c == targets.DECISION)
            wanted = []
            lines = rec.text.split("\n")
            starts = [sum(len(l) + 1 for l in lines[:i]) for i in range(len(lines))]
            answers = [i for i, l in enumerate(lines) if l.startswith("< ")]
            for m in item.marks:
                if m.role != "answer":
                    continue
                content = lines[answers[m.answer]][2:]
                c = 0
                while c < min(len(content), len(m.shortcut)) and content[c] == m.shortcut[c]:
                    c += 1
                char = starts[answers[m.answer]] + 2 + min(c, len(content) - 1)
                wanted.append(next(k for k, s in enumerate(rec.starts)
                                   if s <= char < (rec.starts[k + 1] if k + 1 < len(rec.starts) else 10**9)))
            self.assertEqual(decisions, sorted(wanted), rec.text)

    def test_codes_file(self):
        """Codes written to a pool's folder read back the same; a run that asks
        for decisions alone keeps only those."""
        texts = [i.text for i in self.items]
        with TemporaryDirectory() as d:
            first = targets.Targets(CFG, self.tok, self.marks, {"uk": "test"})
            a = data.encode(self.tok, "uk", "train", texts=texts)
            first.prepare(a, Path(d))
            self.assertTrue(first.codes_file(Path(d), "uk").exists())
            again = targets.Targets(CFG, self.tok, self.marks, {"uk": "test"})
            b = data.encode(self.tok, "uk", "train", texts=texts)
            again.prepare(b, Path(d))
            for x, y in zip(a, b):
                for layout in targets.LAYOUTS:
                    cx, cy = first.codes(x, layout), again.codes(y, layout)
                    self.assertEqual(cx is None, cy is None)
                    if cx is not None:
                        self.assertEqual(cx[0].tolist(), cy[0].tolist())
                        for p, q in zip(cx[1].tolist(), cy[1].tolist()):
                            self.assertEqual(p == targets.DECISION, q == targets.DECISION)
                            if p >= 2:
                                self.assertEqual(first.dists[p - 2][0].tolist(), again.dists[q - 2][0].tolist())
            alone = targets.Targets({"targets": {"decision_weight": 64}}, self.tok, self.marks, {"uk": "test"})
            c = data.encode(self.tok, "uk", "train", texts=texts)
            alone.prepare(c, Path(d))
            kept = [int(v) for r in c for layout in targets.LAYOUTS
                    if (got := alone.codes(r, layout)) is not None for v in got[1]]
            self.assertTrue(kept)
            self.assertEqual(set(kept), {targets.DECISION})

    def test_packed_ids_are_the_same(self):
        layouts = {"chat": 0.4, "corpus": 0.4, "plain": 0.2}
        eos = data.eos_id(self.tok)
        plain, _ = data.packed(self.recs, 512, eos, 0, 0, self.tok, layouts)
        data.CODES = self.t
        try:
            coded, _ = data.packed(self.recs, 512, eos, 0, 0, self.tok, layouts)
        finally:
            data.CODES = None
        ids, codes = self.t.split(coded.long())
        self.assertTrue(torch.equal(ids, plain.long()))
        self.assertGreater(int((codes == targets.DECISION).sum()), 10)
        self.assertGreater(int((codes >= 2).sum()), 100)
        self.assertTrue(bool((codes[plain < 0] == 0).all()))


class TestLoss(unittest.TestCase):
    def test_no_codes_is_cross_entropy(self):
        t = targets.Targets(CFG, tokenizer.load(TOKENIZER), {})
        logits, labels = torch.randn(50, 30), torch.randint(0, 30, (50,))
        codes = torch.zeros(50, dtype=torch.long)
        self.assertTrue(torch.allclose(t.loss(logits, labels, codes), F.cross_entropy(logits, labels)))

    def test_decision_and_soft(self):
        t = targets.Targets(CFG, tokenizer.load(TOKENIZER), {})
        t.dists = [(torch.tensor([3, 5]).numpy(), torch.tensor([0.25, 0.75]).numpy())]
        logits = torch.randn(4, 30, requires_grad=True)
        labels = torch.tensor([1, 2, 3, 4])
        codes = torch.tensor([0, targets.DECISION, 2, 0])
        lp = logits.log_softmax(-1)
        want = (-lp[0, 1] - 64 * lp[1, 2] - (0.25 * lp[2, 3] + 0.75 * lp[2, 5]) - lp[3, 4]) / 4
        got = t.loss(logits, labels, codes)
        self.assertTrue(torch.allclose(got, want))
        got.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        # the decision token carries 64 of the 67 units of loss weight here
        self.assertAlmostEqual(t.share(), 64 / 67)
        self.assertIsNone(t.share())
        self.assertEqual(t.meta()["decision_share"], {"main": round(64 / 67, 5)})


if __name__ == "__main__":
    unittest.main()


class TestMorePretend(unittest.TestCase):
    """A run with `[data] pretend_per` and `[targets]` weights the extra records' decisions too."""

    def test_each_extra_record_has_its_contrast_answers(self):
        from nsm.core import pretend
        cfg = {"data": {"pretend_per": 8}}
        found = targets.more_pretend(cfg, "uk")
        self.assertEqual(len(found), len(pretend.more(8)))
        for text, rows in found:
            self.assertEqual(sorted(r[1] for r in rows), ["pretend:text", "pretend:world"])
            self.assertTrue(all(r[0] == "answer" and r[7] for r in rows))
            answers = [line[2:] for line in text.split("\n") if line.startswith("< ")]
            for r in rows:                  # the shortcut is not the record's own answer
                self.assertNotEqual(answers[r[6]], r[7])

    def test_none_without_the_key_or_the_grammar(self):
        self.assertEqual(targets.more_pretend({"data": {}}, "uk"), [])
        self.assertEqual(targets.more_pretend({"data": {"pretend_per": 8}}, "de"), [])


class TestMarksPool(unittest.TestCase):
    def test_a_run_without_a_pool_reads_the_one_fold_pools_marks(self):
        weighted = {"decision_weight": 64.0}
        self.assertEqual(targets.marks_pool({"data": {}, "targets": weighted}), targets.MARKS_POOL)
        self.assertEqual(targets.marks_pool({"data": {"pool": 4}, "targets": weighted}), 4)
        self.assertEqual(targets.marks_pool({"data": {"pool": 4}}), 0)
