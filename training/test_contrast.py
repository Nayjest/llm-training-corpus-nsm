"""Run the actual chat tokenizer, quota mix and shifted targets without model training."""
from collections import Counter
from copy import deepcopy
import io
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

import torch

from nsm.contrast import selected
from nsm.core.contrast import binding, panels, stream
from training.chat import trained_layout
from training import instructions
from training import access_pool, audit_contrast, audit_dialogue, check_contrast, common, contrast, data, tokenizer
from training.train import chat_batches, chat_target


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits")
        cls.eos = data.eos_id(cls.tok)
        cls.cfg = tomllib.loads((Path(__file__).parent/"configs"/"experiments"/"contrast"/"l-families.toml").read_text())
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
                contrast.options(dict(enabled=True, contrast={**cfg["chat"]["contrast"], **bad}), ["en"])

    def test_fixed_replay_keeps_the_original_domain_order_and_quotas(self):
        original = ("transfer", "visit", "space", "circuit", "belief", "domino", "logic")
        expected = [("en", domain, self.recipe["each"]) for domain in original]
        expected.append(("en", "journal", self.recipe["journal"]))
        self.assertEqual(list(contrast.quotas_for(["en"], self.recipe)), expected)

    def test_padding_domains_follow_the_checkpoint_even_before_the_first_window(self):
        previous = (*contrast.BASE_DOMAINS, *panels.TRAIN)
        for state, expected in [(None, 5358), ({"contrast_windows": []}, 2880),
                                ({"contrast_domains": ()}, 2880), ({"contrast_domains": None}, 2880),
                                ({"contrast_domains": contrast.BASE_DOMAINS}, 3264),
                                ({"contrast_domains": previous}, 4902),
                                ({"contrast_domains": contrast.DOMAINS}, 5358)]:
            pad = contrast.Padding(self.tok, 512, contrast.CODES, 7919, [1],
                                   domains=contrast.padding_domains(state))
            self.assertEqual(pad.total, expected)
            self.assertEqual("dependency" in pad.recipe["domains"], expected >= 3264)
            self.assertEqual("panel-one" in pad.recipe["domains"], expected >= 4902)
            self.assertEqual("bind-position" in pad.recipe["domains"], expected == 5358)

    def test_panels_interleave_with_original_draw(self):
        def order(domains):
            recipe = dict(each=64, journal=32, domains=domains)
            quotas = {lang+"/"+task: n for lang, task, n in contrast.quotas_for(contrast.CODES, recipe)}
            return list(contrast.draw_order(quotas, random.Random(37)))

        mixed = order((*contrast.BASE_DOMAINS, *panels.TRAIN))
        current = order(contrast.DOMAINS)
        self.assertEqual([k for k in current if "/bind-" not in k], mixed)
        self.assertEqual(len(current), 5358)
        counts = Counter(current)
        legacy = order(contrast.BASE_DOMAINS)
        self.assertEqual([k for k in mixed if "/panel-" not in k], legacy)
        draw = Counter(mixed)
        self.assertEqual(sum(draw.values()), 4902)
        for code in contrast.CODES:
            self.assertNotIn(code+"/"+panels.HELD, draw)
            for task in panels.TRAIN:
                batch = next(panels.batches(code, task, 37))
                self.assertEqual(draw[code+"/"+task]*len(batch.cases), 432)
            for task in binding.TASKS:
                batch = next(binding.batches(code, task, 37))
                expected = {"bind-position": 64, "bind-gift": 144, "bind-race": 144,
                            "bind-scale": 160, "bind-lines": 256, "bind-alias": 256}
                self.assertEqual(counts[code+"/"+task]*len(batch.cases), expected[task])

    def test_partial_panel_must_fit_as_a_whole(self):
        batch = next(panels.batches("uk", "panel-partial", 42))
        recs = contrast.encode(batch, self.tok)
        self.assertEqual(len(recs), 144)
        seqs = torch.full((144, 512), -1, dtype=torch.int32)
        seqs[:, 0] = self.eos
        eligible = torch.ones(144, dtype=torch.bool)
        eligible[0] = False
        holes = contrast.Holes(seqs, eligible, self.eos, 7)
        self.assertIsNone(holes.reserve(recs))
        self.assertEqual(len(holes.reserve(recs[:-1])), 143)
        eligible[0] = True
        slots = contrast.Holes(seqs, eligible, self.eos, 7).reserve(recs)
        self.assertEqual({row for row, start in slots}, set(range(144)))
        probe = next(panels.batches("uk", panels.HELD, 37, "probe"))
        with self.assertRaisesRegex(ValueError, "held-out family"):
            contrast.encode(probe, self.tok)
        for pair in selected(probe):
            self.assertTrue(check_contrast.fits(check_contrast.inputs(pair, self.tok), self.tok, 512))

    def test_standard_and_control_identity(self):
        for recipe in ("s", "s-c-e10", "m-c-e10", "l-c-e10"):
            cfg = tomllib.loads((common.HERE/"configs"/f"{recipe}.toml").read_text("utf8"))
            self.assertTrue(common.standard_contrast(cfg))
            default = common.run_name(cfg)
            old = deepcopy(cfg)
            common.disable_contrast(cfg)
            self.assertFalse(common.standard_contrast(cfg))
            self.assertEqual(default, common.run_name(cfg).replace(recipe, recipe+"-families"))
            self.assertEqual(common.config_changes(old, cfg), [])
            cfg["data"]["contrast"] = True
            self.assertEqual(common.config_changes(old, cfg), ["data.contrast"])
        self.assertFalse(common.standard_contrast(self.cfg))
        with self.assertRaises(ValueError):
            common.standard_contrast({"data": {"contrast": "off"}})

    def test_padding_is_atomic_preserves_the_base_and_resumes(self):
        def plan(history=()):
            return contrast.Padding(self.tok, 512, ["en", "uk"], 7919, [1, 1], smoke=True, completed=history)

        pad = plan()
        # A family cannot use its first row if the rest cannot be placed.
        tiny = torch.full((2, 512), -1, dtype=torch.int32)
        tiny[:, 0] = self.eos
        self.assertEqual(pad.fill(tiny, torch.ones_like(tiny), torch.ones(2, dtype=torch.bool),
                                  self.eos, "epoch-1"), 0)
        self.assertTrue((tiny[:, 1:] == -1).all())
        self.assertTrue(pad.history[0]["pending"])
        resumed = plan(deepcopy(pad.history))
        base = torch.full((600, 512), -1, dtype=torch.int32)
        base[:, :3] = torch.tensor([self.eos, 12, self.eos])
        skills = torch.zeros(len(base), dtype=torch.bool)
        skills[::4] = True

        class Schedule:
            places = [[0, 5]]

            def count(self, epoch):
                return 440

            def book_rows(self, epoch):
                return self.places[epoch]

        eligible = instructions.corpus_rows(base, skills, Schedule(), 0)
        self.assertFalse(eligible[skills].any())
        self.assertFalse(eligible[(~skills).nonzero().flatten()[[10, 15]]].any())
        eligible[500:] = False

        def padded(plan):
            rows, keep = base.clone(), torch.ones_like(base, dtype=torch.bool)
            keep[:, 1] = False
            saved = io.StringIO()
            tokens = plan.fill(rows, keep, eligible, self.eos, "epoch-2", saved)
            self.assertTrue(torch.equal(rows[~eligible], base[~eligible]))
            self.assertTrue(torch.equal(rows[:, :3], base[:, :3]))
            self.assertFalse(keep[:, 1].any())
            self.assertTrue(keep[:, 2].all())
            self.assertEqual(int((rows[:, 3:] >= 0).sum()), tokens)
            report = plan.report()
            self.assertEqual(report["delivered_batches"], report["planned_batches"])
            self.assertEqual(report["targets"], int((keep[:, 3:] & (rows[:, 3:] >= 0)).sum()))
            chats = [json.loads(line) for line in saved.getvalue().splitlines()]
            self.assertEqual(len(chats), report["records"])
            self.assertEqual({c["split"] for c in chats}, {"train"})
            self.assertEqual(sum(c["domain"] == "dependency" for c in chats), 32)
            self.assertEqual(sum(c["domain"] == "panel-one" for c in chats), 4)
            self.assertEqual(sum(c["domain"] == "bind-position" for c in chats), 8)
            expected = {data.chat_layout_text(c["messages"])[0] for c in chats}
            for row in rows[rows[:, 3] >= 0, 3:]:
                ids = row[row >= 0].tolist()
                self.assertEqual(ids[-1], self.eos)
                expected.remove(self.tok.decode(ids[:-1], skip_special_tokens=False))
            self.assertFalse(expected)
            return rows, keep
        for a, b in zip(padded(pad), padded(resumed), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(pad.report(), resumed.report())
        run = dict(dataset=dict(contrast=pad.report()), best_epoch=1)
        self.assertEqual(trained_layout(run), "chat")
        self.assertEqual(trained_layout(run, "best"), "corpus")
        self.assertEqual(trained_layout(dict(run, best_epoch=2), "best"), "chat")
        self.assertEqual(trained_layout({"dataset": {}}), "corpus")

    def test_short_tail_and_partial_epochs_share_a_single_quota(self):
        counts = [2977, 2978, 2979, 2979, 2980, 2978, 2980, 2978, 2975, 2980]
        tail = chat_target({"share": .05}, sum(counts))
        self.assertEqual(tail, 1489)
        pad = contrast.Padding(self.tok, 512, contrast.CODES, 7919, counts+[tail])
        self.assertEqual(pad.stops[-1], 5358)
        self.assertEqual(pad.stops[-1]-pad.stops[-2], 256)
        short = contrast.Padding(self.tok, 512, contrast.CODES, 7919, [15, 15, 2])
        self.assertEqual(short.stops, [2511, 5023, 5358])
        with self.assertRaisesRegex(ValueError, "plan changed"):
            contrast.Padding(self.tok, 512, contrast.CODES, 7919, [15, 15, 2], completed=[dict(drawn=2512)])

    def test_a_periodic_run_scales_its_chats_but_not_past_the_journals(self):
        steps = [30] * 40 + [60]
        base = contrast.Padding(self.tok, 512, contrast.CODES, 7919, steps)
        long = contrast.Padding(self.tok, 512, contrast.CODES, 7919, steps, scale=4.0)
        self.assertEqual({k: long.recipe[k] for k in ("each", "journal", "tokens", "scale")},
                         {"each": 256, "journal": contrast.JOURNALS, "tokens": 56_000_000, "scale": 4.0})
        # the drawn domains and the journals scale; the panels' and binding tasks' fixed quotas do not
        drawn = [d for d in contrast.DOMAINS if d not in contrast.panels.TRAIN and d not in contrast.binding.TASKS]
        self.assertEqual(long.stops[-1] - base.stops[-1], 6 * (len(drawn) * (256 - 64) + contrast.JOURNALS - 32))
        with self.assertRaisesRegex(ValueError, "below one"):
            contrast.Padding(self.tok, 512, contrast.CODES, 7919, steps, scale=0.5)

    def test_standard_chat_keeps_original_shifted_targets(self):
        pad = contrast.Padding(self.tok, 512, ["uk", "en"], 7919, [1], smoke=True)
        seqs = torch.full((400, 512), -1, dtype=torch.int32)
        seqs[:, :3] = torch.tensor([self.eos, 12, self.eos])
        masks = torch.zeros_like(seqs)
        masks[:, 1] = 1
        with patch.object(data, "packed", return_value=(seqs, 0., masks)):
            batches = list(chat_batches([], self.tok, self.eos, 512, 7919, 10, 32, padding=pad))
        labels = torch.cat([y for _, y, _ in batches])
        self.assertEqual(len(batches), 10)
        self.assertTrue((labels[:, 0] == 12).all())
        self.assertTrue((seqs[320:, 3:] == -1).all())
        self.assertGreater(pad.report()["records"], 0)
        self.assertEqual(int((labels[:, 1:] >= 0).sum()), pad.report()["targets"])
        for decoded in self.tok.decode_batch([row[row >= 0].tolist() for row in labels[:, 1:]
                                               if (row >= 0).any()], skip_special_tokens=False):
            self.assertIn(common.END, decoded)
            self.assertNotIn(common.ROLE_TOKENS["user"], decoded)
            self.assertNotIn(common.ROLE_TOKENS["assistant"], decoded)

    def test_padding_token_cap_and_missing_separator(self):
        pad = contrast.Padding(self.tok, 512, ["en"], 7919, [1], smoke=True)
        pad.recipe["tokens"] = 1
        seqs = torch.full((400, 512), -1)
        seqs[:, 0] = self.eos
        eligible = torch.ones(len(seqs), dtype=torch.bool)
        self.assertEqual(pad.fill(seqs, torch.ones_like(seqs), eligible, self.eos, "chat"), 0)
        with patch("training.contrast.warnings.warn") as warn:
            report = pad.report()
        warn.assert_called_once()
        self.assertRegex(warn.call_args.args[0], r"Contrast delivered 0/10 .*en/bind-position=1.*token cap.*10")
        self.assertEqual(report["records"], 0)
        self.assertEqual(sum(report["shortfalls"].values()), 10)
        window = pad.report()["windows"][-1]
        self.assertGreater(window["over_budget"], 0)
        self.assertEqual(window["over_budget"], len(window["pending"]))
        seqs[1, 0] = self.eos + 1
        with self.assertRaisesRegex(ValueError, "separator"):
            contrast.Holes(seqs, eligible, self.eos, 7)

    def test_shortfalls_include_undrawn_cells_and_warn_only_at_completion(self):
        def plan(history=()):
            return contrast.Padding(self.tok, 512, ["en"], 7919, [1, 1], domains=("bind-position",),
                                    smoke=True, completed=history)

        pad = plan()
        rows = torch.full((2, 512), self.eos)
        with patch("training.contrast.warnings.warn") as warn:
            for epoch in range(2):
                pad.fill(rows, torch.ones_like(rows), torch.ones(2, dtype=torch.bool), self.eos, str(epoch))
                report = pad.report()
                self.assertEqual(report["shortfalls"], {"en/bind-position": 1} if epoch else {})
                self.assertEqual(warn.call_count, epoch)
            self.assertEqual(report["windows"][-1]["pending"], [])
            self.assertEqual(report["windows"][-1]["over_budget"], 0)
            self.assertIn("Undrawn: 1", warn.call_args.args[0])
            self.assertEqual(pad.report(), report)
            warn.assert_called_once()
        with patch("training.contrast.warnings.warn") as warn:
            self.assertEqual(plan(pad.history).report(), report)
        warn.assert_called_once()
        self.assertIn("en/bind-position=1", warn.call_args.args[0])

    def test_full_chat_path(self):
        recs = data.encode(self.tok, "en", "train", texts=["> Test?\n< Yes."]*10500)
        recipe = dict(self.recipe, each=1, journal=1, max_share=.98)
        stats, saved = {}, io.StringIO()
        batches = list(chat_batches(recs, self.tok, self.eos, 512, 97, 8, 32, languages=["en", "uk"],
                                    dialogue_config=dict(each=0, max_share=.2), instruction_rate=.1,
                                    contrast_config=recipe, contrast_stats=stats, save=saved))
        self.assertEqual(len(batches), 8)
        self.assertEqual(sum(r["targets"] for r in stats["cells"].values()), stats["targets"])
        self.assertEqual(len(stats["cells"]), 2*(len(contrast.LEGACY_DOMAINS)+1))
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
