"""Check source linkage, counterbalancing and scoring without a model."""

import gzip
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from training import bench, book_bench as bb, book_cases as cases, book_evidence as evidence, common


class BookBenchTest(unittest.TestCase):
    def setUp(self):
        self.sources, self.items = cases.load()

    def test_six_parallel_languages(self):
        self.assertEqual(len(self.sources), 16)
        self.assertEqual(len(self.items), 270)
        for lang in cases.LANGS:
            subset = [i for i in self.items if i.lang == lang]
            self.assertEqual({(i.topic, i.kind) for i in subset},
                             {(t, k) for t in self.sources for k in cases.KINDS
                              if k != "concept" or t not in ("exit", "exception", "map")})
            for topic in self.sources:
                a, b = [i for i in subset if i.topic == topic and i.kind in ("apply", "reverse")]
                self.assertEqual((a.correct, a.other), (b.other, b.correct))
                self.assertNotEqual(a.question, b.question)
                self.assertEqual(a.prompt("A").splitlines()[:3], b.prompt("B").splitlines()[:3])

    def test_seed_variation_and_ground_truth(self):
        seen = {"woman": set(), "container_id": set(), "total": set(), "a": set(), "object_id": set(), "colors": set()}
        self.assertEqual(self.items, cases.load(seed=431)[1])
        for seed in range(32):
            _, subset = cases.load(langs=["uk"], seed=seed)
            self.assertEqual(len(subset), 45)
            self.assertEqual({i.case_id for i in subset}, set(range(1, 65)) - set(range(1, 65, 4)) - {2, 18, 38})
            for i in subset:
                p = i.provenance["parameters"]
                self.assertNotIn("{", i.question)
                self.assertNotIn("}", i.question)
                if i.kind != "apply":
                    continue
                reverse = next(x for x in subset if x.topic == i.topic and x.kind == "reverse")
                self.assertEqual(i.provenance, reverse.provenance)
                for k in seen:
                    if k in p:
                        seen[k].add(str(p[k]))
                if i.topic == "planning":
                    self.assertGreaterEqual(p["total"] - p["low"], p["need"])
                    self.assertLess(p["total"] - p["high"], p["need"])
                if i.topic == "majority":
                    self.assertLess(2 * p["against"], p["votes"])
                    self.assertGreater(2 * p["for_count"], p["votes"])
                if i.topic == "map":
                    self.assertNotEqual(p["a"], p["b"])
                    self.assertRegex(p["a"], "[а-яі]")
                if i.topic == "reversal":
                    self.assertNotEqual(*p["colors"])
        self.assertTrue(all(len(v) >= 3 for v in seen.values()))

    def test_map_labels_match_nsm_even_where_the_legend_includes_articles(self):
        names = ("park", "lake", "school", "house", "shop", "bridge", "river", "garden")
        for lang, *labels in cases.fields(cases.ROOT / "landmarks.tsv"):
            places = cases.language(lang).grid["map"]["places"]
            for name, label in zip(names, labels, strict=True):
                self.assertTrue(places[name].endswith(label), (lang, name))

    def test_reviewed_export_and_work_ids(self):
        manifest = common.read_jsonl(common.REPO / "civilization_books/quality/training.jsonl")
        docs = {r["document_id"]: r for r in manifest}
        self.assertEqual(len({s["book_id"] for s in self.sources.values()}), 14)
        original = []
        for item in self.items:
            row = asdict(item)
            self.assertTrue(row.pop("instruction"))
            source = row["provenance"]["source"]
            doc = docs[source.pop("document_id")]
            self.assertEqual(source.pop("book_id"), str(doc["book_id"]))
            for field in ("language", "title", "author"):
                self.assertEqual(source[field], doc[field])
            original.append(row)
        # All six seed-431 translations, original IDs, answers and reviewed provenance.
        self.assertEqual(hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest(),
                         "a13b7d57244bf7635a8df18c49141c0fb57dba9e5f0be7ffc0c4381a0ea79b20")

    def test_only_options_question_and_rule_reach_the_model(self):
        for item in self.items:
            expected = f"A. {item.other}\nB. {item.correct}\n{item.question}\n{item.instruction}"
            self.assertEqual(item.prompt("B"), f"<|user|>\n{expected}<|end|>\n<|assistant|>\n")
            self.assertEqual(item.prompt("B", "corpus"), expected.replace("\n" + item.instruction,
                                                                         "\n> " + item.instruction) + "\n<")

    def test_malformed_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for path in cases.ROOT.glob("*.tsv"):
                shutil.copy(path, root)
            path = root / "en.tsv"
            original = path.read_text("utf8").splitlines()
            for bad in ["exit\tpair\tQ?\tQ?\tYes\tNo", "exit\tpair\tQ?\tR?\tYes\tyes.",
                        "exit\tpair\tQ?\tR?\tYes\t" + common.END, "exit\twrong\tQ?\tYes\tNo"]:
                path.write_text("\n".join([bad, *original[1:]]), encoding="utf-8")
                with self.assertRaises(ValueError):
                    cases.load(root, ["en"])

    def rows(self, answer):
        return [bb.response(i, g, answer(i, g), True) for i in self.items for g in "AB"]

    def test_always_first_is_chance_never_consistent(self):
        score = bb.totals(self.rows(lambda i, g: "A."))
        self.assertEqual(score["content_ok"], 270)
        self.assertEqual(score["format_ok"], 540)
        self.assertEqual(score["same_letter"], 270)
        self.assertEqual(score["both_content"], 0)
        self.assertEqual(score["switched_content"], 0)
        self.assertEqual(score["joint_content"], 0)

    def test_always_same_content_fails_reversal(self):
        rows = self.rows(lambda i, g: i.other if i.kind == "reverse" else i.correct)
        score = bb.report(rows)["by_kind"]["pair"]
        self.assertEqual(score["both_content"], 96)
        self.assertEqual(score["switched_content"], 0)
        self.assertEqual(score["joint_content"], 0)

    def test_complete_replies_and_separate_measures(self):
        item = self.items[0]
        for reply, ended, correct, valid in [
                ("A.", True, True, True), ("B.", True, False, True), ("a", True, True, False),
                (" NO! ", True, True, False), ("Yes.", True, False, False),
                ("A.", False, False, False), ("No", False, False, False),
                ("No.\nYes.", True, False, False), ("A. yes", True, False, False)]:
            row = bb.response(item, "A", reply, ended)
            self.assertEqual(row["reply"], reply)
            self.assertEqual((row["content_ok"], row["format_ok"]), (correct, valid))
        self.assertTrue(bb.response(item, "A", " A.", True, "corpus")["strict_ok"])
        self.assertFalse(bb.response(item, "A", " A.", True)["strict_ok"])
        score = bb.totals(self.rows(lambda i, g: i.correct + "."))
        self.assertEqual((score["text_right"], score["format_ok"]), (540, 0))
        self.assertEqual((score["joint_content"], score["joint_strict"]), (96, 0))

    def test_both_conditions_in_both_orders(self):
        rows = self.rows(lambda i, g: g + ".")
        self.assertEqual(bb.totals(rows)["joint_strict"], 96)
        rows[-1] = bb.response(self.items[-1], "B", "B.", False)
        score = bb.totals(rows)
        self.assertEqual(score["joint_content"], 95)
        self.assertEqual(score["switched_content"], 191)
        for bad in [rows[:-1], rows + rows[:1], rows[:-2], [dict(rows[0], question="?"), *rows[1:]]]:
            with self.assertRaises(ValueError):
                bb.totals(bad)

    def test_verbatim_training_question_fails_check(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "en"
            path.mkdir()
            (path / "train.txt").write_text("> WHAT   HAPPENED?\n< Nothing.", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training overlap"):
                cases.check({}, [replace(self.items[0], question="What happened?")], path.parent)

    def test_replay_requires_matching_counts_and_evidence(self):
        c = SimpleNamespace(key="test:0", ids=[1, 2], lang="en", size=3, book="work")
        corpus = SimpleNamespace(train=[c], meta={"manifest_sha256": "abc"})
        cfg = {"schedule": "mixed", "fixed_rows": True, "share": 0.25}
        meta = dict(manifest_sha256="abc", schedule="mixed", nsm_targets=10, replaced_targets=2,
                    draws=1, unique=1, book_targets={"en": 3})
        info = dict(config={"books": cfg, "train": {}}, dataset={"books": meta}, seed=2)
        tok = Mock()
        tok.decode.return_value = "found\nhere"
        sources = {"topic": dict(document_id="test", book_id="work", reference_chunk="test:1",
                                 language="en", anchor="found here")}
        with patch.object(evidence.data, "book_draws", return_value=[c]) as draw:
            def audit(**kwargs):
                return evidence.replay(info, corpus, tok, sources, **kwargs)["topics"]["topic"]

            self.assertEqual(audit(), dict(status="verified_plan", chunk="test:0", draws=1,
                                           main_anchor_rows=1, chat_anchor_records=0))
            draw.assert_called_once_with([c], 3, 2, 2, 1.0, allow_empty=False)
            tok.decode.return_value = "elsewhere"
            self.assertEqual(audit(), dict(status="unresolved", matches=0))
            tok.decode.side_effect = lambda ids: "found here" if ids == [1, 2] else "truncated"
            replacement = SimpleNamespace(key="test:0?", ids=[1], lang="en", size=2)
            meta["book_targets"]["en"] = 2
            checked = audit(schedule=SimpleNamespace(chunks=[[replacement]]))
            self.assertEqual((checked["draws"], checked["main_anchor_rows"]), (1, 0))
            with self.assertRaisesRegex(ValueError, "draw count"):
                audit()
            meta["manifest_sha256"] = "xyz"
            with self.assertRaisesRegex(ValueError, "manifest"):
                audit()
            info["config"]["train"]["steps"] = 10
            result = evidence.for_run(info, tok, sources, "final", corpus)
            self.assertEqual(result["topics"]["topic"]["status"], "possibly_partial_schedule")

    def test_standard_block_leaves_old_scores_and_keeps_raw_replies(self):
        info = dict(id="test", seed=1, dataset=dict(version="1", languages=["en"]),
                    tokenizer=dict(tokenizer_sha256="abc"),
                    config=dict(model=dict(context=512), books=dict(enabled=False)))
        summary = {"bench": {"all": {"passed": 10, "total": 123}}, "books": {"held": {}}}
        before = json.dumps(summary)
        model = SimpleNamespace(device="cpu")

        def generate(model, tok, items, context, batch, layout):
            self.assertEqual(layout, "corpus")
            return [bb.response(i, g, i.correct, True, layout) for i in items for g in "AB"]

        with tempfile.TemporaryDirectory() as d, patch.object(bb, "generate", generate):
            bb.add_to_summary(summary, model, None, info, Path(d))
            result = summary.pop(bb.BLOCK)
            self.assertEqual(json.dumps(summary), before)
            self.assertEqual(result["all"]["joint_content"], 16)
            with gzip.open(Path(d) / f"{bb.BLOCK}.jsonl.gz", "rt", encoding="utf8") as f:
                rows = list(map(json.loads, f))
            self.assertEqual(len(rows), 90)
            self.assertEqual(rows[0]["reply"], self.items[0].correct)
            self.assertEqual(rows[0]["exposure"], {"status": "books_disabled"})
            self.assertEqual(rows[0]["provenance"], self.items[0].provenance)

    def test_bench_commands_keep_legacy_denominators(self):
        info = dict(id="test", seed=1, dataset=dict(version="1", languages=["en"], layouts={"chat": 1}),
                    tokenizer=dict(name="tok", tokenizer_sha256="abc"),
                    config=dict(model=dict(context=512), books=dict(enabled=False)))
        old = bench.items()[:2]

        def choices(model, tok, prompts, batch, candidates=("1.", "2.")):
            return {text: dict(rank=candidates[0], exact=None, logp=[-1., -2.]) for text in prompts}

        with tempfile.TemporaryDirectory() as d, patch.object(bench, "RUNS", Path(d)), \
                patch("training.model.load_model"), patch("training.tokenizer.load"), \
                patch("training.transfer_bench.predict", side_effect=choices) as transfer, \
                patch.object(bench, "items", return_value=old), \
                patch.object(bench, "generate", return_value=["", ""]), \
                patch.object(bench, "generate_chat", return_value=(["", ""], [True, False])), \
                patch.object(bb, "generate", return_value=self.rows(lambda i, g: "A.")[:90]):
            folder = Path(d) / "test"
            out = folder / "eval/d1"
            common.write_json(folder / "run.json", info)
            common.write_json(out / "summary.json", {"results": {"keep": True}})
            for args in ([], ["--chat"], ["--chat", "--weights", "best"]):
                with patch.object(sys, "argv", ["training.bench", "test", *args]):
                    bench.main()
            summary = common.read_json(out / "summary.json")
            for key in ("bench", "bench_chat", "bench_chat_best"):
                self.assertEqual(summary[key]["all"], bench.totals(bench.score(old, ["", ""]))["all"])
            self.assertEqual(summary["bench_chat"]["ended"], 1)
            self.assertEqual(summary["results"], {"keep": True})
            for key in (bb.BLOCK, bb.BLOCK + "_best"):
                self.assertEqual(summary[key]["all"]["prompts"], 90)
                self.assertTrue((out / f"{key}.jsonl.gz").is_file())
            self.assertEqual(transfer.call_count, 9)
            for key in ("transfer", "transfer_best"):
                self.assertEqual(summary[key]["sources"], 128)
                self.assertEqual(summary[key]["translations"], ["en"])
                self.assertEqual(summary[key]["rank"]["all"]["source"]["event_same"], 1)
                self.assertTrue((out / f"{key}.jsonl.gz").is_file())
                block = summary[key]["composition"]
                self.assertEqual(block["extra_prompts"], 1026)
                self.assertEqual(block["exact"]["all"]["items"]["total"], 512)
                self.assertTrue((out / f"steps_{key}.jsonl.gz").is_file())


if __name__ == "__main__":
    unittest.main()
