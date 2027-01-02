"""The external input, curriculum, controls and book evaluation, on synthetic text."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import tempfile
import tomllib
import unittest
from array import array
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from training import book_evidence, book_report, books, common, data, evaluate, tokenizer
from training.cloud import config as cloud_config, ship


class Bundled(unittest.TestCase):
    def test_reading_selections(self):
        root = common.REPO / "civilization_books"
        rows = common.read_jsonl(root / "quality/readings.jsonl")
        previous = {str(r["book_id"]) for index in ("training", "constitutions", "held")
                    for r in common.read_jsonl(root / f"quality/{index}.jsonl")}
        self.assertTrue(previous.isdisjoint(r["book_id"] for r in rows))
        for lang in ("es", "uk"):
            subset = [r for r in rows if r["language"] == lang]
            self.assertEqual(len({r["book_id"] for r in subset}), 5)
            self.assertEqual({r["sampling_group"] for r in subset}, {r["book_id"] for r in subset})
        with (root / "quality/readings.tsv").open(encoding="utf-8", newline="") as f:
            locators = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual({p["document_id"] for p in locators}, {r["document_id"] for r in rows})
        for row in rows:
            doc = row["document_id"]
            path = books.inside(root, row["clean_path"])
            self.assertEqual(common.sha256(path), row["clean_sha256"], doc)
            text = path.read_text(encoding="utf-8")
            self.assertEqual(row["words"], len(books.words(text)))
            self.assertEqual(sum(1 for _ in books.sections(text, row)), len(row["section_ends"]))
            paragraphs = text.rstrip("\n").split("\n\n")
            entries = [p for p in locators if p["document_id"] == doc]
            self.assertEqual(len(entries), len(paragraphs))
            for i, (entry, paragraph) in enumerate(zip(entries, paragraphs), 1):
                self.assertEqual(int(entry["paragraph"]), i)
                self.assertEqual(hashlib.sha256(paragraph.encode()).hexdigest(), entry["paragraph_sha256"])
            self.assertTrue(row["selected_for_training"])
            self.assertEqual(row["training_eligibility"], "eligible")
            for notice in row["notices"]:
                self.assertTrue(books.inside(root, notice).is_file())

    def test_constitution_index_is_pinned_by_release(self):
        root = common.REPO / "civilization_books"
        base = "quality/training.jsonl"
        extra = "quality/constitutions.jsonl"
        pin = dict(manifest=extra, sha256=common.sha256(root / extra))
        released = common.stats()
        if released["version"] == "0.29.0":
            self.assertEqual(released.get("book_supplement"), pin)
        with patch.object(common, "stats", return_value={"version": "0.28.0"}):
            old = common.book_config({})
            self.assertEqual(common.training_manifests(root, old), [base])
        with patch.object(common, "stats", return_value={"version": "0.29.0", "book_supplement": pin}):
            self.assertEqual(common.training_manifests(root, old), [base])
            self.assertEqual(common.training_manifests(root, common.book_config({})), [base, extra])
            explicit = common.book_config({"books": {"manifest": "mine.jsonl"}})
            self.assertEqual(common.training_manifests(root, explicit), ["mine.jsonl"])
            self.assertNotIn("supplement", common.book_config({}, disable=True))
            with self.assertRaisesRegex(ValueError, "book supplement"):
                common.training_manifests(root, {"supplement": dict(pin, sha256="stale")})

    def test_constitution_texts_and_work_groups(self):
        root = common.REPO / "civilization_books"
        rows = common.read_jsonl(root / "quality/constitutions.jsonl")
        previous = common.read_jsonl(root / "quality/training.jsonl") + common.read_jsonl(root / "quality/held.jsonl")
        self.assertTrue({str(r["book_id"]) for r in previous}.isdisjoint(str(r["book_id"]) for r in rows))
        self.assertEqual({r["language"] for r in rows}, {"de", "en", "es", "fr", "pl", "uk"})
        self.assertEqual({r["sampling_group"] for r in rows}, {"constitutions"})
        self.assertEqual({r["country"] for r in rows if r["role"] == "original"}, {r["country"] for r in rows})
        originals = {r["book_id"] for r in rows if r["role"] == "original"}
        self.assertEqual(len({r["clean_sha256"] for r in rows}), len(rows))
        for r in rows:
            self.assertIn(r["book_id"], originals)
            self.assertTrue(r["selected_for_training"])
            self.assertEqual(r["training_eligibility"], "eligible")
            path = books.inside(root, r["clean_path"])
            self.assertEqual(common.sha256(path), r["clean_sha256"])
            text = path.read_text(encoding="utf-8")
            self.assertEqual(len(text), r["characters"])
            self.assertEqual(len(text.split()), r["words"])
            self.assertNotIn("\ufffd", text)
            self.assertEqual(r["source_files"][0]["url"], r["source_url"])
            for source in r["source_files"]:
                self.assertRegex(source["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(r["source_url"].startswith("https://"))

    def test_release_contains_every_measured_document(self):
        measured = common.read_json(common.PAPER / "book-costs.json")
        for size in ("s", "m"):
            path = common.HERE / f"configs/{size}-books.toml"
            cfg = tomllib.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(cfg["books"]["enabled"])
            # Compare the archived measurement with the tokenizer from that same release, which kept
            # no word whole: it was measured before vg3.1 (training/README.md#vg31-decisive-words-kept-whole).
            cfg["data"]["whole"] = False
            self.assertEqual(tokenizer.for_config(cfg, measured["dataset"]["version"]), measured["tokenizer"])
            self.assertCountEqual(cfg["data"]["languages"], measured["languages"])
            index = common.REPO / "civilization_books" / cfg["books"]["manifest"]
            self.assertEqual(common.sha256(index), measured["manifest_sha256"])
            held = index.parents[1] / cfg["books"]["held_manifest"]
            self.assertEqual(common.sha256(held), measured["held_manifest_sha256"])
            self.assertTrue(cfg["books"]["fixed_rows"])
            self.assertEqual(cfg["books"]["max_passes"], 2)
            self.assertEqual(cfg["books"]["schedule"], "mixed")
        root = common.REPO / "civilization_books"
        rows = common.read_jsonl(index)
        self.assertEqual(len(rows), sum(v["train_documents"] for v in measured["languages"].values()))
        tests = common.read_jsonl(held)
        self.assertTrue({str(r["book_id"]) for r in rows}.isdisjoint(str(r["book_id"]) for r in tests))
        self.assertEqual({r["language"] for r in tests}, set(measured["languages"]))
        self.assertEqual(len({r["book_id"] for r in tests}), measured["held_books"])
        for row in rows:
            self.assertTrue(row["selected_for_training"])
            self.assertEqual(row["training_eligibility"], "eligible")
            self.assertEqual(row["text_qa"], "pass")
            path = books.inside(root, row["clean_path"])
            self.assertEqual(common.sha256(path), row["clean_sha256"], row["document_id"])

    def test_book_defaults_and_controls(self):
        for key in ("question_share", "chat_questions"):
            for value in (True, -1, 1.1, "0.5", float("nan")):
                with self.assertRaises(ValueError):
                    common.book_config({"books": {key: value}})
        cfg = {"name": "reader", "books": {"question_share": 0}}
        self.assertEqual(common.run_name(cfg), "reader-mixed-full1-inplace0.5-qwen3v1")
        self.assertFalse(common.book_config(cfg, disable=True)["enabled"])
        self.assertFalse(common.book_config({"books": {"enabled": False}})["enabled"])
        self.assertEqual(common.book_config(cfg)["question_share"], 0)

    def test_selecting_chat_questions_does_not_also_train_on_main_questions(self):
        cfg = {"name": "reader", "chat": {"enabled": True}, "books": {"chat_questions": .5}}
        books = common.book_config(cfg)
        self.assertEqual((books["question_share"], books["chat_questions"], books["question_chars"]),
                         (0, .5, 300))
        self.assertEqual(common.run_name(cfg), "reader-mixed-full1-chatq0.5-inplace0.5-qwen3v1")
        for control in ("none", "levels"):
            cfg["books"]["schedule"] = control
            self.assertEqual(common.book_config(cfg)["chat_questions"], 0)
            self.assertNotIn("-chatq", common.run_name(cfg))
        with self.assertRaisesRegex(ValueError, "enabled chat phase"):
            common.book_config({"books": {"chat_questions": .5}})

    def test_bundled_draws_and_questions(self):
        quality = common.REPO / "civilization_books" / "quality"
        test = common.read_jsonl(quality / "held.jsonl")
        ids = {x["document_id"] for x in test}
        questions = common.read_jsonl(quality / "reading.jsonl")
        self.assertEqual({q["chunk"].rsplit(":", 1)[0] for q in questions}, ids)
        self.assertEqual(len({(q["chunk"], q["question"]) for q in questions}), len(questions))
        for q in questions:
            self.assertIn(q["answer"], q["passage"])
        with (quality / "draws.tsv").open(encoding="utf-8", newline="") as f:
            audit = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(audit), 18)
        for row in audit:
            self.assertLessEqual(int(row["max_repeat"]), 2)
            self.assertLessEqual(float(row["highest_share"]), 0.05)
        for request in ("0.05", "0.1", "0.3"):
            amounts = [int(x["targets"]) for x in audit if x["request"] == request]
            self.assertLess(max(amounts) / min(amounts), 1.01)

    def test_book_catalog_separates_study_files_and_preserves_credits(self):
        root = common.REPO / "civilization_books"
        quality = root / "quality"
        with (quality / "catalog.tsv").open(encoding="utf-8", newline="") as f:
            catalog = list(csv.DictReader(f, delimiter="\t"))
        with (quality / "attribution.tsv").open(encoding="utf-8", newline="") as f:
            credits = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(catalog), len({r["document_id"] for r in catalog}))
        index = {r["document_id"]: r for r in catalog}
        included = []
        for name in ("training", "constitutions", "readings", "study", "historical", "extended", "held"):
            tier = "default" if name in ("training", "constitutions", "readings") else name
            for row in common.read_jsonl(quality / f"{name}.jsonl"):
                doc = row["document_id"]
                included.append(doc)
                self.assertEqual(index[doc]["distribution"], tier, doc)
                self.assertEqual(index[doc]["clean_path"], row["clean_path"], doc)
                self.assertEqual(index[doc]["clean_sha256"], row["clean_sha256"], doc)
                if tier != "default":
                    self.assertFalse(row["selected_for_training"], doc)
                    self.assertNotEqual(row["training_eligibility"], "eligible", doc)
                    path = books.inside(root, row["clean_path"])
                    self.assertEqual(common.sha256(path), row["clean_sha256"], doc)
                else:
                    self.assertNotIn("-NC", row["license"], doc)
                    self.assertNotIn("-SA", row["license"], doc)
        self.assertCountEqual(included, [r["document_id"] for r in credits])
        self.assertCountEqual(included, [r["document_id"] for r in catalog if r["clean_path"]])
        for row in catalog:
            self.assertEqual(bool(row["clean_path"]), row["distribution"] != "catalog")

    def test_cloud_finds_the_run_and_packages_the_tracked_books_only_when_enabled(self):
        runs = cloud_config.expand([{"config": "training/configs/s-books.toml"}])
        self.assertEqual(runs[0]["name"], "s-books-families-mixed-full1-q0.5-inplace0.5-vg8.1")
        runs = cloud_config.expand([{"config": "training/configs/4xs.toml"}])
        # Only mock the outgoing archive. On a cold cache the access pool
        # reads a real tar of the dataset tag during packaging.
        with (tempfile.TemporaryDirectory() as tmp, patch.object(ship, "tracked", wraps=ship.tracked) as tracked,
              patch.object(ship, "tarfile", TarInfo=ship.tarfile.TarInfo) as archive,
              patch.object(common, "git", return_value={})):
            mock_tar = archive.open
            ship.package(set(), Path(tmp) / "plain.tar.gz", [dict(runs[0], no_books=True)])
            self.assertFalse(any("civilization_books" in call.args for call in tracked.call_args_list))
            ship.package(set(), Path(tmp) / "books.tar.gz", runs)
            tracked.assert_any_call("civilization_books", include_new=False)
            sent = {c.kwargs["arcname"] for c in mock_tar.return_value.__enter__.return_value.add.call_args_list}
            root = common.REPO / "civilization_books"
            active = common.training_manifests(root, common.book_config({}))
            for tier in ("training", "constitutions", "readings", "held", "historical", "extended", "study"):
                rows = common.read_jsonl(root / f"quality/{tier}.jsonl")
                for row in rows:
                    expected = tier == "held" or f"quality/{tier}.jsonl" in active
                    self.assertEqual("civilization_books/" + row["clean_path"] in sent, expected)

    def test_readings_and_credits_ship_together(self):
        root = common.REPO / "civilization_books"
        names = ["quality/constitutions.jsonl", "quality/readings.jsonl"]
        pins = [dict(manifest=name, sha256=common.sha256(root / name)) for name in names]
        stats = {"version": "0.31.0", "book_supplement": pins}
        with patch.object(common, "stats", return_value=stats), patch.object(tokenizer, "for_config"), \
                patch.object(ship.tarfile, "open") as tar, patch.object(common, "git", return_value={}):
            self.assertEqual(common.training_manifests(root, common.book_config({})),
                             ["quality/training.jsonl", *names])
            ship.package(set(), Path("unused"), [{"config": "training/configs/s-books.toml"}])
            sent = {c.kwargs["arcname"] for c in tar.return_value.__enter__.return_value.add.call_args_list}
            for row in common.read_jsonl(root / names[-1]):
                for name in [row["clean_path"], *row["notices"]]:
                    self.assertIn("civilization_books/" + name, sent)
            pins[-1]["sha256"] = "stale"
            with self.assertRaisesRegex(ValueError, "book supplement"):
                common.training_manifests(root, common.book_config({}))


class External(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = tomllib.loads((common.HERE / "configs/s-books.toml").read_text(encoding="utf-8"))
        cls.tok = tokenizer.load(tokenizer.for_config(cfg, common.stats()["version"]))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Clearing and rebuilding os.environ loses empty Git variables
        # on Windows. Restore only the key this test owns.
        key = "NSM_BOOKS_ROOT"
        if key in os.environ:
            self.addCleanup(os.environ.__setitem__, key, os.environ[key])
        else:
            self.addCleanup(os.environ.pop, key, None)
        os.environ[key] = tmp.name
        self.enterContext(patch.object(common, "CHECKPOINTS", self.root / "cache"))
        self.rows = []
        for lang in ("a", "b"):
            path = self.root / f"{lang}.txt"
            path.write_text(" ".join(f"One café, one! {lang} {i}." for i in range(120)), encoding="utf-8")
            self.rows.append(dict(book_id=1, document_id=lang, language=lang, clean_path=path.name,
                                  clean_sha256=common.sha256(path), selected_for_training=True,
                                  training_eligibility="eligible"))
        self.manifest = self.root / "index.jsonl"
        self.test = self.root / "held.jsonl"
        self.cfg = dict(manifest=self.manifest.name, min_tokens=4, held_manifest=self.test.name)
        self.extra = []
        for r in self.rows:
            lang = r["language"]
            path = self.root / f"held-{lang}.txt"
            path.write_text(f"An unseen example in {lang} with more café words. " * 50, encoding="utf-8")
            self.extra.append(dict(r, document_id=f"held-{lang}", clean_path=path.name, book_id=2,
                                   clean_sha256=common.sha256(path), selected_for_training=False,
                                   training_eligibility="evaluation_only"))

    def load(self):
        self.test.write_text("".join(json.dumps(r) + "\n" for r in self.extra), encoding="utf-8")
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
        return books.load(self.cfg, self.tok, 56, {"a": {"one"}, "b": {"café"}})

    def test_roundtrip_multibyte_long_word_and_buffer(self):
        text = ("  café\n🦉 70\tword " * 2500) + ("🦉" * 100)
        spans = list(books.chunks(self.tok, text, 48))
        self.assertEqual("".join(span for span, ids in spans), text)
        for span, ids in spans:
            self.assertLessEqual(len(ids), 48)
            self.assertEqual(self.tok.decode(ids), span)

    def test_section_boundaries_change_cache_and_never_join_excerpts(self):
        row = self.rows[0]
        path = self.root / row["clean_path"]
        parts = ["The first section is about a small book.", "The second section describes a garden."]
        path.write_bytes(("\n\n".join(parts) + "\n").encode())
        row["clean_sha256"] = common.sha256(path)

        def loaded():
            return [self.tok.decode(list(c.ids)) for c in self.load().train if c.lang == "a"]

        self.assertEqual(len(loaded()), 1)
        row["section_ends"] = [1, 2]
        self.assertEqual(loaded(), [p + "\n" for p in parts])
        self.assertEqual(len(loaded()), 2)
        for invalid in ([1], [1, 1, 2], [3], []):
            row["section_ends"] = invalid
            with self.assertRaisesRegex(ValueError, "section"):
                loaded()

    def test_occurrences_language_split_and_cache(self):
        self.assertEqual(books.words("One, one CAFÉ cafe\u0301 don't."), ["one", "one", "café", "café", "don't"])
        first = self.load()
        self.rows.reverse()
        cached = self.load()
        self.assertEqual((first.held, first.train), (cached.held, cached.train))
        self.assertNotEqual(first.meta["manifest_sha256"], cached.meta["manifest_sha256"])
        self.assertTrue(first.held)
        self.assertTrue({c.digest for c in first.held}.isdisjoint(c.digest for c in first.train))
        self.assertEqual({c.lang for c in first.train}, {"a", "b"})
        for c in first.train + first.held:
            words = books.words(self.tok.decode(list(c.ids)))
            known = {"a": "one", "b": "café"}[c.lang]
            self.assertAlmostEqual(c.unseen, 1 - words.count(known) / len(words))
        (self.root / "a.txt").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sha256"):
            self.load()

    def test_no_translation_or_edition_of_a_held_work_in_training(self):
        self.extra[0]["book_id"] = "1"
        with self.assertRaisesRegex(ValueError, "book_id"):
            self.load()

    def test_only_eligible_local_files(self):
        self.rows[0]["clean_path"] = "../other.txt"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.load()
        self.rows[0]["selected_for_training"] = False
        with self.assertRaisesRegex(ValueError, "selected"):
            self.load()

    def test_questions_only_on_held_passages_and_answer_boundary(self):
        corpus = self.load()
        c = corpus.held[0]
        rows = [dict(chunk=c.key, passage=self.tok.decode(list(c.ids)).strip()[:28],
                     question=f"Question {i}?", answer="The answer.") for i in range(5)]
        other = next(x for x in corpus.held if x.lang != c.lang)
        rows[-1].update(chunk=other.key, passage=self.tok.decode(list(other.ids)).strip()[:28])
        recs = books.reading(rows, corpus.held, self.tok, 128)
        self.assertEqual(len(recs), 5)
        first, last, _ = recs[0].answers[0]
        self.assertEqual(self.tok.decode(recs[0].ids[first:]), " The answer.")
        self.assertEqual(last, recs[0].size)
        for invalid in [rows[:4], rows + rows, [dict(rows[0], chunk=corpus.train[0].key), *rows[1:]],
                        [dict(rows[0], passage="missing"), *rows[1:]]]:
            with self.assertRaises(ValueError):
                books.reading(invalid, corpus.held, self.tok, 128)
        with self.assertRaisesRegex(ValueError, "shorten"):
            books.reading(rows, corpus.held, self.tok, 10)


class Schedule(unittest.TestCase):
    def setUp(self):
        self.recs = [data.Record("a", "train", i, str(i), [i + 1] * 6, [], level=(i % 5) / 2)
                     for i in range(100)]
        self.chunks = [data.Chunk(lang, "1", f"{lang}:{i}", array("I", [101 + i] * 6), i / 80, str(i))
                       for lang, n in [("a", 3), ("b", 80)] for i in range(n)]

    def plan(self, mode, epochs=5, seed=7):
        return data.BookSchedule(self.recs, self.chunks, dict(schedule=mode, share=0.3), epochs, 8, seed, None, None)

    def test_draws_replay_balance_and_order(self):
        plan = self.plan("ordered")
        self.assertEqual(plan.meta["book_targets"]["a"], plan.meta["book_targets"]["b"])
        self.assertLessEqual(plan.meta["share"], 0.3)
        self.assertLessEqual(plan.meta["draws"], 12)  # two passes over the smaller language
        self.assertFalse(plan.chunks[0])
        self.assertGreaterEqual(plan.count(4) - 1 - plan.places[4][-1], 50)
        self.assertTrue(all(plan.chunks[1:-1]))
        self.assertLess(data.difficulty(self.recs[4], 2), data.difficulty(self.chunks[0], 2))
        levels = [int(20 * data.difficulty(c, 2)) for epoch in plan.chunks for c in epoch]
        self.assertEqual(levels, sorted(levels))
        for e in reversed(range(5)):  # a resumed epoch needs no previous draw
            rows, fill = plan.packed(self.recs, 8, 0, 7, e, None, None)
            self.assertEqual(len(rows), plan.count(e))
            self.assertEqual(fill, 1)
            nsm = [self.recs[i - 1].level for i in rows[:, 1].tolist() if i <= 100]
            self.assertEqual(len(nsm), len(self.recs))
            self.assertEqual(nsm == sorted(nsm), e == 0)
            self.assertTrue((rows[:, [0, -1]] == 0).all())
            self.assertTrue(torch.equal(rows, self.plan("ordered").packed(self.recs, 8, 0, 7, e, None, None)[0]))

    def test_controls(self):
        def keys(p):
            return [c.key for epoch in p.chunks for c in epoch]
        ordered = self.plan("ordered")
        for mode in ("mixed", "staged", "books_first"):
            plan = self.plan(mode)
            self.assertCountEqual(keys(ordered), keys(plan))
            self.assertNotEqual(keys(ordered), keys(plan))
        first = self.plan("books_first")
        self.assertEqual(first.places[0], list(range(first.meta["draws"])))
        self.assertNotEqual(keys(self.plan("mixed")), keys(self.plan("mixed", seed=9)))
        self.assertFalse(keys(self.plan("levels")))
        base = self.plan("none")
        for epoch in range(5):
            args = (self.recs, 8, 0, 7, epoch, None, None)
            self.assertTrue(torch.equal(base.packed(*args)[0], data.packed(*args)[0]))
        self.assertTrue(self.plan("ordered", 1).chunks[0])
        with self.assertRaises(ValueError):
            self.plan("typo")

    def test_fixed_rows_and_capped_reuse(self):
        # Both language pools have 25 titles. All but one have just one passage.
        chunks = [data.Chunk(lang, str(min(i, 24)), f"{lang}-{i}", array("I", [200] * 6), 0.0, str(i))
                  for lang in ("a", "b") for i in range(120)]
        def plan(mode):
            return data.BookSchedule(self.recs, chunks, dict(schedule=mode, share=0.30,
                                     fixed_rows=True, max_passes=2, max_work_share=0.05), 5, 8, 7, None, None)
        control = plan("none")
        mixed = plan("mixed")
        for epoch in range(5):
            self.assertEqual(control.count(epoch), mixed.count(epoch))
            args = (self.recs, 8, 0, 7, epoch, None, None)
            a, b = control.packed(*args)[0], mixed.packed(*args)[0]
            self.assertEqual(len(a), len(b))
            self.assertEqual((a != b).any(1).nonzero().flatten().tolist(), mixed.places[epoch])
        self.assertEqual(mixed.meta["replaced_targets"], sum(mixed.meta["book_targets"].values()))
        self.assertLessEqual(mixed.meta["draws"], 2 * mixed.meta["unique"])
        for lang in ("a", "b"):
            selected = [c for phase in mixed.chunks for c in phase if c.lang == lang]
            self.assertLessEqual(max(sum(x.key == c.key for x in selected) for c in selected), 2)
            self.assertLessEqual(sum(c.book == "24" for c in selected), 2)
        with self.assertRaisesRegex(ValueError, "too few works"):
            data.book_draws(self.chunks, 1000, 0, 2, 0.05)

    def test_sampling_groups_share_the_cap_across_titles(self):
        chunks = [data.Chunk("a", str(i), str(i), array("I", [1] * 6), 0.0, str(i),
                             "cycle" if i < 10 else str(i)) for i in range(50)]
        selected = data.book_draws(chunks, 280, 0, 1, 0.1)
        self.assertLessEqual(sum(c.size for c in selected if c.sampling_group == "cycle"), 28)
        self.assertEqual(len({c.key for c in selected}), len(selected))

    def test_full_pass_preserves_every_existing_nsm_row(self):
        for fixed in (True, False):
            cfg = common.book_config({"books": dict(fixed_rows=fixed, share=0.1, max_work_share=1, question_share=0)})
            for seed in (0, 1, 2):
                def plan(**overrides):
                    return data.BookSchedule(self.recs, self.chunks, dict(cfg, **overrides),
                                             3, 8, seed, None, None)

                base, full = plan(min_passes=0), plan()
                self.assertEqual(full.meta["nsm_targets"], base.meta["nsm_targets"])
                self.assertEqual(full.meta.get("replaced_targets"), base.meta.get("replaced_targets"))
                self.assertEqual(full.meta["full_passes"], 1)
                self.assertEqual(full.meta["unique"], len(self.chunks))
                self.assertEqual(full.meta["extra_prose_rows"], len(self.chunks) - base.meta["unique"])
                self.assertEqual(full.meta["draws"], base.meta["draws"] + full.meta["extra_prose_rows"])
                replay = plan(min_passes=1)
                for e in reversed(range(3)):
                    args = self.recs, 8, 0, seed, e, None, None
                    a, b = base.packed(*args)[0], full.packed(*args)[0]
                    self.assertTrue(torch.equal(a[a[:, 1] <= 100], b[b[:, 1] <= 100]))
                    self.assertTrue(torch.equal(b, replay.packed(*args)[0]))
                    self.assertEqual(len(b), full.count(e))
                    self.assertEqual(len(b), len(a) + len(full.places[e]) - len(base.places[e]))
                    for p, c in zip(full.places[e], full.chunks[e], strict=True):
                        self.assertEqual(b[p].tolist(), [0, *c.ids, 0])
                info = dict(seed=seed, config={"books": cfg}, dataset={"books": full.meta})
                corpus = books.Books(self.chunks, [], [], {})
                historical = {k: v for k, v in cfg.items() if k != "min_passes"}
                old = dict(seed=seed, config={"books": historical}, dataset={"books": base.meta})
                self.assertEqual(len(book_evidence.draw_counts(old, corpus)), base.meta["unique"])
                counts = book_evidence.draw_counts(info, corpus)
                self.assertEqual(counts, book_evidence.draw_counts(info, corpus, full))
                self.assertEqual(set(counts), {c.key for c in self.chunks})
                self.assertLessEqual(max(counts.values()), 2)
                full.meta["extra_prose_rows"] += 1
                with self.assertRaisesRegex(ValueError, "additional prose"):
                    book_evidence.draw_counts(info, corpus)

    def test_passes_can_outnumber_nsm_rows_and_do_not_apply_to_controls(self):
        for mode in ("mixed", "none", "levels"):
            cfg = dict(schedule=mode, share=0, min_passes=2, fixed_rows=True)
            plan = data.BookSchedule(self.recs[:2], self.chunks, cfg, 1, 8, 7, None, None)
            expected = self.chunks * 2 if mode == "mixed" else []
            self.assertCountEqual([c.key for c in plan.chunks[0]], [c.key for c in expected])
            rows, _ = plan.packed(self.recs[:2], 8, 0, 7, 0, None, None)
            self.assertEqual(len(rows), len(expected) + 2)
            self.assertEqual(int((rows[:, 1] <= 100).sum()), 2)

    def test_scarce_language_does_not_block_required_passes(self):
        cfg = dict(schedule="mixed", share=.05, fixed_rows=True, min_passes=1, max_work_share=.05)
        plan = data.BookSchedule(self.recs, self.chunks, cfg, 1, 8, 7, None, None)
        self.assertEqual(plan.meta["extra_prose_rows"], len(self.chunks))
        self.assertEqual(plan.meta["replaced_targets"], 0)
        self.assertCountEqual([c.key for c in plan.chunks[0]], [c.key for c in self.chunks])

    def test_perplexity_weights_tokens_and_excludes_close(self):
        held = [data.Chunk("a", "1", "k", array("I", [2] * n), 0.1, "h") for n in (1, 3)]
        rec = data.Record("a", "reading", 0, "", [1, 2, 3], [], "1", [(2, 4, 0)])
        def score(model, recs, eos):
            if recs[0].split == "reading":
                return [(None, np.array([False, False, True, False]), None)]
            return [(np.array([value] * len(r.ids) + [100]), None, None) for r, value in zip(recs, [1, 2])]
        with patch.object(evaluate, "score", score):
            got = evaluate.books(Mock(), books.Books([], held, [rec], {}), 0)
        self.assertAlmostEqual(got["held"]["all"]["perplexity"], math.exp(7 / 4))
        self.assertEqual(got["reading"]["all"]["accuracy"], 0)


class Comparisons(unittest.TestCase):
    def test_paired_decision(self):
        for values, expected in [([-0.01], "screen only"), ([-1, 0, 1], "inconclusive"),
                                 ([-2, -2, -2], "loss"), ([-0.1, 0, 0.1], "within margin")]:
            self.assertEqual(book_report.retention(values, 1.0)[0], expected)

    def test_control_and_fixed_test_set(self):
        run = dict(id="test", status="done", seed=1, smoke=False, steps=20, chat_steps=1,
                   config={"books": {"schedule": "none"}}, tokenizer={"tokenizer_sha256": "tokenizer"},
                   dataset={"version": "1", "books": {"schedule": "none", "manifest_sha256": "m",
                                                      "held_sha256": "passages"}},
                   result={"valid": {"accuracy": 0.8}, "probe": {"accuracy": 0.7},
                           "books": {"held": {"all": {"perplexity": 8}}, "reading": None}})
        run["config"]["books"]["fixed_rows"] = True
        full = copy.deepcopy(run)
        full["config"]["books"].update(schedule="mixed", min_passes=1)
        full["dataset"]["books"]["schedule"] = "mixed"
        full["steps"] += 2
        self.assertIn("mixed-full1", book_report.comparison([run, full]))
        full["config"]["books"]["min_passes"] = 0
        with self.assertRaisesRegex(ValueError, "matching main"):
            book_report.comparison([run, full])
        ordered = copy.deepcopy(run)
        ordered["config"]["books"]["schedule"] = ordered["dataset"]["books"]["schedule"] = "ordered"
        ordered["result"]["probe"]["accuracy"] = 0.69
        self.assertIn("-1.00", book_report.comparison([run, ordered]))
        ordered["dataset"]["books"]["questions_sha256"] = "different"
        with self.assertRaises(ValueError):
            book_report.comparison([run, ordered])


if __name__ == "__main__":
    unittest.main()
