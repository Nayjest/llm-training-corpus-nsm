"""`[books] context`: book passages in rows several times the model's context, the corpus in its own."""

import tomllib
import unittest
from array import array

import torch

from training import books, common, data, instructions, train
from training.model import build

EOS = 0


class Schedule(unittest.TestCase):
    """A passage takes `span` consecutive rows; NSM rows keep their order and their rows."""

    def setUp(self):
        # 101 records of six tokens: one a row of 8, so an epoch's rows are not a whole number of units
        self.recs = [data.Record("a", "train", i, str(i), [i + 1] * 6, [], level=0) for i in range(101)]
        self.chunks = [data.Chunk(lang, "1", f"{lang}:{i}", array("I", [201 + i] * 12), 0.0, f"{lang}{i}")
                       for lang in ("a", "b") for i in range(6)]

    def plan(self, span, **cfg):
        return data.BookSchedule(self.recs, self.chunks, dict(schedule="mixed", share=0.3, **cfg), 2, 8, 7,
                                 None, None, span=span)

    def test_a_passage_fills_its_rows_in_order(self):
        for fixed in (False, True):
            plan = self.plan(2, fixed_rows=fixed)
            for e in range(2):
                with self.subTest(fixed=fixed, epoch=e):
                    seqs, _ = plan.packed(self.recs, 8, EOS, 7, e, None, None)
                    self.assertEqual(len(seqs), plan.count(e))
                    self.assertEqual(len(seqs) % 2, 0)
                    self.assertTrue(plan.chunks[e])
                    self.assertEqual(len(plan.book_rows(e)), 2 * len(plan.chunks[e]))
                    for p, c in zip(plan.places[e], plan.chunks[e], strict=True):
                        row = seqs[2 * p:2 * p + 2].reshape(-1).tolist()
                        self.assertEqual(row[:c.size + 1], [EOS, *c.ids, EOS])
                        self.assertEqual(set(row[c.size + 1:]), {-1})

    def test_nsm_rows_keep_their_order(self):
        for fixed in (False, True):
            plan = self.plan(2, fixed_rows=fixed)
            for e in range(2):
                with self.subTest(fixed=fixed, epoch=e):
                    seqs, _ = plan.packed(self.recs, 8, EOS, 7, e, None, None)
                    nsm = data.packed(self.recs, 8, EOS, 7, e, None, None)[0].tolist()
                    nsm += [[EOS] + [-1] * 7] * (-len(nsm) % 2)        # the last unit's empty rows
                    if fixed:                                           # a passage replaces its unit
                        gone = {2 * p + k for p in plan.replaced[e] for k in range(2)}
                        nsm = [r for i, r in enumerate(nsm) if i not in gone]
                    book = set(plan.book_rows(e))
                    self.assertEqual([r.tolist() for i, r in enumerate(seqs) if i not in book], nsm)

    def test_corpus_rows_leave_out_every_passage_row(self):
        plan = self.plan(2, fixed_rows=True)
        seqs, _ = plan.packed(self.recs, 8, EOS, 7, 0, None, None)
        eligible = instructions.corpus_rows(seqs, None, plan, 0)
        self.assertEqual(sorted((~eligible).nonzero().flatten().tolist()), sorted(plan.book_rows(0)))

    def test_one_row_a_passage_is_the_schedule_of_before(self):
        plan = self.plan(1, fixed_rows=True)
        self.assertEqual(plan.book_rows(0), plan.places[0])
        self.assertEqual(plan.count(0), plan.units(0))


class LongRecords(unittest.TestCase):
    """`[books] records`: a record too long for a row of the context is read whole, once an
    epoch, in a long row of its own; one too long for a long row is left out."""

    def setUp(self):
        self.recs = [data.Record("a", "train", i, str(i), [i + 1] * 6, [], type="short", level=0)
                     for i in range(101)]
        # sizes 11 and 13 need a long row of 16 (span 2 of 8); 21 fits none
        self.long = [data.Record("a", "train", 200 + i, f"l{i}", [300 + i] * n, [], type="long",
                                 answers=[(n - 2, n, 1)], level=0)
                     for i, n in enumerate((10, 12, 10, 20))]
        self.all = self.recs + self.long
        self.chunks = [data.Chunk(lang, "1", f"{lang}:{i}", array("I", [201 + i] * 12), 0.0, f"{lang}{i}")
                       for lang in ("a", "b") for i in range(6)]

    def plan(self, records=True, **cfg):
        return data.BookSchedule(self.all, self.chunks, dict(schedule="mixed", share=0.3, **cfg), 2, 8, 7,
                                 None, None, span=2, records=records, eos=EOS)

    def test_each_long_record_once_an_epoch_in_a_long_row(self):
        for fixed in (False, True):
            plan = self.plan(fixed_rows=fixed)
            self.assertEqual(plan.meta["long_records"]["records"], 2 * 3)
            for e in range(2):
                with self.subTest(fixed=fixed, epoch=e):
                    seqs, _ = plan.packed(self.all, 8, EOS, 7, e, None, None)
                    self.assertEqual(len(seqs), plan.count(e))
                    longs = [(p, c) for p, c in zip(plan.places[e], plan.chunks[e]) if isinstance(c, data.Long)]
                    self.assertEqual(sorted(k for _, c in longs for k in c.kinds), ["long"] * 3)
                    seen = []
                    for p, c in longs:
                        self.assertTrue({2 * p, 2 * p + 1} <= set(plan.long_rows(e)))
                        row = seqs[2 * p:2 * p + 2].reshape(-1).tolist()
                        self.assertEqual(row[0], EOS)
                        at = 1
                        for size in c.pieces:           # each record whole, then its <|endoftext|>
                            self.assertEqual(row[at + size - 1], EOS)
                            seen.append(row[at:at + size - 1])
                            at += size
                        self.assertEqual(set(row[at:]), {-1})
                    self.assertEqual(sorted(seen), sorted(r.ids for r in self.long[:3]))

    def test_the_other_rows_are_those_of_a_run_without_them(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                with_long, without = self.plan(fixed_rows=fixed), self.plan(False, fixed_rows=fixed)
                self.assertEqual(without.meta.get("long_records"), None)
                for e in range(2):
                    a, _ = with_long.packed(self.all, 8, EOS, 7, e, None, None)
                    b, _ = without.packed(self.all, 8, EOS, 7, e, None, None)
                    gone = {2 * p + k for p, c in zip(with_long.places[e], with_long.chunks[e])
                            if isinstance(c, data.Long) for k in range(2)}
                    self.assertEqual([r.tolist() for i, r in enumerate(a) if i not in gone], b.tolist())
                    self.assertEqual(data.passages(with_long.chunks[e]), without.chunks[e])

    def test_coverage_counts_them(self):
        from training.coverage import Rows
        plan = self.plan(fixed_rows=True)
        trace = Rows()
        seqs, _ = plan.packed(self.all, 8, EOS, 7, 0, None, None, trace=trace)
        from collections import Counter, defaultdict
        totals = defaultdict(Counter)
        trace.count(totals, 0, len(seqs))
        self.assertEqual(totals["long"]["trained"], 3)
        self.assertEqual(totals["long"]["supervised_tokens"], 11 + 13 + 11)
        self.assertEqual(totals["long"]["answer_tokens"], 6)

    def test_records_need_long_rows(self):
        with self.assertRaises(ValueError):
            data.BookSchedule(self.all, self.chunks, dict(schedule="mixed", share=0.3), 2, 8, 7,
                              None, None, span=1, records=True)


class Asked(unittest.TestCase):
    """A long passage asked in questions keeps a row of the context for each passage it joins."""

    @classmethod
    def setUpClass(cls):
        from training import tokenizer
        from training.test_book_questions import books_text
        cfg = tomllib.loads((common.HERE / "configs/s-c-e10.toml").read_text(encoding="utf-8"))
        cls.tok = tokenizer.load(tokenizer.for_config(cfg, common.stats()["version"]))
        cls.chunks = []
        for lang in ("uk", "en"):
            for i, (text, other) in enumerate(books_text(lang, 3) * 2):
                ids = cls.tok.encode(text + " " + other, add_special_tokens=False).ids
                parts = [ids[:400], ids[400:800], ids[800:1100]]          # three passages of one section
                joined = array("I", [t for part in parts for t in part])
                cls.chunks.append(data.Chunk(lang, str(i % 3), f"{lang}:{i}+2", joined, 0.0, f"{lang}{i}",
                                             pieces=tuple(len(part) for part in parts)))

    def test_questions_in_short_rows_prose_in_long_ones(self):
        recs = [data.Record("uk", "train", i, str(i), [5] * 6, []) for i in range(800)]
        cfg = dict(schedule="mixed", share=0.2, fixed_rows=True, question_share=0.5)
        plan = data.BookSchedule(recs, self.chunks, cfg, 2, 512, 3, self.tok, {"corpus": 1.0}, span=4)
        asked = [c for e in plan.chunks for c in e if c.key.endswith("?")]
        prose = [c for e in plan.chunks for c in e if not c.key.endswith("?")]
        self.assertTrue(asked and prose)
        self.assertLessEqual(plan.meta["question_rows"], 3 * len(asked))
        self.assertGreater(plan.meta["question_rows"], len(asked))
        self.assertLess(sum(len(plan.long_rows(e)) for e in range(2)), sum(len(plan.book_rows(e)) for e in range(2)))
        for e in range(2):
            seqs, _ = plan.packed(recs, 512, EOS, 3, e, None, None)
            self.assertEqual(len(seqs), plan.count(e))
            long = set(plan.long_rows(e))
            self.assertTrue(long <= set(plan.book_rows(e)))
            for p, c in zip(plan.places[e], plan.chunks[e], strict=True):
                rows = seqs[4 * p:4 * p + 4]
                if not c.key.endswith("?"):
                    self.assertTrue({4 * p + k for k in range(4)} <= long)
                    continue
                self.assertEqual(len(c.pieces), 3)
                at = 0
                for k, size in enumerate(c.pieces):     # each row: its own <|endoftext|>, ids, close
                    self.assertEqual(rows[k, :size + 2].tolist(), [EOS, *c.ids[at:at + size], EOS])
                    self.assertEqual(set(rows[k, size + 2:].tolist()) - {-1}, set())
                    at += size
                self.assertEqual(rows[3, 0].item(), EOS)   # the fourth row is empty
                self.assertEqual(set(rows[3, 1:].tolist()), {-1})
                text = self.tok.decode(list(c.ids), skip_special_tokens=False)
                self.assertIn("\n> ", text)


class Joined(unittest.TestCase):
    """Consecutive passages of one section become one, up to the row's length."""

    def chunk(self, doc, i, n, part=0):
        return data.Chunk("a", "1", f"{doc}:{i}", array("I", [i + 1] * n), 0.25 * i, f"{doc}{i}", "g", part)

    def test_runs_break_at_gaps_sections_documents_and_length(self):
        chunks = [self.chunk("d", 0, 4), self.chunk("d", 1, 4), self.chunk("d", 2, 4),   # 0+1 fill 8
                  self.chunk("d", 4, 4),                                                   # 3 was left out
                  self.chunk("d", 5, 3, part=1),                                           # another section
                  self.chunk("e", 0, 3), self.chunk("e", 1, 3), self.chunk("e", 2, 2)]
        out = books.joined(chunks, 8, 4)
        self.assertEqual([c.key for c in out], ["d:0+1", "d:2", "d:4", "d:5", "e:0+2"])
        self.assertEqual(out[0].pieces, (4, 4))
        self.assertEqual(out[-1].pieces, (3, 3, 2))
        self.assertEqual(list(out[0].ids), [1] * 4 + [2] * 4)
        self.assertEqual(list(out[-1].ids), [1] * 3 + [2] * 3 + [3] * 2)
        self.assertIs(out[1], chunks[2])                  # a passage alone stays itself
        self.assertEqual(out[0].sampling_group, "g")
        self.assertAlmostEqual(out[-1].unseen, (0 * 3 + 0.25 * 3 + 0.5 * 2) / 8)
        self.assertEqual(sum(len(c.ids) for c in out), sum(len(c.ids) for c in chunks))

    def test_a_run_joins_at_most_as_many_passages_as_the_row_has_rows(self):
        chunks = [self.chunk("d", i, 2) for i in range(7)]
        self.assertEqual([c.key for c in books.joined(chunks, 100, 3)], ["d:0+2", "d:3+2", "d:6"])

    def test_the_row_is_a_multiple_of_the_context(self):
        self.assertEqual(books.book_context({}, 512), 512)
        self.assertEqual(books.book_context({"context": 2048}, 512), 2048)
        for bad in (1000, 256, "2048", 2048.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                books.book_context({"context": bad}, 512)


def tiny(context=32):
    cfg = tomllib.loads((common.HERE / "configs/4xs.toml").read_text(encoding="utf-8"))
    cfg["model"]["context"] = context
    return build(cfg, 97, EOS, 7)


class Step(unittest.TestCase):
    """A batch with a long row: the long row is read as one, the gradient is the batch's."""

    def setUp(self):
        torch.manual_seed(0)
        self.model = tiny().float()
        self.batch = torch.randint(1, 97, (8, 32))
        self.batch[:, 0] = EOS
        self.batch[3, 1:] = torch.randint(1, 97, (31,))   # rows 2 and 3: one passage of 64
        self.batch[3, 40 - 32:] = -1                       # it ends inside its second row
        self.batch[3, 40 - 32 - 1] = EOS
        self.batch[6, 5:] = -1
        self.long = torch.tensor([i in (2, 3) for i in range(8)])

    def grads(self, t, mask=None):
        self.model.zero_grad(set_to_none=True)
        loss, n = train.text_step(self.model, self.model.model, self.batch, t, EOS, mask,
                                  long_rows=self.long, span=2)
        return float(loss.detach()), int(n), [p.grad.detach().clone() for p in self.model.parameters()
                                              if p.grad is not None]

    def reference(self, mask=None):
        """The short rows and the long row apart, each loss weighted by its targets."""
        self.model.zero_grad(set_to_none=True)
        short, long = self.batch[~self.long], self.batch[self.long].reshape(1, 64)
        full = None
        if mask is not None:
            full = torch.ones(self.batch.shape, dtype=torch.bool)
            full[:len(mask)] = mask
        a, na = train.text_loss(self.model, self.model.model, short, len(short), EOS,
                                full[~self.long] if full is not None else None)
        b, nb = train.text_loss(self.model, self.model.model, long, 1, EOS)
        loss = (a * na + b * nb) / (na + nb)
        loss.backward()
        return float(loss.detach()), int(na + nb), [p.grad.detach().clone() for p in self.model.parameters()
                                                    if p.grad is not None]

    def same(self, got, want):
        self.assertAlmostEqual(got[0], want[0], places=5)
        self.assertEqual(got[1], want[1])
        for x, y in zip(got[2], want[2], strict=True):
            torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-6)

    def test_only_incomplete_short_slices_of_a_mixed_tail_are_eager(self):
        # Six short rows plus one double-width book row. Observe decoder
        # dispatch independently of CUDA availability and check the whole update.
        for batch, micro, eager, expected in (
                (8, 8, True, [(6, 32), (1, 64)]),
                (16, 16, True, [(1, 64)]),
                (16, 4, True, [(4, 32), (1, 64)]),
                (16, 2, True, [(2, 32)] * 3 + [(1, 64)]),
                (16, 16, False, [(6, 32), (1, 64)])):
            with self.subTest(batch=batch, micro=micro, eager=eager):
                seen = []

                def compiled(**kwargs):
                    seen.append(tuple(kwargs["input_ids"].shape))
                    return self.model.model(**kwargs)

                self.model.zero_grad(set_to_none=True)
                t = {"batch": batch, "micro_batch": micro}
                loss, n = train.text_step(self.model, compiled, self.batch, t, EOS,
                                          long_rows=self.long, span=2, eager_short_tail=eager)
                self.assertEqual(seen, expected)
                grads = [p.grad.detach().clone() for p in self.model.parameters() if p.grad is not None]
                self.same((float(loss), int(n), grads), self.reference())

    def test_the_long_row_is_one_row(self):
        self.same(self.grads({"batch": 8}), self.reference())

    def test_with_micro_batches_too(self):
        for micro in (2, 4):
            with self.subTest(micro=micro):
                self.same(self.grads({"batch": 8, "micro_batch": micro}), self.reference())

    def test_an_instruction_mask_stays_with_its_rows(self):
        mask = torch.ones(6, 32, dtype=torch.bool)       # a window ending inside the batch
        mask[1, :12] = False
        mask[4, 3:9] = False
        self.same(self.grads({"batch": 8}, mask), self.reference(mask))

    def test_half_a_long_row_is_refused(self):
        self.long[3] = False
        with self.assertRaises(ValueError):
            self.grads({"batch": 8})


class Identity(unittest.TestCase):
    """A run with long book rows has a name and a model config of its own; others do not change."""

    def cfg(self, **books):
        cfg = tomllib.loads((common.HERE / "configs/s-c-e10.toml").read_text(encoding="utf-8"))
        cfg["books"] = {k: v for k, v in cfg.get("books", {}).items() if k != "context"}
        cfg["books"].update(books)
        return cfg

    def test_the_release_sizes_read_long_book_rows(self):
        for size in ("s", "m", "l", "2xl"):
            cfg = tomllib.loads((common.HERE / f"configs/{size}-c-e10.toml").read_text(encoding="utf-8"))
            self.assertEqual(common.longest_row(cfg), 2048)
            self.assertIn("-long2048", common.run_name(cfg))
            span = books.book_context(common.book_config(cfg), cfg["model"]["context"]) // cfg["model"]["context"]
            self.assertEqual(cfg["train"]["batch"] % span, 0)
            self.assertFalse(cfg.get("skills") or cfg["data"].get("first"))

    def test_the_run_name(self):
        plain = common.run_name(self.cfg())
        self.assertNotIn("-long", plain)
        self.assertEqual(common.run_name(self.cfg(context=512)), plain)
        long = common.run_name(self.cfg(context=2048))
        self.assertIn("-long2048", long)
        self.assertEqual(long.replace("-long2048", ""), plain)

    def test_long_records_name_the_run(self):
        long = common.run_name(self.cfg(context=2048))
        named = common.run_name(self.cfg(context=2048, records=True))
        self.assertIn("-long2048-longrec", named)
        self.assertEqual(named.replace("-longrec", ""), long)
        with self.assertRaises(ValueError):
            common.book_config(self.cfg(context=2048, records="yes"))

    def test_the_longest_row(self):
        self.assertEqual(common.longest_row(self.cfg()), 512)
        self.assertEqual(common.longest_row(self.cfg(context=2048)), 2048)
        self.assertEqual(common.longest_row(self.cfg(context=2048, enabled=False)), 512)

    def test_the_model_knows_its_longest_row(self):
        cfg = tomllib.loads((common.HERE / "configs/4xs.toml").read_text(encoding="utf-8"))
        self.assertEqual(build(cfg, 97, EOS, 7).config.max_position_embeddings, cfg["model"]["context"])
        cfg["books"] = {"context": 4 * cfg["model"]["context"]}
        self.assertEqual(build(cfg, 97, EOS, 7).config.max_position_embeddings, 4 * cfg["model"]["context"])


if __name__ == "__main__":
    unittest.main()
