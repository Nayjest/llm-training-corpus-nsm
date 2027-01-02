"""Exercise the same chat path as both training entry points."""

from collections import Counter
import itertools
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import torch

from nsm import release
from nsm.core import choices, grounded, passage
from nsm.core.corpus import Item
from nsm.core.realize import Language
from training import book_questions, check_instructions, common, data, instructions, tokenizer
from training.chat_phase import continuation_rate, replay_sample
from training.model import build
from training.train import chat_phase, optimizer_of


LANGS = ("de", "en", "es", "fr", "pl", "uk")
ALWAYS = ("fact_gap", "fact_open", "fact_changed", "fact_extra")
PAIRED = ("fact_other", "fact_kept")
PARAPHRASE = ("fact_reword", "fact_retold")
RELATED = ALWAYS + PAIRED + PARAPHRASE


class Cases(unittest.TestCase):
    def test_seed_balance_and_diversity(self):
        def draw(seed):
            return list(itertools.islice(instructions.cases(LANGS, seed), 6144))

        rows = draw(12)
        self.assertEqual(rows, draw(12))
        self.assertNotEqual(rows, draw(13))
        self.assertEqual(len(set(prompt for _, _, prompt, _ in rows)), len(rows))
        self.assertEqual(Counter(lang for lang, *_ in rows), dict.fromkeys(LANGS, 1024))
        tasks = Counter(task for _, task, _, _ in rows)
        self.assertEqual(tasks, dict(repeat=768, fact_letter=768, find_number=768,
                                     find_name=384, find_letter=768, fact_name=384,
                                     **dict.fromkeys(ALWAYS, 384), **dict.fromkeys(PAIRED + PARAPHRASE, 192)))
        labels = Counter((lang, answer) for lang, _, _, answer in rows if answer in ("A.", "B."))
        self.assertEqual(labels, {(lang, label): 192 for lang in LANGS for label in ("A.", "B.")})
        for lang, task, prompt, answer in rows:
            self.assertTrue(answer.endswith("."))
            if answer not in ("A.", "B."):
                self.assertIn(answer[:-1], prompt)
            else:
                self.assertIn(answer + " ", prompt)
            if task == "repeat":
                self.assertIn(answer[0], prompt.splitlines()[-1])

    def test_fresh_training_draws_respect_the_release_probe(self):
        held = {code: release.Held.of(Language.load(code)) for code in LANGS}
        for codes in (("en", "es", "pl", "uk"), LANGS):
            for seed in (7919, 7921):
                stream = instructions.cases(codes, seed)
                rows = list(itertools.islice(stream, 384))
                self.assertEqual(Counter(row[0] for row in rows), dict.fromkeys(codes, 384 // len(codes)))
                for code, _, prompt, answer in rows:
                    text = choices.text_of(prompt, answer)
                    self.assertFalse(held[code].shows(Item("instruction", text=text)), text)

    def test_answer_from_text(self):
        langs = {code: Language.load(code) for code in LANGS}
        for lang, task, prompt, answer in itertools.islice(instructions.cases(LANGS, 19), 1920):
            if task in RELATED:
                self.assertEqual(choices.read_answer(langs[lang], prompt), answer)
                continue
            if task == "repeat":
                continue
            lines = prompt.splitlines()
            suffix = lines.pop()
            options = {line[0]: line[3:] for line in lines if line.startswith(("A. ", "B. "))}
            body, = [line for line in lines if not line.startswith(("A. ", "B. "))]
            f = langs[lang].choices
            if task.startswith("fact"):
                # Recover the action from the question, then the actor from the two facts.
                action, = [i for i, question in enumerate(f["ask"]) if body.endswith(question)]
                predicate = f["fact"][action].removeprefix("{x}")
                left, _ = body.rsplit(predicate, 1)
                target = left.split(". ")[-1]
            else:
                target, = [x for x in options.values() if any(
                    form.format(x=x) == body for form in f["find"])]
            if suffix in f["letter"]:
                self.assertEqual(options[answer[:-1]], target)
            else:
                self.assertIn(suffix, f["number"] if task == "find_number" else f["name"])
                self.assertEqual(answer, target + ".")

    def test_diagnostic(self):
        found = check_instructions.questions(LANGS)
        self.assertEqual(set(found), {"named_word", "named_letter", "fact_word", "fact_letter"})
        for task, rows in found.items():
            self.assertEqual(len(rows), len(LANGS) * 96)
            self.assertEqual(len(set(text for _, text, _ in rows)), len(rows))
            for i in range(0, len(rows), 4):
                group = rows[i:i+4]
                self.assertEqual(len(set(key for key, _, _ in group)), 1)
                names = []
                for _, text, answer in group:
                    a, b, *_ = text.splitlines()
                    if task.endswith("letter"):
                        names.append({"A.": a[3:], "B.": b[3:]}[answer])
                    else:
                        self.assertIn(answer, (a[3:], b[3:]))
                        names.append(answer)
                self.assertEqual(names[::2], names[1::2])
                self.assertNotEqual(names[0], names[2])
        self.assertTrue(check_instructions.correct("Олена", "олена.", True))
        self.assertFalse(check_instructions.correct("Олена", "Олена.", False))
        self.assertFalse(check_instructions.correct("Олена", "A.", True))
        self.assertFalse(check_instructions.correct("A.", "A. Олена", True))

    def test_fact_diagnostic_keeps_both_actions_out_of_the_training_generator(self):
        for line in Path(check_instructions.__file__).with_suffix(".tsv").read_text("utf-8").splitlines():
            code, first, second, ask_first, ask_second, *_ = line.split("\t")
            forms = Language.load(code).choices
            self.assertTrue({first, second}.isdisjoint(t.replace("{x}", "{name}") for t in forms["fact"]))
            self.assertTrue({ask_first, ask_second}.isdisjoint(forms["ask"]))
            lang = Language.load(code)
            questions = {grounded.question(lang, p, k) for p in grounded.PREDICATES
                         for k in grounded.forms(lang, p)}
            self.assertTrue({ask_first, ask_second}.isdisjoint(questions))

    def test_without_options(self):
        rows = check_instructions.questions(LANGS, options=False)
        self.assertEqual(set(rows), {"named_word", "fact_word"})
        for task, items in rows.items():
            full = check_instructions.questions(LANGS)[task]
            self.assertEqual(len(items), 48 * len(LANGS))
            self.assertEqual(items, [(key, text.split("\n", 2)[2], answer)
                                     for key, text, answer in full[::2]])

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

    def test_whole_families_use_the_name_pair_split(self):
        langs = {code: Language.load(code) for code in LANGS}
        for testing in (False, True):
            examples = instructions.cases(LANGS, 7919, testing=testing)
            rows = list(itertools.islice(examples, 64 * len(LANGS)))
            for code, lang in langs.items():
                pairs, positions, predicates = {}, Counter(), Counter()
                left, right = passage.wordings()[code]["quote"]
                for c, task, prompt, answer in rows:
                    if c != code or task not in RELATED:
                        continue
                    text, question = prompt.split("\n", 1)
                    facts = grounded.read_facts(lang, text)
                    a, b = dict.fromkeys(f.who for f in facts)
                    self.assertEqual(instructions.held_out("name", a, b), testing)
                    pairs.setdefault(tuple(sorted((a, b))), {})[task] = text
                    if task == "fact_extra":
                        predicates.update(f.pred for f in facts)
                    if task == "fact_gap":
                        self.assertGreaterEqual(len(answer.removesuffix(".")), book_questions.LETTERS)
                        self.assertEqual(book_questions.solve(code, text, question), ("gap_open", answer))
                        span = question.partition(left)[2].rpartition(right)[0]
                        positions["first" if span.startswith("___") else
                                  "last" if span.endswith("___.") else "middle"] += 1
                self.assertEqual(positions, {"first": 1, "middle": 2, "last": 1})
                self.assertEqual(predicates, dict.fromkeys(grounded.PREDICATES, 1))
                self.assertEqual(len(pairs), 4)
                for group in pairs.values():
                    self.assertTrue(set(ALWAYS) <= group.keys())
                    self.assertEqual(len(set(PARAPHRASE) & group.keys()), 1)
                    paired, = set(PAIRED) & group.keys()
                    self.assertEqual(group[paired], group["fact_open" if paired == "fact_other" else "fact_changed"])

    def test_four_language_window_balances_six_scenes_per_language(self):
        codes = ("en", "es", "pl", "uk")
        for seed in (7919, 7920, 7921):
            rows = list(itertools.islice(instructions.cases(codes, seed), 384))
            for code in codes:
                left, right = passage.wordings()[code]["quote"]
                gaps, sides = Counter(), Counter()
                for c, task, prompt, answer in rows:
                    if c != code or task not in RELATED:
                        continue
                    if task == "fact_gap":
                        span = prompt.partition(left)[2].rpartition(right)[0]
                        self.assertGreaterEqual(len(answer.removesuffix(".")), book_questions.LETTERS)
                        gaps["first" if span.startswith("___") else
                             "last" if span.endswith("___.") else "middle"] += 1
                    else:
                        sides[prompt.startswith(answer[:-1] + " ")] += 1
                self.assertEqual(gaps["middle"], 3)
                self.assertEqual(sorted([gaps["first"], gaps["last"]]), [1, 2])
                self.assertEqual(sides, {True: 15, False: 15})

    def test_every_recipe_and_language_has_the_same_budget(self):
        for path in common.config_files():
            cfg = tomllib.loads(path.read_text(encoding="utf-8"))
            with self.subTest(path=path):
                self.assertEqual(sorted(cfg["data"]["languages"]), sorted(LANGS))
                self.assertNotIn("refinement", cfg.get("chat", {}))
                self.assertEqual(common.instruction_rate(cfg), 0.5)
                self.assertTrue(common.run_name(cfg, versioned=False).endswith("-inplace0.5"))
                cfg.setdefault("chat", {})["instruction_rate"] = 0
                self.assertNotIn("-inplace", common.run_name(cfg))
        n = round(common.INSTRUCTION_ROWS * .5)
        self.assertEqual(n, 384)
        for langs, labels in ((("en", "es", "pl", "uk"), 96), (LANGS, 144)):
            examples = list(itertools.islice(instructions.cases(langs, 7921), n))
            self.assertEqual(Counter(x[0] for x in examples), dict.fromkeys(langs, n // len(langs)))
            self.assertEqual(sum(x[-1] in ("A.", "B.") for x in examples), labels)
            self.assertEqual(sum(x[1] == "find_letter" for x in examples), labels - 96)
            self.assertEqual(sum(x[1] in RELATED for x in examples), 144)

    def test_continuation_does_not_repeat_a_bounded_window(self):
        for cfg in ({}, {"chat": {"instruction_rate": .5, "refinement": {"steps": 96}}},
                    {"chat": {"instruction_rate": .5, "instruction_rows": 768}}):
            self.assertEqual(continuation_rate(cfg), 0)
            self.assertEqual(continuation_rate(cfg, .25), .25)
        self.assertEqual(continuation_rate({"chat": {"instruction_rate": .1}}), .1)

    def test_replay_sample(self):
        rows = list(range(100))
        sample = replay_sample(rows, 7, "en", 10)
        self.assertEqual(len(set(sample)), 10)
        self.assertEqual(sample, replay_sample(rows, 7, "en", 10))
        self.assertNotEqual(sample, replay_sample(rows, 7, "uk", 10))
        self.assertNotEqual(sample, replay_sample(rows, 8, "en", 10))
        self.assertEqual(rows, list(range(100)))

    def test_identity_and_validation(self):
        cfg = {"name": "q", "chat": {"enabled": True}, "books": {"enabled": False}}
        cfg["chat"]["instruction_rate"] = 0
        self.assertEqual(common.run_name(cfg), "q-qwen3v1")
        cfg["chat"]["instruction_rate"] = .5
        self.assertEqual(common.run_name(cfg), "q-inplace0.5-qwen3v1")
        for bad in (1.01, -.1, True, "0.5", float("nan")):
            cfg["chat"]["instruction_rate"] = bad
            with self.assertRaises(ValueError):
                common.run_name(cfg)
        self.assertEqual(common.instruction_rate({"chat": {"enabled": False, "instruction_rate": .1}}), .1)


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

    def test_long_question_uses_room_that_a_shorter_one_can_spare(self):
        rows = list(itertools.islice(instructions.cases(["en"], 7919), 32))
        short = next(r for r in rows if r[1] == "repeat")
        long = next(r for r in rows if r[1] == "fact_gap")
        for chat in (True, False):
            def encoded(row):
                _, _, prompt, answer = row
                text = choices.text_of(prompt, answer)
                if chat:
                    text, _ = data.chat_layout_text([dict(role="user", content=prompt),
                                                     dict(role="assistant", content=answer)])
                return self.tok.encode(text, add_special_tokens=False).ids + [self.eos]

            expected = [encoded(long), encoded(short)]
            self.assertGreater(len(expected[0]), len(expected[1]))
            seqs = torch.full((2, 128), self.eos, dtype=torch.int32)
            for i, ids in enumerate(expected):
                seqs[i, -len(ids):] = -1
            with patch.object(instructions, "cases", return_value=iter((short, long))):
                masks = torch.zeros_like(seqs)
                stats = instructions.insert(seqs, masks, self.tok, self.eos, ["en"], 0, 1, chat=chat)
            self.assertEqual(stats["records"], 2)
            for i, ids in enumerate(expected):
                self.assertEqual(seqs[i, -len(ids):].tolist(), ids)
                reply = self.tok.decode(seqs[i, masks[i].bool()].tolist(), skip_special_tokens=False)
                self.assertEqual(reply.strip(), (long, short)[i][-1] + (common.END if chat else common.EOS))

    def test_main_window_keeps_first_pass_offsets_skills_books_and_cutoff(self):
        class Schedule:
            places = [[0, 3]]

            def count(self, epoch):
                return 8

            def book_rows(self, epoch):
                return self.places[epoch]

        # Two leading rows, two skill slots and eight ordinary text slots.
        skills = torch.tensor([i in (2, 5) for i in range(12)])
        original = torch.full((12, 512), -1, dtype=torch.int32)
        original[:, :80] = self.eos
        original[5] = -1       # a lazy skill slot
        for chat in (True, False):
            def window():
                seqs = original.clone()
                keep, stats = instructions.main_window(
                    seqs, 10, skills, Schedule(), 0, self.tok, self.eos, LANGS, 4, 1, chat)
                return seqs, keep, stats

            seqs, keep, stats = window()
            again, again_keep, again_stats = window()
            self.assertTrue(torch.equal(seqs, again) and torch.equal(keep, again_keep))
            self.assertEqual(stats, again_stats)
            self.assertEqual(stats["records"], 6)
            self.assertTrue(torch.equal(seqs[original >= 0], original[original >= 0]))
            for i in (2, 3, 5, 7, 10, 11):
                self.assertTrue(torch.equal(seqs[i], original[i]))
            self.assertTrue(keep[:, :80].all())
            self.assertEqual(int(((seqs[:len(keep)] >= 0) & keep)[:, 80:].sum()), stats["answer_tokens"])
            prompt = self.tok.decode(seqs[0, 80:][seqs[0, 80:] >= 0].tolist(), skip_special_tokens=False)
            self.assertIn("<|assistant|>" if chat else "\n< ", prompt)
            self.assertFalse(keep[0, 80])

    def test_main_window_caps_the_number_of_attempts(self):
        seqs = torch.full((900, 512), -1, dtype=torch.int32)
        seqs[:, :20] = self.eos
        keep, stats = instructions.main_window(
            seqs, 900, None, None, 0, self.tok, self.eos, LANGS, 4, .5, False)
        self.assertEqual(stats["records"], 384)
        self.assertEqual(stats["by_language"], dict.fromkeys(LANGS, 64))
        self.assertEqual({k: stats["by_task"][k] for k in RELATED},
                         {**dict.fromkeys(ALWAYS, 24), **dict.fromkeys(PAIRED + PARAPHRASE, 12)})
        self.assertEqual(len(keep), 768)
        self.assertTrue((seqs[768:, 20:] == -1).all())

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
