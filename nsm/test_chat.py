"""python -m unittest nsm.test_chat

The record <-> messages split of `nsm.chat`, checked on the released
records themselves: every assistant turn is a `< ` line of its record, no
record without an answer line is anything but a `defrule`, and splitting
the rendered-back text gives the same messages. The `training.chat`
rendering, trimming and loop are checked here too, on a fake model, so
they run where torch is not installed: `training.chat` imports it only
when a real model is loaded.
"""

from __future__ import annotations

import contextlib
import io
import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nsm.chat import (answer_spans, corpus_of, export, messages_of, messages_of_prompt, prompt_of, reply_of,
                      system_lines_for)
from nsm.core import yamlio
from nsm.core.realize import Language

ROOT = Path(__file__).resolve().parent.parent
# the languages the datasets hold; a language added waits for its
# release while one is pending (NSM_RELEASE_PENDING=1)
LANGS = tuple(c for c in Language.available()
              if (ROOT / "datasets" / c).is_dir() or not os.environ.get("NSM_RELEASE_PENDING") == "1")

PQ = "Kate had a cat. She gave it to Tom.\n> Who has the cat?\n< Tom.\n> Why?\n< Because she gave it."
QP = "> Who left the cup at home?\nKate left the cup at home and went away.\n< Kate."
QQ = "> The word «find» means to know where something is.\n> Say something with «find».\n< I found the key."
BLOCK = ("File people.csv:\nname,age\nKate,34\n> Write it as JSON.\n< ```json\n"
         '[{"name": "Kate", "age": 34}]\n```\n> How old is Kate?\n< 34.')


class Split(unittest.TestCase):
    def test_text_then_question(self) -> None:
        self.assertEqual(messages_of(PQ), [
            {"role": "user", "content": "Kate had a cat. She gave it to Tom.\nWho has the cat?"},
            {"role": "assistant", "content": "Tom."},
            {"role": "user", "content": "Why?"},
            {"role": "assistant", "content": "Because she gave it."}])

    def test_question_then_text(self) -> None:
        self.assertEqual(messages_of(QP)[0],
                         {"role": "user", "content": "Who left the cup at home?\nKate left the cup at home and went away."})

    def test_two_instructions_are_one_turn(self) -> None:
        messages = messages_of(QQ)
        self.assertEqual(len(messages), 2)
        self.assertIn("\n", messages[0]["content"])

    def test_no_answer_is_none(self) -> None:
        self.assertIsNone(messages_of("Слово «знайти» означає знати, де щось є. Дана знайшла книжку."))
        self.assertIsNone(messages_of("A definition and a case, no conclusion.\n"))

    def test_an_answer_without_a_question(self) -> None:
        with self.assertRaises(ValueError):
            messages_of("< Tom.")


class Render(unittest.TestCase):
    def test_text_then_question_comes_back_exactly(self) -> None:
        self.assertEqual(corpus_of(messages_of(PQ)), PQ)

    def test_question_first_comes_back_by_convention(self) -> None:
        # The messages of PQ and of QP differ only in which line was the
        # question; the renderer puts `>` on the first turn's last line.
        self.assertEqual(corpus_of(messages_of(QP)),
                         "Who left the cup at home?\n> Kate left the cup at home and went away.\n< Kate.")
        self.assertEqual(messages_of(corpus_of(messages_of(QP))), messages_of(QP))
        self.assertEqual(messages_of(corpus_of(messages_of(QQ))), messages_of(QQ))

    def test_prompt_ends_at_the_answer_line(self) -> None:
        messages = [{"role": "system", "content": "Be brief."}, *messages_of(PQ)[:3]]
        self.assertEqual(prompt_of(messages),
                         "Be brief.\nKate had a cat. She gave it to Tom.\n> Who has the cat?\n< Tom.\n> Why?\n<")

    def test_a_prompt_read_back_as_its_turns(self) -> None:
        prompt = "Kate had a cat. She gave it to Tom.\n> Who has the cat?\n< Tom.\n> Why?\n<"
        self.assertEqual(messages_of_prompt(prompt), messages_of(PQ)[:3])
        self.assertEqual(messages_of_prompt(prompt_of(messages_of(PQ)[:3])), messages_of(PQ)[:3])
        self.assertEqual(messages_of_prompt("> What did I ask?\n<"),
                         [{"role": "user", "content": "What did I ask?"}])
        self.assertEqual(messages_of_prompt("Megan put her cup under the bed."),
                         [{"role": "user", "content": "Megan put her cup under the bed."}])
        with self.assertRaises(ValueError):
            messages_of_prompt("> Who?\n< Tom.")          # nothing left to answer

    def test_bad_conversations(self) -> None:
        with self.assertRaises(ValueError):
            prompt_of(messages_of(PQ))                    # ends with an answer
        with self.assertRaises(ValueError):
            corpus_of([{"role": "user", "content": "Who?"}, {"role": "system", "content": "Late."}])
        with self.assertRaises(ValueError):
            corpus_of([{"role": "user", "content": "  "}])
        with self.assertRaises(ValueError):
            corpus_of([{"role": "assistant", "content": "Tom."}])
        with self.assertRaises(ValueError):              # two user turns in a row
            corpus_of([{"role": "user", "content": "Who?"}, {"role": "user", "content": "Why?"}])
        with self.assertRaises(ValueError):              # a plain line looking marked
            corpus_of([{"role": "user", "content": "Kate had a cat.\n< not a turn\nWho?"},
                       {"role": "assistant", "content": "Tom."}])
        with self.assertRaises(ValueError):
            corpus_of([{"role": "system", "content": "> Be brief."},
                       {"role": "user", "content": "Who?"}])


class Blocks(unittest.TestCase):
    """An answer of several lines: a fenced block from its `< ` line
    through its closing fence, one assistant turn, fence and all."""

    def test_a_block_is_one_answer(self) -> None:
        self.assertEqual(messages_of(BLOCK), [
            {"role": "user", "content": "File people.csv:\nname,age\nKate,34\nWrite it as JSON."},
            {"role": "assistant", "content": '```json\n[{"name": "Kate", "age": 34}]\n```'},
            {"role": "user", "content": "How old is Kate?"},
            {"role": "assistant", "content": "34."}])
        self.assertEqual(answer_spans(BLOCK.split("\n")), [(4, 7), (8, 9)])

    def test_a_block_comes_back_exactly(self) -> None:
        self.assertEqual(corpus_of(messages_of(BLOCK)), BLOCK)
        prompt = prompt_of(messages_of(BLOCK)[:3])
        self.assertTrue(prompt.endswith("```\n> How old is Kate?\n<"))
        self.assertEqual(messages_of_prompt(prompt), messages_of(BLOCK)[:3])

    def test_a_fence_in_the_question_is_text(self) -> None:
        text = "> Sort the keys.\n```json\n{\"b\": 1, \"a\": 2}\n```\n< ```json\n{\"a\": 2, \"b\": 1}\n```"
        messages = messages_of(text)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertTrue(messages[0]["content"].endswith("```"))
        self.assertEqual(messages_of(corpus_of(messages)), messages)

    def test_inline_backticks_are_one_line(self) -> None:
        self.assertEqual(messages_of("> Which key?\n< ```a``` and then\nmore text")[1],
                         {"role": "assistant", "content": "```a``` and then"})

    def test_bad_blocks(self) -> None:
        with self.assertRaises(ValueError):              # never closed
            messages_of("> Write it as CSV.\n< ```csv\nname,age")
        with self.assertRaises(ValueError):              # a turn inside the block
            messages_of("> Write it as CSV.\n< ```csv\n> name,age\n```")
        with self.assertRaises(ValueError):              # several lines and no fence
            corpus_of([{"role": "user", "content": "Who?"}, {"role": "assistant", "content": "Tom\nand Kate."}])
        with self.assertRaises(ValueError):              # a fence not closed
            corpus_of([{"role": "user", "content": "CSV?"}, {"role": "assistant", "content": "```csv\na,b"}])
        with self.assertRaises(ValueError):              # a fence alone
            corpus_of([{"role": "user", "content": "CSV?"}, {"role": "assistant", "content": "```"}])
        with self.assertRaises(ValueError):              # closed before its end
            corpus_of([{"role": "user", "content": "CSV?"},
                       {"role": "assistant", "content": "```\na\n```\nb\n```"}])
        with self.assertRaises(ValueError):              # a line inside looks like a turn
            corpus_of([{"role": "user", "content": "CSV?"}, {"role": "assistant", "content": "```\n< a\n```"}])

    def test_a_reply_is_cut_where_its_answer_ends(self) -> None:
        self.assertEqual(reply_of("Tom.\n> Why?\n< Because."), "Tom.")
        self.assertEqual(reply_of("```csv\nname,age\nKate,34\n```\n> Why?"), "```csv\nname,age\nKate,34\n```")
        self.assertEqual(reply_of("```csv\nname,age\nKate,3"), "```csv\nname,age\nKate,3")    # not closed: all
        self.assertEqual(reply_of("```a``` is it\nnext"), "```a``` is it")
        self.assertEqual(reply_of(" ```\n42\n```\n> Why?"), " ```\n42\n```")         # after "<"


class Records(unittest.TestCase):
    def test_every_released_record(self) -> None:
        for lang in LANGS:
            for split in ("train", "valid", "probe"):
                text = (ROOT / "datasets" / lang / f"{split}.txt").read_text(encoding="utf-8")
                for record in text.rstrip("\n").split("\n\n"):
                    if not record:
                        continue
                    with self.subTest(lang=lang, split=split, record=record[:40]):
                        messages = messages_of(record)
                        if messages is None:
                            self.assertNotIn("< ", record)
                            continue
                        lines = record.split("\n")
                        answers = ["\n".join([lines[a][2:], *lines[a + 1:b]])
                                   for a, b in answer_spans(lines)]
                        self.assertEqual([m["content"] for m in messages if m["role"] == "assistant"],
                                         answers)
                        self.assertEqual(messages_of(corpus_of(messages)), messages)

    def test_no_answer_records_are_defrule(self) -> None:
        for lang in LANGS:
            rows = yamlio.loads((ROOT / "datasets" / lang / "records.yaml").read_text("utf-8"))
            for row in rows:
                if messages_of(row["text"]) is None:
                    self.assertEqual(row["type"], "defrule", row["text"][:60])

    def test_a_rule_line_is_a_system_turn(self) -> None:
        rule = "Answer only from what is said."
        text = f"{rule}\nKate had a cat.\n> Who has it?\n< Tom."
        messages = messages_of(text, {rule})
        self.assertEqual(messages[0], {"role": "system", "content": rule})
        self.assertEqual(messages_of(corpus_of(messages), {rule}), messages)
        self.assertEqual(messages_of(text)[0]["role"], "user")   # without the wordings it stays text

    def test_the_languages_system_lines(self) -> None:
        for lang in LANGS:
            lines = system_lines_for(lang)
            self.assertTrue(lines, lang)
            # every released logic or relation record that opens with one
            # of them exports it as a system turn, and round-trips
            rows = yamlio.loads((ROOT / "datasets" / lang / "records.yaml").read_text("utf-8"))
            ruled = [r for r in rows if r["type"] in ("logic", "relation")
                     and r["text"].split("\n")[0] in lines]
            self.assertTrue(ruled, lang)
            for row in ruled[:5]:
                messages = messages_of(row["text"], lines)
                self.assertEqual(messages[0]["role"], "system")
                self.assertEqual(messages_of(corpus_of(messages), lines), messages)

    def test_export(self) -> None:
        rows = export("en", limit=3)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(set(row) - {"word"}, {"type", "split", "layer", "messages"})
            self.assertEqual(row["messages"][0]["role"], "user")
        with self.assertRaises(ValueError):
            export("en", limit=-1)

    def test_export_cli_creates_the_out_folder(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "sub" / "chat.jsonl"
            run = subprocess.run([sys.executable, "-m", "nsm.chat", "--lang", "en",
                                  "--limit", "1", "--out", str(out)],
                                 cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(out.read_text("utf-8").splitlines()), 1)


class FakeTok:
    chat_template = None

    def encode(self, text, add_special_tokens=False):
        return text.split()


class FakeTokTemplate(FakeTok):
    chat_template = "<|system|>..."

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
        out = "".join(f"<|{m['role']}|>\n{m['content']}<|end|>\n" for m in messages)
        return out + ("<|assistant|>\n" if add_generation_prompt else "")


class FakeAsk:
    def __init__(self, reply=" Tom.", replies=None):
        self.reply, self.prompts, self.stops = reply, [], []
        self.replies = list(replies or [])
        self.last = {"tokens": 3, "seconds": 0.1}

    def generate(self, prompt, max_new=100, stop=None, temperature=0.0, stream=None):
        self.prompts.append(prompt)
        self.stops.append(stop)
        reply = self.replies.pop(0) if self.replies else self.reply
        text = reply[:reply.index(stop)] if stop and stop in reply else reply
        if stream:
            stream(text)
        return text


class ChatModel(unittest.TestCase):
    def chat_model(self, tok, reply=" Tom."):
        from training.chat import Model
        return Model(FakeAsk(reply), tok)

    def test_fallback_prompt_and_reply(self) -> None:
        m = self.chat_model(FakeTok())
        seen = []
        reply = m.chat(messages_of(PQ)[:1], stream=seen.append)
        self.assertEqual(reply, "Tom.")
        self.assertEqual(seen, ["Tom."])
        self.assertTrue(m.model.prompts[0].endswith("\n<"))
        self.assertEqual(m.model.stops, ["\n"])

    def test_template_prompt_and_end_of_turn(self) -> None:
        m = self.chat_model(FakeTokTemplate(), reply="Tom.<|end|>and more")
        self.assertTrue(m.has_template)
        self.assertEqual(m.chat([{"role": "user", "content": "Who?"}]), "Tom.")
        self.assertIn("<|assistant|>\n", m.model.prompts[0])
        self.assertEqual(m.model.stops, ["<|end|>"])

    def test_the_template_takes_a_turn_that_looks_like_the_corpus_format(self) -> None:
        m = self.chat_model(FakeTokTemplate(), reply="Tom.<|end|>")
        messages = [{"role": "user", "content": "Kate had a cat.\nWho has it?"},
                    {"role": "assistant", "content": "Tom.\n> Why?\n< Kate gave it."},
                    {"role": "user", "content": "Why?"}]
        self.assertEqual(m.chat(messages), "Tom.")
        with self.assertRaises(ValueError):
            self.chat_model(FakeTok()).chat(messages)       # the corpus format cannot hold it

    def test_a_run_not_trained_in_the_template_is_asked_in_the_corpus_format(self) -> None:
        from training.chat import Model
        m = Model(FakeAsk(" Tom."), FakeTokTemplate(), layout="corpus")
        self.assertFalse(m.has_template)
        self.assertEqual(m.chat(messages_of(PQ)[:1]), "Tom.")
        self.assertTrue(m.model.prompts[0].endswith("\n<"))
        self.assertNotIn("<|user|>", m.model.prompts[0])
        self.assertTrue(Model(FakeAsk(), FakeTokTemplate(), layout="chat").has_template)
        self.assertFalse(Model(FakeAsk(), FakeTok(), layout="chat").has_template)

    def test_the_layout_is_what_the_run_was_trained_on(self) -> None:
        from training.chat import trained_layout
        self.assertEqual(trained_layout({"dataset": {"layouts": {"corpus": 1.0}}, "chat_steps": 0}), "corpus")
        self.assertEqual(trained_layout({"dataset": {"version": "0.1.0"}}), "corpus")   # before layouts
        self.assertEqual(trained_layout({"dataset": {"layouts": {"chat": 0.4, "corpus": 0.6}}}), "chat")
        phase = {"dataset": {"layouts": {"corpus": 1.0}}, "chat_steps": 600}
        self.assertEqual(trained_layout(phase), "chat")
        self.assertEqual(trained_layout(phase, "best"), "corpus")      # best/ is the main phase's

    def test_the_chat_phase_warms_up_then_falls_to_zero(self) -> None:
        from training.chat_phase import lr_schedule
        at = lr_schedule(2e-4, 600, warmup=20)
        self.assertAlmostEqual(at(0), 1e-5)
        self.assertAlmostEqual(at(19), 2e-4)
        self.assertAlmostEqual(at(20), 2e-4)
        self.assertAlmostEqual(at(600), 0.0)
        falling = [at(s) for s in range(20, 601)]
        self.assertEqual(falling, sorted(falling, reverse=True))

    def test_trim_keeps_the_system_and_the_text(self) -> None:
        from training.chat import trim
        messages = ([{"role": "system", "content": "Be brief."},
                     {"role": "user", "content": "text here"}]
                    + [{"role": role, "content": f"turn {n}"}
                       for n in range(3) for role in ("user", "assistant")]
                    + [{"role": "user", "content": "last?"}])
        words = lambda ms: sum(len(m["content"].split()) for m in ms)
        kept, dropped = trim(messages, words, budget=words(messages[:2]) + 2)
        self.assertEqual(dropped, 3)
        self.assertEqual(kept, messages[:2] + messages[-1:])

    def test_chat_trims_a_copy_and_says_too_long(self) -> None:
        m = self.chat_model(FakeTok())
        messages = [{"role": "user", "content": "a b c"},
                    {"role": "assistant", "content": "gone"},
                    {"role": "user", "content": "dropme"},
                    {"role": "assistant", "content": "alsogone"},
                    {"role": "user", "content": "last?"}]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(m.chat(messages, max_new=500), "Tom.")
        self.assertIn("dropped", err.getvalue())
        self.assertNotIn("dropme", m.model.prompts[0])
        self.assertEqual(len(messages), 5)               # the caller's list is untouched
        with self.assertRaises(ValueError):
            m.chat([{"role": "user", "content": " ".join(["word"] * 20)}], max_new=505)
        with self.assertRaises(ValueError):
            m.chat([{"role": "user", "content": "Who?"}], max_new=0)


class Terminal(unittest.TestCase):
    def test_colour_codes_take_no_room_in_a_readline_prompt(self) -> None:
        from training.terminal import prompt
        text = "\033[1m\033[36myou ›\033[0m \033[36m"
        self.assertEqual(prompt(text, editing=False), text)
        self.assertEqual(prompt(text, editing=True),
                         "\001\033[1m\002\001\033[36m\002you ›\001\033[0m\002 \001\033[36m\002")

    def test_no_readline_on_windows(self) -> None:
        from training.terminal import line_editing
        with mock.patch("importlib.import_module") as imported:
            self.assertFalse(line_editing(windows=True))
        imported.assert_not_called()


class Loop(unittest.TestCase):
    def test_commands(self) -> None:
        from training.chat import Model, loop
        m = Model(FakeAsk(), FakeTok())
        with tempfile.TemporaryDirectory() as folder:
            saved = str(Path(folder) / "chat.json")
            lines = iter(["Kate had a cat.\\nWho has it?", "/history", "/undo",
                          "Kate had a cat.\\nWho has it?", "/retry", f"/save {saved}", "/quit"])
            out = io.StringIO()
            with mock.patch("builtins.input", lambda prompt="": next(lines)), \
                    contextlib.redirect_stdout(out):
                loop(m)
            self.assertEqual(len(m.model.prompts), 3)    # ask, ask again, retry
            self.assertIn("corpus format", out.getvalue())
            self.assertIn("< Tom.", out.getvalue())
            messages = json.loads(Path(saved).read_text("utf-8"))
            self.assertEqual(messages[-1], {"role": "assistant", "content": "Tom."})

    def test_an_empty_reply_does_not_poison_the_conversation(self) -> None:
        from training.chat import Model, loop
        m = Model(FakeAsk(replies=["", " Tom."]), FakeTok())
        with tempfile.TemporaryDirectory() as folder:
            saved = str(Path(folder) / "chat.json")
            lines = iter(["Who has it?", "Who has it really?", "/retry", f"/save {saved}", "/quit"])
            out = io.StringIO()
            with mock.patch("builtins.input", lambda prompt="": next(lines)), \
                    contextlib.redirect_stdout(out):
                loop(m)                                   # ask (empty), ask, retry (Tom. again)
            self.assertIn("wrote nothing", out.getvalue())
            self.assertEqual(len(m.model.prompts), 3)
            messages = json.loads(Path(saved).read_text("utf-8"))
            self.assertEqual(messages, [{"role": "user", "content": "Who has it really?"},
                                        {"role": "assistant", "content": "Tom."}])


if __name__ == "__main__":
    unittest.main()
