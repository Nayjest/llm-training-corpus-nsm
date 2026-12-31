"""python -m unittest training.test_bench

The chat bench asks each case as the turns it writes, split as training
splits a record. The first question shares a turn with its text.
Follow-up questions keep the previous user and assistant turns. A reply
is cut at its first line break, or after the closing fence of a block it
opens, asked again with more tokens where the block ran out of them."""

from __future__ import annotations

import unittest
from unittest import mock

from nsm.chat import prompt_of
from training import bench


class ChatTurns(unittest.TestCase):
    def setUp(self) -> None:
        self.items = {i["id"] + "|" + str(i["question"]): i for i in bench.items()}

    def test_every_case_ends_with_a_user_turn_and_no_marks(self) -> None:
        for item in self.items.values():
            messages = bench.chat_messages(item)
            self.assertEqual(messages[-1]["role"], "user", item["id"])
            for m in messages:
                for line in m["content"].split("\n"):
                    self.assertFalse(line.startswith(("> ", "< ")) or line == "<", (item["id"], line))

    def test_a_question_and_its_text_are_one_turn(self) -> None:
        for item in self.items.values():
            if item["question"] and "\n< " not in item["text"]:
                self.assertEqual(bench.chat_messages(item),
                                 [{"role": "user", "content": f"{item['text']}\n{item['question']}"}])

    def test_follow_up_questions_keep_their_history(self) -> None:
        follow_ups = [item for item in self.items.values() if item["question"] and "\n< " in item["text"]]
        self.assertTrue(follow_ups)
        for item in follow_ups:
            messages = bench.chat_messages(item)
            self.assertEqual(messages[-1], {"role": "user", "content": item["question"]})
            self.assertEqual(messages[-2]["role"], "assistant")
            expected = item["prompt"]
            first, second, *_ = expected.splitlines()
            if first.startswith("> ") and second.startswith("> "):
                # Two adjacent user lines open one message. The corpus
                # renderer marks only the last line of the opening turn.
                self.assertEqual(messages[0], {"role": "user", "content": first[2:]+"\n"+second[2:]})
                expected = expected[2:]
            self.assertEqual(prompt_of(messages), expected)

    def test_a_chat_case_is_asked_in_its_turns(self) -> None:
        item = self.items["en.chat_what_did_i_ask|None"]
        self.assertEqual(bench.chat_messages(item), [
            {"role": "user", "content": "What is the capital of Poland?"},
            {"role": "assistant", "content": "Warsaw."},
            {"role": "user", "content": "What did I ask?"}])
        item = self.items["uk.chat_who_has|None"]
        self.assertEqual(bench.chat_messages(item),
                         [{"role": "user", "content": "Оля має собаку, а Петро ні.\nу кого є собака"}])


class Replies(unittest.TestCase):
    """`bench._replies` on a fake greedy decoder: token k is character k."""
    class Tok:
        @staticmethod
        def decode(row, skip_special_tokens=True):
            return "".join(map(chr, row))

    def replies(self, said: list[str], budget: int = bench.MAX_NEW, stops=(0,)) -> tuple[list, list]:
        asked = []

        def greedy(model, encoded, max_new, stops, pad, batch):
            asked.append(max_new)
            out = []
            for k in encoded:
                row = [ord(c) for c in said[k[0]]]
                stop = next((n for n, t in enumerate(row) if t in stops), None)
                out.append((row[:max_new], None) if stop is None or stop >= max_new else (row[:stop], row[stop]))
            return out

        with mock.patch.object(bench, "_greedy", greedy):
            return bench._replies(None, self.Tok, [[k] for k in range(len(said))], budget, list(stops), 0, 8), asked

    def test_a_line_is_cut_at_its_break(self) -> None:
        found, asked = self.replies([" Tom.\n> Why?\n< Because."])
        self.assertEqual(found, [(" Tom.", None)])
        self.assertEqual(asked, [bench.MAX_NEW])

    def test_a_block_runs_to_its_closing_fence(self) -> None:
        found, asked = self.replies([" ```csv\nname,age\nKate,34\n```\n> Why?" + chr(0)])
        self.assertEqual(found, [(" ```csv\nname,age\nKate,34\n```", 0)])
        self.assertEqual(asked, [bench.MAX_NEW])

    def test_an_open_block_is_asked_again_with_more_tokens(self) -> None:
        rows = "\n".join(f"{n},{n * n}" for n in range(40))
        found, asked = self.replies([" Tom.", " ```csv\n" + rows + "\n```\n> Why?"])
        self.assertEqual(asked, [bench.MAX_NEW, bench.BLOCK_NEW])
        self.assertEqual(found[1][0], " ```csv\n" + rows + "\n```")
        long = " ```csv\n" + "\n".join(f"{n},{n * n}" for n in range(200))
        found, _ = self.replies([long])
        self.assertEqual(found, [(long[:bench.BLOCK_NEW], None)])            # no fence within 400 tokens


class Scores(unittest.TestCase):
    def test_a_block_item_is_scored_by_the_block_rule(self) -> None:
        """A `block` item keeps its reply whole and passes on the data;
        a phrase item keeps its first reply, as before."""
        items = [i for i in bench.items("en") if "block" in i]
        self.assertTrue(items)
        item = items[0]
        fenced = " ```\n" + item["block"]["text"] + "\n```"
        good, bad = bench.score([item, item], [fenced, " " + item["question"]])
        self.assertTrue(good["passed"])
        self.assertEqual(good["answer"], fenced.strip())
        self.assertFalse(bad["passed"])
        self.assertNotIn("expect", item)
        phrase = next(i for i in bench.items("en") if "expect" in i)
        self.assertEqual(bench.score([phrase], [phrase["expect"][0] + "\n> More?"])[0]["answer"], phrase["expect"][0])


if __name__ == "__main__":
    unittest.main()
