"""python -m unittest training.test_bench

The chat bench asks each case as the turns it writes, split as training
splits a record: a case with a question keeps its text and question as
one user turn, and a case written as turns is asked in those turns."""

from __future__ import annotations

import unittest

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
            if item["question"]:
                self.assertEqual(bench.chat_messages(item),
                                 [{"role": "user", "content": f"{item['text']}\n{item['question']}"}])

    def test_a_chat_case_is_asked_in_its_turns(self) -> None:
        item = self.items["en.chat_what_did_i_ask|None"]
        self.assertEqual(bench.chat_messages(item), [
            {"role": "user", "content": "What is the capital of Poland?"},
            {"role": "assistant", "content": "Warsaw."},
            {"role": "user", "content": "What did I ask?"}])
        item = self.items["uk.chat_who_has|None"]
        self.assertEqual(bench.chat_messages(item),
                         [{"role": "user", "content": "Оля має собаку, а Петро ні.\nу кого є собака"}])


if __name__ == "__main__":
    unittest.main()
