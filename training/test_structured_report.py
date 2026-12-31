"""python -m unittest training.test_structured_report

`training.structured` counts each answer under every tag of its record:
an answer of one line right or not, a block by its tokens and whole.
"""

from __future__ import annotations

import unittest
from unittest import mock

from training import structured


class Tok:
    """A tokenizer of characters, enough to count a block's tokens."""

    class Encoding:
        def __init__(self, text):
            self.ids = [ord(c) for c in text]

    def encode(self, text, add_special_tokens=False):
        return self.Encoding(text)


ROWS = {
    ("uk", "valid", 0, 1): {"type": "structured", "version": "9.9.9", "right": True,
                           "gold": "27.", "predicted": "27."},
    ("uk", "valid", 0, 3): {"type": "structured", "version": "9.9.9", "right": False,
                           "gold": "Два.", "predicted": "Три."},
    ("uk", "valid", 1, 2): {"type": "structured", "version": "9.9.9", "right": False,
                           "gold": "```csv\na,b\n1,2\n```", "predicted": "```csv\na,b\n1,3\n```"},
    ("uk", "probe", 0, 2): {"type": "structured", "version": "9.9.9", "right": True,
                           "gold": "```json\n{}\n```", "predicted": "```json\n{}\n```"},
    ("uk", "valid", 2, 1): {"type": "story", "version": "9.9.9", "right": True, "gold": "x", "predicted": "x"},
}
TEXTS = {("uk", "valid"): ["read one", "convert one", "a story"], ("uk", "probe"): ["held one"]}
TAGS = {"read one": ("structured:read", "kind:lookup", "from:md_table"),
        "convert one": ("structured:convert", "from:csv", "to:csv"),
        "held one": ("structured:convert", "held:pair", "to:json")}


class Rates(unittest.TestCase):
    def found(self):
        with mock.patch.object(structured.report, "records", lambda lang, split, v: TEXTS[lang, split]), \
                mock.patch.object(structured, "tags_of", lambda lang, v: TAGS):
            return structured.answers(ROWS, Tok())

    def test_each_answer_under_every_tag_of_its_record(self):
        valid = structured.rates(self.found(), "valid")
        self.assertEqual(valid["structured:read"]["answers"], 2)
        self.assertEqual(valid["structured:read"]["right"], 1)
        self.assertEqual(valid["kind:lookup"]["answers"], 2)
        self.assertEqual(valid["to:csv"]["blocks"], 1)
        self.assertNotIn("held:pair", valid)
        self.assertEqual(structured.rates(self.found(), "probe")["held:pair"]["whole"], 1)

    def test_a_block_by_its_tokens_and_whole(self):
        block = structured.rates(self.found(), "valid")["from:csv"]
        self.assertEqual((block["whole"], block["blocks"]), (0, 1))
        self.assertEqual(block["tokens"], len("```csv\na,b\n1,2\n```"))
        self.assertEqual(block["tokens_right"], block["tokens"] - 1)

    def test_the_table(self):
        lines = structured.table("run", [structured.rates(self.found(), "valid")], "valid")
        self.assertIn("| structured:read | 2 | 50.0% |", "\n".join(lines))
        self.assertTrue(any(line.startswith("| from:csv | 1 | 0.0% | 1 | ") for line in lines))


if __name__ == "__main__":
    unittest.main()
