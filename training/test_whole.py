"""The decisive words kept whole (training/README.md#decisive-words-kept-whole): the
deciding word of an answer, the tokenizer's name, and which words a tokenizer splits.

    python -m unittest training.test_whole
"""

from __future__ import annotations

import unittest

from training import tokenizer


class TestWhole(unittest.TestCase):
    def test_the_deciding_word_is_where_answer_and_shortcut_part(self):
        self.assertEqual(tokenizer.deciding_word("Дакар.", "Луанда."), "Дакар")
        self.assertEqual(tokenizer.deciding_word("In the box.", "In the drawer."), "box")
        self.assertEqual(tokenizer.deciding_word("Ні, не знає.", "Так, знає."), "Ні")
        self.assertIsNone(tokenizer.deciding_word("", "Yes."))

    def test_the_name_says_whole(self):
        plain = tokenizer.name_of(8192, "0.34.0", langs=("de", "en", "es", "fr", "pl", "uk"))
        whole = tokenizer.name_of(8192, "0.34.0", langs=("de", "en", "es", "fr", "pl", "uk"), whole=True)
        self.assertEqual(plain, "bpe8k-de-en-es-fr-pl-uk-d0.34.0-chat-digits")
        self.assertEqual(whole, "bpe8k-de-en-es-fr-pl-uk-whole-d0.34.0-chat-digits")

    def test_split_words_are_those_of_more_than_one_token(self):
        tok = tokenizer.load("bpe8k-d0.23.0-chat-digits")
        self.assertEqual(tokenizer.split_words(tok, ["і"]), [])
        # a hyphen always parts a word: it is whole when each part is one token
        parts = [text for text, _ in tok.pre_tokenizer.pre_tokenize_str(" Буенос-Айрес")]
        self.assertEqual(len(parts), 3)
        self.assertEqual(tokenizer.pieces_split(tok, "Буенос-Айрес") > 0,
                         any(len(tok.model.tokenize(p)) > 1 for p in parts))


if __name__ == "__main__":
    unittest.main()
