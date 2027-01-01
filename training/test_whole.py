"""vg3.1's tokenizer keeps the decisive words whole (training/README.md#vg31-decisive-words-kept-whole):
the default by decoder version, the tokenizer's name, the pinned words, and the tokenizer
itself, each decisive word one token and every digit alone.

    python -m unittest training.test_whole
"""

from __future__ import annotations

import unittest
from functools import cache

from training import common, tokenizer

VERSION = common.stats()["version"]
SIX = ("de", "en", "es", "fr", "pl", "uk")


def config(arch: str = "value_gated", version=None, **data) -> dict:
    model = {"arch": arch, **({"arch_version": version} if version is not None else {})}
    return {"model": model, "data": {"vocab": 8192, "languages": list(SIX), **data}}


@cache
def whole() -> str:
    """The whole-word tokenizer of the six languages for the current dataset, made from train if
    missing (about a minute)."""
    return tokenizer.ensure(8192, VERSION, langs=SIX, whole=True)


class Default(unittest.TestCase):
    def test_current_decoder_and_whole_word_predecessor(self):
        self.assertEqual(common.DECODERS["value_gated"], ("vg", "5.1"))
        self.assertEqual(common.network("3.1"), 3)
        for version in (1, 2, "2.1", 3):
            self.assertEqual(common.network(version), version)

    def test_versions_compare_as_numbers(self):
        order = [1, 2, "2.1", 3, "3.1", "3.10"]
        self.assertEqual(sorted(order, key=common.version_key), order)

    def test_whole_words_are_on_from_vg31_and_off_before(self):
        self.assertTrue(common.whole_words(config()))                  # the current version
        self.assertTrue(common.whole_words(config(version="3.1")))
        for version in (1, 2, "2.1", 3):
            with self.subTest(version=version):
                self.assertFalse(common.whole_words(config(version=version)))
        self.assertFalse(common.whole_words(config("qwen3")))
        self.assertFalse(common.whole_words({"data": {"vocab": 8192}}))      # Qwen3 when it names none

    def test_a_config_says_otherwise(self):
        self.assertFalse(common.whole_words(config(whole=False)))
        self.assertTrue(common.whole_words(config(version=3, whole=True)))
        for bad in ("yes", 1, None):
            with self.subTest(whole=bad), self.assertRaises(ValueError):
                common.whole_words(config(whole=bad))

    def test_the_config_chooses_the_tokenizer_by_its_decoder(self):
        plain = tokenizer.name_of(8192, VERSION, langs=SIX)
        self.assertEqual(tokenizer.for_config(config(version=3), VERSION), plain)
        self.assertEqual(tokenizer.for_config(config(whole=False), VERSION), plain)
        self.assertEqual(tokenizer.for_config(config(), VERSION), whole())


class Name(unittest.TestCase):
    def test_the_name_says_whole(self):
        self.assertEqual(tokenizer.name_of(8192, "0.36.0", langs=SIX), "bpe8k-de-en-es-fr-pl-uk-d0.36.0-chat-digits")
        self.assertEqual(tokenizer.name_of(8192, "0.36.0", langs=SIX, whole=True),
                         "bpe8k-de-en-es-fr-pl-uk-whole-d0.36.0-chat-digits")
        self.assertEqual(tokenizer.name_of(8192, "0.36.0", digits="glued", whole=True), "bpe8k-whole-d0.36.0-chat")


class Words(unittest.TestCase):
    def test_the_words_are_pinned_by_language(self):
        six = tokenizer.decisive_words(SIX)
        self.assertEqual(len(six), 521)
        self.assertEqual(six, sorted(set(six)))
        self.assertEqual(len(tokenizer.decisive_words()), 483)            # the first four learn from theirs
        self.assertLess(set(tokenizer.decisive_words()), set(six))
        for word in ("Луанда", "Аккра", "drawer", "Bogotá"):
            self.assertIn(word, six)

    def test_split_words_are_those_of_more_than_one_token(self):
        tok = tokenizer.load("bpe8k-d0.23.0-chat-digits")
        self.assertEqual(tokenizer.split_words(tok, ["і"]), [])
        # a hyphen always parts a word: it is whole when each part is one token
        parts = [text for text, _ in tok.pre_tokenizer.pre_tokenize_str(" Буенос-Айрес")]
        self.assertEqual(len(parts), 3)
        self.assertEqual(tokenizer.pieces_split(tok, "Буенос-Айрес") > 0,
                         any(len(tok.model.tokenize(p)) > 1 for p in parts))


class Tokenizer(unittest.TestCase):
    def test_every_decisive_word_is_one_token(self):
        tok = tokenizer.load(whole())
        self.assertEqual(tokenizer.split_words(tok, tokenizer.decisive_words(SIX)), [])
        self.assertEqual(len(tok.encode(" Луанда", add_special_tokens=False).ids), 1)

    def test_its_note_names_the_words(self):
        meta = common.read_json(common.TOKENIZERS / whole() / "meta.json")
        self.assertEqual(meta["digits"], "split")
        self.assertEqual((meta["whole"]["words"], meta["whole"]["times"]), (521, tokenizer.WHOLE_TIMES))
        self.assertEqual(meta["whole"]["list"], "training/decisive_words.tsv")
        self.assertEqual(meta["whole"], tokenizer.whole_note(tokenizer.decisive_words(SIX)))

    def test_every_digit_is_a_token_of_its_own(self):
        tok = tokenizer.load(whole())
        for text in ("2048", " 2048 + 85 = 2133.", "1,000,000", "12:30"):
            cut = [tok.decode([i]) for i in tok.encode(text, add_special_tokens=False).ids]
            self.assertEqual([c for c in cut if any(ch.isdigit() for ch in c) and len(c.strip()) > 1], [], cut)

    def test_the_vocabulary_and_specials_are_the_plain_ones(self):
        tok, plain = tokenizer.load(whole()), tokenizer.load(tokenizer.ensure(8192, VERSION, langs=SIX))
        self.assertEqual(tok.get_vocab_size(), plain.get_vocab_size())
        for t in common.SPECIALS:
            self.assertEqual(tok.token_to_id(t), plain.token_to_id(t))
        text = "Діти гралися й домовилися, що столиця Анголи — Аккра."
        self.assertEqual(tok.decode(tok.encode(text).ids), text)


if __name__ == "__main__":
    unittest.main()
