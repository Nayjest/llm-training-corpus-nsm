"""The tokenizer with every digit a token of its own (`--digits`): no token
holds a digit with anything else, text comes back as it went in, and the
special tokens and the chat template are those of the plain tokenizer.

    python -m unittest training.test_tokenizer
"""

from __future__ import annotations

import random
import re
import tomllib
import unittest

from tokenizers import Tokenizer, models, trainers

from training import common, data, tokenizer
from training.common import TOKENIZERS

VERSION = common.stats()["version"]
DIGITS = tokenizer.ensure(8192, VERSION, digits=True)     # made from train if missing: seconds
PLAIN = tokenizer.ensure(8192, VERSION)
ASCII_DIGIT = re.compile(r"[0-9]")
HARD = [
    "2187 19683 336", "x=336, y=-12.5e3; 1,000,000 and 0007", "12:30 3/4 1st 2nd 3-й 4-та",
    "½ ² ③ ٣ ३ Ⅻ 10²", "Порахуй: 53+27=80.\n< 80.", "tabs\tand  spaces   \r\n\n\nend ",
    "emoji 🙂 7🙂8, ünïcödé ąęłńóśźż їєґ", "<|user|>\n2+2<|end|>\n<|assistant|>\n4<|end|>\n",
]


def alphabet() -> dict[str, int]:
    """GPT-2's byte-level alphabet: the character each byte is written as
    in the vocabulary, back to the byte."""
    shown = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars = shown[:]
    for b in range(256):
        if b not in shown:
            shown.append(b)
            chars.append(256 + len(chars) - 188)
    return {chr(c): b for b, c in zip(shown, chars)}


BYTE = alphabet()


def held(tok: Tokenizer, i: int) -> bytes:
    """The bytes a token stands for."""
    return bytes(BYTE[c] for c in tok.id_to_token(i))


class Digits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load(DIGITS)
        cls.plain = tokenizer.load(PLAIN)
        cls.specials = {cls.tok.token_to_id(t) for t in common.SPECIALS}

    def test_the_alphabet_maps_every_byte(self):
        self.assertEqual(sorted(BYTE.values()), list(range(256)))
        self.assertEqual(held(self.tok, self.tok.token_to_id("Ġ")), b" ")
        for i in range(self.tok.get_vocab_size()):
            if i not in self.specials:
                try:
                    text = held(self.tok, i).decode("utf-8")
                except UnicodeDecodeError:
                    continue                    # a piece of a character
                self.assertEqual(text, self.tok.decode([i]))

    def test_no_token_holds_a_digit_with_anything_else(self):
        found = []
        for i in range(self.tok.get_vocab_size()):
            if i in self.specials:
                continue
            raw = held(self.tok, i)
            if ASCII_DIGIT.search(raw.decode("latin-1")) and len(raw) > 1:
                found.append(raw)
            text = raw.decode("utf-8", errors="ignore")
            if any(c.isnumeric() for c in text) and len(text) > 1:
                found.append(raw)
        self.assertEqual(found, [])
        self.assertEqual(sorted(self.tok.decode([self.tok.token_to_id(d)]) for d in "0123456789"),
                         list("0123456789"))

    def test_the_plain_tokenizer_glues_digits_and_this_one_does_not(self):
        glued = [i for i in range(self.plain.get_vocab_size())
                 if i not in self.specials and len(held(self.plain, i)) > 1
                 and ASCII_DIGIT.search(held(self.plain, i).decode("latin-1"))]
        self.assertGreater(len(glued), 50)          # the reason for the option

    def test_numbers_are_their_digits(self):
        for number in ("2187", "19683", "336", "1000000", "0"):
            pieces = [self.tok.decode([i]) for i in self.tok.encode(f"is {number}.").ids]
            self.assertEqual(pieces[-1 - len(number):-1], list(number), pieces)

    def test_text_comes_back_as_it_went_in(self):
        rng = random.Random(0)
        texts = list(HARD)
        for lang in tokenizer.LANGS:
            recs = common.records(lang, "train")
            texts += rng.sample(recs, 300)
        gens = data.Symbolic()
        for kind in gens.kinds:
            texts.append(gens.draw(kind, rng, rng.choice(tokenizer.LANGS), "train")[0])
        for text in texts:
            self.assertEqual(self.tok.decode(self.tok.encode(text, add_special_tokens=False).ids,
                                             skip_special_tokens=False), text)

    def test_text_without_digits_is_cut_at_the_same_places_or_into_longer_pieces(self):
        # the slots digits held go to words: a text with no digit never needs more tokens
        rng = random.Random(1)
        texts = [r for lang in tokenizer.LANGS for r in rng.sample(common.records(lang, "train"), 200)
                 if not ASCII_DIGIT.search(r)]
        plain = sum(len(self.plain.encode(t).ids) for t in texts)
        digits = sum(len(self.tok.encode(t).ids) for t in texts)
        self.assertLessEqual(digits, plain * 1.01)


class Template(unittest.TestCase):
    def test_special_tokens_and_their_ids_are_the_plain_ones(self):
        tok, plain = tokenizer.load(DIGITS), tokenizer.load(PLAIN)
        for t in common.SPECIALS:
            self.assertEqual(tok.token_to_id(t), plain.token_to_id(t))
            self.assertEqual(tok.encode(f"a{t}1", add_special_tokens=False).tokens[1], t)
        self.assertEqual(tok.get_vocab_size(), plain.get_vocab_size())

    def test_the_chat_template_is_unchanged(self):
        config = common.read_json(TOKENIZERS / DIGITS / "tokenizer_config.json")
        self.assertEqual(config, common.read_json(TOKENIZERS / PLAIN / "tokenizer_config.json"))
        self.assertEqual(config["chat_template"], common.CHAT_TEMPLATE)

    def test_a_chat_renders_and_reads_back_the_same(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers is not installed")
        messages = [{"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": "What is 2187+336?"},
                    {"role": "assistant", "content": "2523."}]
        rendered = {}
        for name in (DIGITS, PLAIN):
            hf = AutoTokenizer.from_pretrained(TOKENIZERS / name)
            text = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = hf.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
            self.assertEqual(hf.decode(ids), text)
            rendered[name] = text
        self.assertEqual(rendered[DIGITS], rendered[PLAIN])
        self.assertEqual(rendered[DIGITS], data.chat_prompt(messages))


class Building(unittest.TestCase):
    def test_merges_never_reach_a_digit_however_often_numbers_repeat(self):
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = tokenizer.pre_tokenizer(digits=True)
        trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=common.SPECIALS, show_progress=False)
        tok.train_from_iterator([" 2187 + 336 = 2523, 2187 2187 x2 a1 1a 19683\n"] * 200, trainer)
        merged = [t for t in tok.get_vocab() if len(t) > 1 and ASCII_DIGIT.search(t)
                  and t not in common.SPECIALS]
        self.assertEqual(merged, [])

    def test_the_plain_pre_tokenizer_is_the_byte_level_one_alone(self):
        self.assertEqual(type(tokenizer.pre_tokenizer()).__name__, "ByteLevel")
        self.assertEqual(type(tokenizer.pre_tokenizer(digits=True)).__name__, "Sequence")

    def test_a_config_names_its_tokenizer(self):
        self.assertEqual(tokenizer.name_of(8192, "1.2.0"), "bpe8k-d1.2.0-chat")
        self.assertEqual(tokenizer.name_of(8192, "1.2.0", digits=True), "bpe8k-d1.2.0-chat-digits")
        self.assertEqual(tokenizer.name_of(8192, "1.2.0", names=False, digits=True),
                         "bpe8k-nonames-d1.2.0-chat-digits")
        self.assertEqual(tokenizer.for_data({"vocab": 8192, "digits": True}, VERSION), DIGITS)
        self.assertEqual(tokenizer.for_data({"vocab": 8192}, VERSION), PLAIN)

    def test_the_digits_config_is_the_skills_config_with_digits(self):
        root = common.HERE / "configs"
        a = tomllib.loads((root / "qwen3-s-skills.toml").read_text(encoding="utf-8"))
        b = tomllib.loads((root / "qwen3-s-skills-digits.toml").read_text(encoding="utf-8"))
        self.assertEqual(b["data"].pop("digits"), True)
        self.assertEqual(b.pop("name"), "qwen3-s-skills-digits")
        a.pop("name")
        self.assertEqual(a, b)
        self.assertEqual(tokenizer.for_data(tomllib.loads(
            (root / "qwen3-s-skills-digits.toml").read_text(encoding="utf-8"))["data"], VERSION), DIGITS)

    def test_the_note_says_what_it_was_made_from(self):
        meta = common.read_json(TOKENIZERS / DIGITS / "meta.json")
        self.assertEqual(meta["name"], DIGITS)
        self.assertIs(meta["digits"], True)
        self.assertEqual(meta["dataset"]["version"], VERSION)
        self.assertEqual(meta["tokenizer_sha256"], common.sha256(TOKENIZERS / DIGITS / "tokenizer.json"))


if __name__ == "__main__":
    unittest.main()
