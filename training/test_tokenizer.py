"""The tokenizers with every digit a token of its own (`digits`).

Digits are never glued: a config that says nothing gets the split one,
and no config in `configs/` reads a tokenizer that glues them
(`Configs`, and `training.check_digits` without the tokenizers library).
The split one (the default, `digits = true`) is the plain tokenizer with
digits split off in front of it: the same vocabulary and merges byte for byte, the
same ids for a text with no digit, and every digit alone. The retrained
one (`digits = "retrained"`) learns its merges with digits apart: no
token of its vocabulary holds a digit with anything else. Both keep the
special tokens and the chat template, and give text back as it went in.

    python -m unittest training.test_tokenizer
"""

from __future__ import annotations

import random
import re
import tomllib
import unicodedata
import unittest
from functools import cache

from tokenizers import Tokenizer, models, trainers

from training import common, data, tokenizer
from training.common import TOKENIZERS

VERSION = common.stats()["version"]
PLAIN = tokenizer.ensure(8192, VERSION, digits="glued")       # made from train if missing: seconds
SPLIT = tokenizer.ensure(8192, VERSION)
# what every recipe reads: all six languages (training.test_languages)
SIX = tokenizer.name_of(8192, VERSION, True, True, ("de", "en", "es", "fr", "pl", "uk"))
RETRAINED = tokenizer.ensure(8192, VERSION, digits="retrained")
ASCII_DIGIT = re.compile(r"[0-9]")
HARD = [
    "2187 19683 336", "x=336, y=-12.5e3; 1,000,000 and 0007", "12:30 3/4 1st 2nd 3-й 4-та",
    "½ ² ③ ٣ ३ Ⅻ 10²", "Порахуй: 53+27=80.\n< 80.", "tabs\tand  spaces   \r\n\n\nend ", "a  2  b\t3\n 4",
    "emoji 🙂 7🙂8, ünïcödé ąęłńóśźż їєґ", "<|user|>\n2+2<|end|>\n<|assistant|>\n4<|end|>\n",
]


def numeric(c: str) -> bool:
    """What `Digits` splits off: a character of a number category."""
    return unicodedata.category(c) in ("Nd", "Nl", "No")


def pieces(text: str) -> list[str]:
    """The text cut where `Digits(individual_digits=True)` cuts it: every
    numeric character alone, the runs between them whole."""
    out: list[str] = []
    for c in text:
        if numeric(c) or not out or numeric(out[-1][-1]):
            out.append(c)
        else:
            out[-1] += c
    return out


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


def glued(tok: Tokenizer, i: int) -> bool:
    """Whether a token holds a digit with anything else."""
    raw = held(tok, i)
    if ASCII_DIGIT.search(raw.decode("latin-1")) and len(raw) > 1:
        return True
    text = raw.decode("utf-8", errors="ignore")
    return any(numeric(c) for c in text) and len(text) > 1


@cache
def texts() -> tuple[str, ...]:
    """Hard strings, records of train in every language, and a record of
    every skill kind."""
    rng = random.Random(0)
    found = list(HARD)
    for lang in tokenizer.LANGS:
        found += rng.sample(common.records(lang, "train"), 300)
    gens = data.Symbolic()
    for kind in gens.kinds:
        found.append(gens.draw(kind, rng, rng.choice(tokenizer.LANGS), "train")[0])
    return tuple(found)


@cache
def load(name: str) -> Tokenizer:
    return tokenizer.load(name)


class EveryDigitAlone:
    """What both tokenizers with `digits` do."""
    name: str

    def setUp(self):
        self.tok = load(self.name)
        self.specials = {self.tok.token_to_id(t) for t in common.SPECIALS}

    def test_numbers_are_their_digits(self):
        for number in ("2187", "19683", "336", "1000000", "0"):
            got = [self.tok.decode([i]) for i in self.tok.encode(f"is {number}.").ids]
            self.assertEqual(got[-1 - len(number):-1], list(number), got)

    def test_no_text_comes_out_with_a_digit_glued_to_anything(self):
        for text in texts():
            ids = self.tok.encode(text, add_special_tokens=False).ids
            self.assertEqual([self.tok.decode([i]) for i in ids if i not in self.specials and glued(self.tok, i)],
                             [], text)

    def test_text_comes_back_as_it_went_in(self):
        for text in texts():
            self.assertEqual(self.tok.decode(self.tok.encode(text, add_special_tokens=False).ids,
                                             skip_special_tokens=False), text)


class Split(EveryDigitAlone, unittest.TestCase):
    name = SPLIT

    def test_vocabulary_and_merges_are_the_plain_ones_byte_for_byte(self):
        mine = (TOKENIZERS / SPLIT / "tokenizer.json").read_text(encoding="utf-8")
        plain = (TOKENIZERS / PLAIN / "tokenizer.json").read_text(encoding="utf-8")
        self.assertEqual(mine[mine.index('"model"'):], plain[plain.index('"model"'):])
        a, b = common.read_json(TOKENIZERS / SPLIT / "tokenizer.json"), common.read_json(TOKENIZERS / PLAIN / "tokenizer.json")
        self.assertEqual([k for k in a if a[k] != b[k]], ["pre_tokenizer"])
        self.assertEqual(a["pre_tokenizer"], {"type": "Sequence", "pretokenizers": [
            {"type": "Digits", "individual_digits": True}, b["pre_tokenizer"]]})

    def test_text_without_digits_gets_the_same_ids(self):
        plain = load(PLAIN)
        found = [t for t in texts() if not any(numeric(c) for c in t)]
        for lang in tokenizer.LANGS:
            found += [r for r in common.records(lang, "valid") if not any(numeric(c) for c in r)]
        self.assertGreater(len(found), 5000)
        for text, a, b in zip(found, self.tok.encode_batch(found, add_special_tokens=False),
                              plain.encode_batch(found, add_special_tokens=False)):
            self.assertEqual(a.ids, b.ids, text)

    def test_a_text_is_the_plain_ids_of_its_pieces_between_digits(self):
        # only the cuts at digits are new: each piece between them is encoded as the plain tokenizer does
        plain = load(PLAIN)
        for text in texts():
            want = [i for p in pieces(text) for i in plain.encode(p, add_special_tokens=False).ids]
            self.assertEqual(self.tok.encode(text, add_special_tokens=False).ids, want, text)

    def test_the_tokens_of_glued_digits_are_still_there_unused(self):
        unused = [i for i in range(self.tok.get_vocab_size()) if i not in self.specials and glued(self.tok, i)]
        self.assertGreater(len(unused), 50)          # what the plain tokenizer spent on digits
        used = {i for t in texts() for i in self.tok.encode(t, add_special_tokens=False).ids}
        self.assertFalse(used & set(unused))


class Retrained(EveryDigitAlone, unittest.TestCase):
    name = RETRAINED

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
        self.assertEqual([held(self.tok, i) for i in range(self.tok.get_vocab_size())
                          if i not in self.specials and glued(self.tok, i)], [])
        self.assertEqual(sorted(self.tok.decode([self.tok.token_to_id(d)]) for d in "0123456789"),
                         list("0123456789"))

    def test_text_without_digits_takes_no_more_tokens(self):
        # the slots digits held go to words
        rng = random.Random(1)
        found = [r for lang in tokenizer.LANGS for r in rng.sample(common.records(lang, "train"), 200)
                 if not ASCII_DIGIT.search(r)]
        plain = sum(len(load(PLAIN).encode(t).ids) for t in found)
        self.assertLessEqual(sum(len(self.tok.encode(t).ids) for t in found), plain * 1.01)


class Configs(unittest.TestCase):
    """Every config in configs/ reads a tokenizer that splits every digit,
    checked by encoding numbers with the tokenizer it names for the
    current dataset version."""

    def test_every_config_splits_digits(self):
        from training import check_digits
        self.assertEqual(check_digits.config_problems(), [])
        self.assertEqual(check_digits.tokenizer_problems(), [])
        names = {}
        for path in common.config_files():
            d = tomllib.loads(path.read_text(encoding="utf-8"))["data"]
            name = tokenizer.name_of(d["vocab"], VERSION, d.get("names", True), d.get("digits"), d["languages"])
            self.assertTrue(name.endswith(("-digits", "-digits-retrained")), (path.name, name))
            names.setdefault(name, path.name)
        self.assertIn(SIX, names)
        for name, config in names.items():
            if not (TOKENIZERS / name / "meta.json").exists():
                continue                        # made when a run needs it, as `for_data` does
            tok = load(name)
            for text in ("2048", "85", "37", " 2048 + 85 = 2133.", "1,000,000"):
                cut = [tok.decode([i]) for i in tok.encode(text, add_special_tokens=False).ids]
                self.assertEqual([c for c in cut if any(ch.isdigit() for ch in c) and len(c.strip()) > 1],
                                 [], (config, name, cut))

    def test_a_check_catches_a_config_that_glues_digits(self):
        import tempfile
        from pathlib import Path
        from training import check_digits
        with tempfile.TemporaryDirectory() as root:
            Path(root, "a.toml").write_text('[data]\nvocab = 8192\n', encoding="utf-8")
            Path(root, "b.toml").write_text('[data]\nvocab = 8192\ndigits = false\n', encoding="utf-8")
            self.assertEqual([p.split(":")[0] for p in check_digits.config_problems(Path(root))], ["b.toml"])


class Template(unittest.TestCase):
    def test_special_tokens_and_their_ids_are_the_plain_ones(self):
        plain = load(PLAIN)
        for name in (SPLIT, RETRAINED):
            tok = load(name)
            for t in common.SPECIALS:
                self.assertEqual(tok.token_to_id(t), plain.token_to_id(t))
                self.assertEqual(tok.encode(f"a{t}1", add_special_tokens=False).tokens[1], t)
            self.assertEqual(tok.get_vocab_size(), plain.get_vocab_size())

    def test_the_chat_template_is_unchanged(self):
        plain = common.read_json(TOKENIZERS / PLAIN / "tokenizer_config.json")
        self.assertEqual(plain["chat_template"], common.CHAT_TEMPLATE)
        for name in (SPLIT, RETRAINED):
            self.assertEqual(common.read_json(TOKENIZERS / name / "tokenizer_config.json"), plain)

    def test_a_chat_renders_and_reads_back_the_same(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers is not installed")
        messages = [{"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": "What is 2187+336?"},
                    {"role": "assistant", "content": "2523."}]
        for name in (SPLIT, RETRAINED, PLAIN):
            hf = AutoTokenizer.from_pretrained(TOKENIZERS / name)
            text = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = hf.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            ids = ids["input_ids"] if hasattr(ids, "keys") else ids
            self.assertEqual(hf.decode(ids), text)
            self.assertEqual(text, data.chat_prompt(messages))


class Building(unittest.TestCase):
    def test_merges_never_reach_a_digit_however_often_numbers_repeat(self):
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = tokenizer.pre_tokenizer(digits=True)
        trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=common.SPECIALS, show_progress=False)
        tok.train_from_iterator([" 2187 + 336 = 2523, 2187 2187 x2 a1 1a 19683\n"] * 200, trainer)
        self.assertEqual([t for t in tok.get_vocab() if len(t) > 1 and ASCII_DIGIT.search(t)
                          and t not in common.SPECIALS], [])

    def test_the_plain_pre_tokenizer_is_the_byte_level_one_alone(self):
        self.assertEqual(type(tokenizer.pre_tokenizer()).__name__, "ByteLevel")
        self.assertEqual(type(tokenizer.pre_tokenizer(digits=True)).__name__, "Sequence")

    def test_a_config_names_its_tokenizer(self):
        self.assertEqual(tokenizer.name_of(8192, "1.2.0", digits="glued"), "bpe8k-d1.2.0-chat")
        for value in (None, True, "split"):
            self.assertEqual(tokenizer.name_of(8192, "1.2.0", digits=value), "bpe8k-d1.2.0-chat-digits")
        self.assertEqual(tokenizer.name_of(8192, "1.2.0"), "bpe8k-d1.2.0-chat-digits")
        self.assertEqual(tokenizer.name_of(8192, "1.2.0", digits="retrained"),
                         "bpe8k-d1.2.0-chat-digits-retrained")
        self.assertEqual(tokenizer.name_of(8192, "1.2.0", names=False, digits=True),
                         "bpe8k-nonames-d1.2.0-chat-digits")
        for value in ("yes", False, 0):
            with self.assertRaises(ValueError):
                tokenizer.name_of(8192, "1.2.0", digits=value)
        self.assertEqual(tokenizer.for_data({"vocab": 8192, "digits": True}, VERSION), SPLIT)
        self.assertEqual(tokenizer.for_data({"vocab": 8192, "digits": "retrained"}, VERSION), RETRAINED)
        self.assertEqual(tokenizer.for_data({"vocab": 8192}, VERSION), SPLIT)

    def test_a_tokenizer_learns_from_the_config_s_languages(self):
        # the first four always; another language names it, a subset of the four does not
        self.assertEqual(tokenizer.langs_of(["en", "uk"]), ("en", "es", "pl", "uk"))
        self.assertEqual(tokenizer.langs_of(["uk", "fr", "de", "en"]), ("en", "es", "pl", "uk", "de", "fr"))
        self.assertEqual(tokenizer.name_of(8192, "1.2.0", langs=["en", "uk"]), "bpe8k-d1.2.0-chat-digits")
        self.assertEqual(tokenizer.name_of(8192, "1.2.0", langs=["en", "es", "pl", "uk", "de", "fr"]),
                         "bpe8k-de-en-es-fr-pl-uk-d1.2.0-chat-digits")
        self.assertEqual(tokenizer.name_of(8192, "1.2.0", names=False, digits="glued", langs=["de", "en"]),
                         "bpe8k-de-en-es-pl-uk-nonames-d1.2.0-chat")
        self.assertEqual(tokenizer.for_data({"vocab": 8192, "languages": ["en", "uk"]}, VERSION), SPLIT)

    def test_no_config_can_glue_digits(self):
        for value in (False, "glued"):
            with self.assertRaises(ValueError):
                tokenizer.for_data({"vocab": 8192, "digits": value}, VERSION)

    def test_the_digits_config_is_the_skills_config_with_digits(self):
        root = common.HERE / "configs"
        a = tomllib.loads((root / "archive" / "foundations" / "s-skills.toml").read_text(encoding="utf-8"))
        b = tomllib.loads((root / "archive" / "foundations" / "s-skills-digits.toml").read_text(encoding="utf-8"))
        self.assertEqual(tokenizer.for_data(b["data"], VERSION), SIX)
        self.assertIs(b["data"].pop("digits"), True)
        self.assertEqual(b.pop("name"), "s-skills-digits")
        a.pop("name")
        self.assertEqual(a, b)

    def test_the_notes_say_what_they_were_made_from(self):
        split = common.read_json(TOKENIZERS / SPLIT / "meta.json")
        plain = common.read_json(TOKENIZERS / PLAIN / "meta.json")
        self.assertEqual((split["name"], split["digits"]), (SPLIT, "split"))
        self.assertEqual(split["made_from"]["tokenizer"], PLAIN)
        self.assertEqual(split["made_from"]["tokenizer_sha256"], plain["tokenizer_sha256"])
        self.assertEqual(split["dataset"], plain["dataset"])
        retrained = common.read_json(TOKENIZERS / RETRAINED / "meta.json")
        self.assertEqual((retrained["name"], retrained["digits"]), (RETRAINED, "retrained"))
        for name, meta in ((SPLIT, split), (RETRAINED, retrained)):
            self.assertEqual(meta["dataset"]["version"], VERSION)
            self.assertEqual(meta["tokenizer_sha256"], common.sha256(TOKENIZERS / name / "tokenizer.json"))


if __name__ == "__main__":
    unittest.main()
