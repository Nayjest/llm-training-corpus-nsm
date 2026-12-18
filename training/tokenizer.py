"""A byte-level BPE tokenizer trained on the train split of every language.

    python -m training.tokenizer                 # bpe8k for the current dataset version
    python -m training.tokenizer --vocab 4096
    python -m training.tokenizer --no-names      # learnt with no person's name in its text
    python -m training.tokenizer --digits        # the same, every digit split off in front
    python -m training.tokenizer --digits retrained   # merges learnt anew with digits apart

Trained on `train` only, so the held-out words and names of `probe` stay
unseen; being byte-level, it still encodes them. With `names` off, every
person's name of every language, in all its forms, is taken out of the
text it learns its merges from: no name becomes a token of its own, so a
name the model knows is spelt from the same kind of pieces as one it
never saw.

With `digits`, every digit is a pre-token of its own
(`Digits(individual_digits=True)` in front of the byte-level split), so
`2187` is always `2 1 8 7`: a digit's place in a number is the same
token's place, as on the byte tokens of the foundations experiments.
`digits = true` ("split") is the plain tokenizer with only that in front
of it: its vocabulary and merges byte for byte, so a text with no digit
gets the same ids, and the tokens of glued digits go unused.
`digits = "retrained"` learns the merges anew with digits apart, so those
slots go to words, and a text with no digit is cut a little differently.

Five special tokens stand between and within records:
`<|endoftext|>` between them, and `<|system|>`, `<|user|>`,
`<|assistant|>` and `<|end|>` for the chat template, which is saved in
the folder's `tokenizer_config.json` as `chat_template`, so
`apply_chat_template` renders exactly what training renders. The
tokenizer is kept in
`training/tokenizers/bpe<k>k-d<version>-chat[-digits|-digits-retrained]/`
with a note of what it was made from. A config names its tokenizer by
`[data] vocab`, `names` and `digits` (`for_data`).
"""

from __future__ import annotations

import argparse
import re

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from training.common import (CHAT_TEMPLATE, EOS, SPECIALS, TOKENIZERS, dataset, read_json, records, sha256,
                             stats, write_json)

LANGS = ("en", "es", "pl", "uk")
DIGITS = {None: "", "split": "-digits", "retrained": "-digits-retrained"}


def digits_of(value) -> str | None:
    """A config's `digits`: false, true or "split", or "retrained"."""
    if value is None or value is False:
        return None
    if value is True or value == "split":
        return "split"
    if value == "retrained":
        return "retrained"
    raise ValueError(f"digits is false, true, \"split\" or \"retrained\", not {value!r}")


def name_of(vocab: int, version: str, names: bool = True, digits=None) -> str:
    return f"bpe{vocab // 1024}k{'' if names else '-nonames'}-d{version}-chat{DIGITS[digits_of(digits)]}"


def pre_tokenizer(digits: bool = False, byte_level=None):
    """Byte-level pieces; with `digits`, every digit split off alone first."""
    byte_level = byte_level or pre_tokenizers.ByteLevel(add_prefix_space=False)
    if not digits:
        return byte_level
    return pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), byte_level])


def person_names() -> re.Pattern:
    """Every form of every person's name, the held-out ones too, in every
    language: one pattern, longest forms first."""
    from nsm.core.realize import Language
    forms = {v for lang in LANGS for n in Language.load(lang).names + Language.load(lang).held_names
             for k, v in n.items() if k != "gender"}
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + r")(?!\w)")


def save(tok: Tokenizer, name: str, note: dict) -> str:
    """The tokenizer, its chat template and its note in tokenizers/<name>/."""
    folder = TOKENIZERS / name
    folder.mkdir(parents=True, exist_ok=True)
    tok.save(str(folder / "tokenizer.json"))
    write_json(folder / "tokenizer_config.json", {
        "chat_template": CHAT_TEMPLATE, "eos_token": EOS, "bos_token": EOS,
        "pad_token": EOS, "tokenizer_class": "PreTrainedTokenizerFast"})
    write_json(folder / "meta.json", {
        "name": name, "kind": "byte-level BPE", "vocab_size": tok.get_vocab_size(),
        "special": SPECIALS, "chat_template": True, **note,
        "tokenizer_sha256": sha256(folder / "tokenizer.json")})
    return name


def train(vocab: int = 8192, langs=LANGS, names: bool = True, digits: bool = False) -> str:
    """BPE merges learnt from train; with `digits`, learnt with every digit apart."""
    data = dataset(langs, ["train"])
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizer(digits)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIALS, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    texts = (r for lang in langs for r in records(lang, "train"))
    if not names:
        pattern = person_names()
        texts = (pattern.sub("", r) for r in texts)
    tok.train_from_iterator(texts, trainer)
    return save(tok, name_of(vocab, data["version"], names, "retrained" if digits else None), {
        "digits": "retrained" if digits else False,
        "trained_on": "train" if names else "train, with every person's name taken out",
        "languages": list(langs), "dataset": data})


def split_digits(plain: str) -> str:
    """The tokenizer `plain` with every digit split off in front of it:
    its vocabulary and merges as they are, so only numbers change."""
    meta = read_json(TOKENIZERS / plain / "meta.json")
    if meta.get("digits"):
        raise ValueError(f"{plain} already splits digits")
    tok = load(plain)
    tok.pre_tokenizer = pre_tokenizer(digits=True, byte_level=tok.pre_tokenizer)
    return save(tok, plain + DIGITS["split"], {
        "digits": "split",
        "made_from": {"tokenizer": plain, "tokenizer_sha256": meta["tokenizer_sha256"],
                      "changed": "Digits(individual_digits=True) in front of its pre-tokenizer; "
                                 "vocabulary and merges as they are"},
        "trained_on": meta["trained_on"], "languages": meta["languages"], "dataset": meta["dataset"]})


def load(name: str) -> Tokenizer:
    folder = TOKENIZERS / name
    meta = read_json(folder / "meta.json")
    if sha256(folder / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise SystemExit(f"{folder}/tokenizer.json is not the tokenizer its meta.json names")
    return Tokenizer.from_file(str(folder / "tokenizer.json"))


def ensure(vocab: int, version: str, names: bool = True, digits=None) -> str:
    """The tokenizer of this size for this dataset version, made if missing."""
    name = name_of(vocab, version, names, digits)
    if (TOKENIZERS / name / "meta.json").exists():
        return name
    if digits_of(digits) == "split":
        return split_digits(ensure(vocab, version, names))
    return train(vocab, names=names, digits=digits_of(digits) == "retrained")


def for_data(d: dict, version: str) -> str:
    """The tokenizer a config's `[data]` names, made if missing."""
    return ensure(d["vocab"], version, d.get("names", True), d.get("digits", False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--no-names", action="store_true", help="learn no person's name as a token")
    ap.add_argument("--digits", nargs="?", const="split", choices=["split", "retrained"],
                    help="every digit a token of its own: split off in front of the plain tokenizer "
                         "(split, the default) or with the merges learnt anew (retrained)")
    a = ap.parse_args()
    names = not a.no_names
    if a.digits == "split":
        plain = ensure(a.vocab, stats()["version"], names)
        print(split_digits(plain))
    else:
        print(train(a.vocab, names=names, digits=a.digits == "retrained"))


if __name__ == "__main__":
    main()
