"""A byte-level BPE tokenizer trained on the train split of every language.

    python -m training.tokenizer                 # bpe8k for the current dataset version
    python -m training.tokenizer --vocab 4096
    python -m training.tokenizer --no-names      # learnt with no person's name in its text
    python -m training.tokenizer --digits        # every digit a token of its own

Trained on `train` only, so the held-out words and names of `probe` stay
unseen; being byte-level, it still encodes them. With `names` off, every
person's name of every language, in all its forms, is taken out of the
text it learns its merges from: no name becomes a token of its own, so a
name the model knows is spelt from the same kind of pieces as one it
never saw. With `digits` on, every digit is a pre-token of its own before
any merge is learnt (`Digits(individual_digits=True)`, then the same
byte-level split), so no token holds a digit with anything else and
`2187` is always `2 1 8 7`: a digit's place in a number is the same
token's place, as on the byte tokens of the foundations experiments.
Five special tokens stand between and within records:
`<|endoftext|>` between them, and `<|system|>`, `<|user|>`,
`<|assistant|>` and `<|end|>` for the chat template, which is saved in
the folder's `tokenizer_config.json` as `chat_template`, so
`apply_chat_template` renders exactly what training renders. The
tokenizer is kept in
`training/tokenizers/bpe<k>k-d<version>-chat[-digits]/` with a note of
what it was made from. A config names its tokenizer by `[data] vocab`,
`names` and `digits` (`for_data`).
"""

from __future__ import annotations

import argparse
import re

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from training.common import CHAT_TEMPLATE, EOS, SPECIALS, TOKENIZERS, dataset, read_json, records, sha256, write_json

LANGS = ("en", "es", "pl", "uk")


def name_of(vocab: int, version: str, names: bool = True, digits: bool = False) -> str:
    return f"bpe{vocab // 1024}k{'' if names else '-nonames'}-d{version}-chat{'-digits' if digits else ''}"


def pre_tokenizer(digits: bool = False):
    """Byte-level pieces; with `digits`, every digit split off alone first."""
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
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


def train(vocab: int = 8192, langs=LANGS, names: bool = True, digits: bool = False) -> str:
    data = dataset(langs, ["train"])
    name = name_of(vocab, data["version"], names, digits)
    folder = TOKENIZERS / name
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
    folder.mkdir(parents=True, exist_ok=True)
    tok.save(str(folder / "tokenizer.json"))
    write_json(folder / "tokenizer_config.json", {
        "chat_template": CHAT_TEMPLATE, "eos_token": EOS, "bos_token": EOS,
        "pad_token": EOS, "tokenizer_class": "PreTrainedTokenizerFast"})
    write_json(folder / "meta.json", {
        "name": name, "kind": "byte-level BPE", "vocab_size": tok.get_vocab_size(),
        "special": SPECIALS, "chat_template": True, "digits": digits,
        "trained_on": "train" if names else "train, with every person's name taken out",
        "languages": list(langs),
        "dataset": data, "tokenizer_sha256": sha256(folder / "tokenizer.json")})
    return name


def load(name: str) -> Tokenizer:
    folder = TOKENIZERS / name
    meta = read_json(folder / "meta.json")
    if sha256(folder / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise SystemExit(f"{folder}/tokenizer.json is not the tokenizer its meta.json names")
    return Tokenizer.from_file(str(folder / "tokenizer.json"))


def ensure(vocab: int, version: str, names: bool = True, digits: bool = False) -> str:
    """The tokenizer of this size for this dataset version, trained if missing."""
    name = name_of(vocab, version, names, digits)
    return name if (TOKENIZERS / name / "meta.json").exists() else train(vocab, names=names, digits=digits)


def for_data(d: dict, version: str) -> str:
    """The tokenizer a config's `[data]` names, trained if missing."""
    return ensure(d["vocab"], version, d.get("names", True), d.get("digits", False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--no-names", action="store_true", help="learn no person's name as a token")
    ap.add_argument("--digits", action="store_true", help="every digit a token of its own")
    a = ap.parse_args()
    print(train(a.vocab, names=not a.no_names, digits=a.digits))


if __name__ == "__main__":
    main()
