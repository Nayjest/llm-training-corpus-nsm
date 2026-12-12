"""A byte-level BPE tokenizer trained on the train split of every language.

    python -m training.tokenizer                 # bpe8k for the current dataset version
    python -m training.tokenizer --vocab 4096
    python -m training.tokenizer --no-names      # learnt with no person's name in its text

Trained on `train` only, so the held-out words and names of `probe` stay
unseen; being byte-level, it still encodes them. With `names` off, every
person's name of every language, in all its forms, is taken out of the
text it learns its merges from: no name becomes a token of its own, so a
name the model knows is spelt from the same kind of pieces as one it
never saw. Five special tokens stand between and within records:
`<|endoftext|>` between them, and `<|system|>`, `<|user|>`,
`<|assistant|>` and `<|end|>` for the chat template, which is saved in
the folder's `tokenizer_config.json` as `chat_template`, so
`apply_chat_template` renders exactly what training renders. The
tokenizer is kept in
`training/tokenizers/bpe<k>k-d<version>-chat/` with a note of what it was made
from.
"""

from __future__ import annotations

import argparse
import re

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from training.common import CHAT_TEMPLATE, EOS, SPECIALS, TOKENIZERS, dataset, read_json, records, sha256, write_json

LANGS = ("en", "es", "pl", "uk")


def name_of(vocab: int, version: str, names: bool = True) -> str:
    return f"bpe{vocab // 1024}k{'' if names else '-nonames'}-d{version}-chat"


def person_names() -> re.Pattern:
    """Every form of every person's name, the held-out ones too, in every
    language: one pattern, longest forms first."""
    from nsm.core.realize import Language
    forms = {v for lang in LANGS for n in Language.load(lang).names + Language.load(lang).held_names
             for k, v in n.items() if k != "gender"}
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + r")(?!\w)")


def train(vocab: int = 8192, langs=LANGS, names: bool = True) -> str:
    data = dataset(langs, ["train"])
    name = name_of(vocab, data["version"], names)
    folder = TOKENIZERS / name
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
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
        "special": SPECIALS, "chat_template": True,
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


def ensure(vocab: int, version: str, names: bool = True) -> str:
    """The tokenizer of this size for this dataset version, trained if missing."""
    name = name_of(vocab, version, names)
    return name if (TOKENIZERS / name / "meta.json").exists() else train(vocab, names=names)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--no-names", action="store_true", help="learn no person's name as a token")
    a = ap.parse_args()
    print(train(a.vocab, names=not a.no_names))


if __name__ == "__main__":
    main()
