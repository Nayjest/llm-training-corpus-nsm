"""A byte-level BPE tokenizer trained on the train split of every language.

    python -m training.tokenizer                 # bpe8k for the current dataset version
    python -m training.tokenizer --vocab 4096

Trained on `train` only, so the held-out words and names of `probe` stay
unseen; being byte-level, it still encodes them. One special token,
`<|endoftext|>`, stands between records. The tokenizer is kept in
`training/tokenizers/bpe<k>k-d<version>/` with a note of what it was made
from.
"""

from __future__ import annotations

import argparse

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from training.common import EOS, TOKENIZERS, dataset, read_json, records, sha256, write_json

LANGS = ("en", "es", "pl", "uk")


def name_of(vocab: int, version: str) -> str:
    return f"bpe{vocab // 1024}k-d{version}"


def train(vocab: int = 8192, langs=LANGS) -> str:
    data = dataset(langs, ["train"])
    name = name_of(vocab, data["version"])
    folder = TOKENIZERS / name
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[EOS], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator((r for lang in langs for r in records(lang, "train")), trainer)
    folder.mkdir(parents=True, exist_ok=True)
    tok.save(str(folder / "tokenizer.json"))
    write_json(folder / "meta.json", {
        "name": name, "kind": "byte-level BPE", "vocab_size": tok.get_vocab_size(),
        "special": [EOS], "trained_on": "train", "languages": list(langs),
        "dataset": data, "tokenizer_sha256": sha256(folder / "tokenizer.json")})
    return name


def load(name: str) -> Tokenizer:
    folder = TOKENIZERS / name
    meta = read_json(folder / "meta.json")
    if sha256(folder / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise SystemExit(f"{folder}/tokenizer.json is not the tokenizer its meta.json names")
    return Tokenizer.from_file(str(folder / "tokenizer.json"))


def ensure(vocab: int, version: str) -> str:
    """The tokenizer of this size for this dataset version, trained if missing."""
    name = name_of(vocab, version)
    return name if (TOKENIZERS / name / "meta.json").exists() else train(vocab)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vocab", type=int, default=8192)
    a = ap.parse_args()
    print(train(a.vocab))


if __name__ == "__main__":
    main()
