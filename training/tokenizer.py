"""A byte-level BPE tokenizer trained on the train split of every language.

    python -m training.tokenizer                 # bpe8k-…-digits for the current dataset version
    python -m training.tokenizer --vocab 4096
    python -m training.tokenizer --no-names      # learnt with no person's name in its text
    python -m training.tokenizer --digits retrained   # merges learnt anew with digits apart
    python -m training.tokenizer --whole         # the decisive words kept whole, vg3.1's default

Trained on `train` only, so the held-out words and names of `probe` stay
unseen; being byte-level, it still encodes them. With `names` off, every
person's name of every language, in all its forms, is taken out of the
text it learns its merges from: no name becomes a token of its own, so a
name the model knows is spelt from the same kind of pieces as one it
never saw.

Digits are never glued (paper §3.5, F19): every digit is a pre-token of
its own (`Digits(individual_digits=True)` in front of the byte-level
split), so `2187` is always `2 1 8 7` and a digit's place in a number is
the same token's place, as on the byte tokens of the foundations
experiments. That is what a config gets when it says nothing (`digits`
left out, `true` or "split"): the plain BPE with only that in front of
it, its vocabulary and merges byte for byte, so a text with no digit gets
the same ids and the tokens of glued digits go unused. `digits =
"retrained"` learns the merges anew with digits apart, so those slots go
to words, and a text with no digit is cut a little differently. A config
cannot ask for glued digits: `digits = false` is refused. The plain BPE
is still made and kept, as what the split one is made from and what runs
before this rule read; `python -m training.check_digits` checks that no
config and no tokenizer a run would choose glues digits.

Five special tokens stand between and within records:
`<|endoftext|>` between them, and `<|system|>`, `<|user|>`,
`<|assistant|>` and `<|end|>` for the chat template, which is saved in
the folder's `tokenizer_config.json` as `chat_template`, so
`apply_chat_template` renders exactly what training renders. The
tokenizer is kept in
`training/tokenizers/bpe<k>k[-<languages>]-d<version>-chat-digits[-retrained]/`
with a note of what it was made from. It learns from English, Spanish,
Polish and Ukrainian, and from any other language a config names, which
then names it (`-de-en-es-fr-pl-uk`). A config names its tokenizer by
`[data] vocab`, `languages`, `names`, `digits` and `whole` (`for_data`).

With `whole` (`-whole` in the name), each decisive word is one token: the
word where an answer parts from the answer a shortcut would give, as
«Луанда» or "drawer", from `training/decisive_words.tsv`. They are learnt
with each such word `WHOLE_TIMES` more times, at the same vocabulary
size, and the tokenizer is refused unless each of them is then one token
(`split_words`). It is vg3.1's default (`common.whole_words`); `[data]
whole = false` turns it off (training/README.md#vg31-decisive-words-kept-whole).
"""

from __future__ import annotations

import argparse
import itertools
import re

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from training.common import (CHAT_TEMPLATE, EOS, HERE, SPECIALS, TOKENIZERS, dataset, read_json, records,
                             sha256, stats, whole_words, write_json)

LANGS = ("en", "es", "pl", "uk")    # what a tokenizer learns from, with any other language a config names


def langs_of(langs=()) -> tuple[str, ...]:
    """The languages a tokenizer for these learns from: the first four,
    and any other the config names (a release with German and French)."""
    return LANGS + tuple(sorted(set(langs) - set(LANGS)))


def langs_tag(langs=()) -> str:
    """"" for the first four languages; else the languages it learnt from,
    so a tokenizer of other text is another tokenizer: `-de-en-es-fr-pl-uk`."""
    found = langs_of(langs)
    return "" if found == LANGS else "-" + "-".join(sorted(found))
# the plain BPE ("glued") is only made as the base of the split one; no config can choose it
DIGITS = {"glued": "", "split": "-digits", "retrained": "-digits-retrained"}


def digits_of(value) -> str:
    """A config's `digits`: left out, true or "split" (the default), or
    "retrained". Digits are never glued, so false is refused."""
    if value is None or value is True or value == "split":
        return "split"
    if value == "retrained":
        return "retrained"
    if value is False:
        raise ValueError("digits = false would glue digits into tokens: every tokenizer splits them "
                         "(paper §3.5); leave digits out, or say true or \"retrained\"")
    raise ValueError(f"digits is true, \"split\" or \"retrained\", not {value!r}")


def name_of(vocab: int, version: str, names: bool = True, digits="split", langs=LANGS,
            whole: bool = False) -> str:
    """The folder of a tokenizer; `digits` as a config says it, or "glued"
    for the plain BPE a split one is made from; `langs` the config's; `whole`,
    one that keeps the decisive words whole (`decisive_words`)."""
    kind = "glued" if digits == "glued" else digits_of(digits)
    return (f"bpe{vocab // 1024}k{langs_tag(langs)}{'' if names else '-nonames'}{'-whole' if whole else ''}"
            f"-d{version}-chat{DIGITS[kind]}")


def pre_tokenizer(digits: bool = False, byte_level=None):
    """Byte-level pieces; with `digits`, every digit split off alone first."""
    byte_level = byte_level or pre_tokenizers.ByteLevel(add_prefix_space=False)
    if not digits:
        return byte_level
    return pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), byte_level])


def person_names(langs=LANGS) -> re.Pattern:
    """Every form of every person's name, the held-out ones too, in every
    language: one pattern, longest forms first."""
    from nsm.core.realize import Language
    forms = {v for lang in langs for n in Language.load(lang).names + Language.load(lang).held_names
             for k, v in n.items() if k != "gender"}
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + r")(?!\w)")


# --- the decisive words kept whole (training/README.md#vg31-decisive-words-kept-whole) ---

WORDS = HERE / "decisive_words.tsv"
WHOLE_TIMES = 50000          # each decisive word's extra occurrences in what the merges are learnt from


def decisive_words(langs=LANGS) -> list[str]:
    """The decisive words of these languages (`langs_of`), from WORDS: the deciding word of
    each contrast answer and the values pretend turns, as the records say them, without the
    names (they are thousands, and a vocabulary of 8,192 that kept them all whole would give
    up most of its other merges). The list is pinned, so a tokenizer made again from the same
    dataset is the same one."""
    rows = [line.split("\t") for line in WORDS.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")]
    wanted = set(langs_of(langs))
    return sorted({word for lang, word in rows[1:] if lang in wanted})


def pieces_split(tok: Tokenizer, word: str) -> int:
    """How many of a word's pieces, as it stands after a space, a tokenizer gives more than
    one token. A piece is what the pre-tokenizer keeps together: it always parts a word at a
    hyphen or an apostrophe (Буенос-Айрес, в'єтнамською), and no merge crosses that, so a
    word is whole when each of its pieces is one token."""
    text = " " + word
    return sum(len(tok.encode(text[a:b], add_special_tokens=False).ids) > 1
               for _, (a, b) in tok.pre_tokenizer.pre_tokenize_str(text))


def split_words(tok: Tokenizer, words: list[str]) -> list[str]:
    """The words a tokenizer splits inside a piece (`pieces_split`)."""
    return [w for w in words if pieces_split(tok, w)]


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


def train(vocab: int = 8192, langs=LANGS, names: bool = True, digits: bool = False,
          whole: bool = False) -> str:
    """BPE merges learnt from train; with `digits`, learnt with every digit apart; with
    `whole`, learnt with each decisive word `WHOLE_TIMES` more times, at the same size,
    and refused unless each of them is then one token."""
    langs = langs_of(langs)
    data = dataset(langs, ["train"])
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizer(digits)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIALS, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    texts = (r for lang in langs for r in records(lang, "train"))
    if not names:
        pattern = person_names(langs)
        texts = (pattern.sub("", r) for r in texts)
    words = decisive_words(langs) if whole else []
    if words:
        texts = itertools.chain(texts, (" ".join([""] + [w] * WHOLE_TIMES) for w in words))
    tok.train_from_iterator(texts, trainer)
    left = split_words(tok, words)
    if left:
        raise SystemExit(f"{len(left)} decisive words still split, as {left[:10]}: raise WHOLE_TIMES")
    return save(tok, name_of(vocab, data["version"], names, "retrained" if digits else "glued", langs, whole), {
        "digits": "retrained" if digits else False,
        "trained_on": "train" if names else "train, with every person's name taken out",
        **({"whole": whole_note(words)} if whole else {}),
        "languages": list(langs), "dataset": data})


def whole_note(words: list[str]) -> dict:
    """What a whole tokenizer's note says of its words: how many, how often each was added,
    and the sha256 of the list as one word a line."""
    import hashlib
    listed = "".join(w + "\n" for w in words).encode("utf-8")
    return {"words": len(words), "times": WHOLE_TIMES, "list": WORDS.relative_to(HERE.parent).as_posix(),
            "sha256": hashlib.sha256(listed).hexdigest()}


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
        **({"whole": meta["whole"]} if "whole" in meta else {}),
        "trained_on": meta["trained_on"], "languages": meta["languages"], "dataset": meta["dataset"]})


def load(name: str) -> Tokenizer:
    folder = TOKENIZERS / name
    meta = read_json(folder / "meta.json")
    if sha256(folder / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise SystemExit(f"{folder}/tokenizer.json is not the tokenizer its meta.json names")
    return Tokenizer.from_file(str(folder / "tokenizer.json"))


def ensure(vocab: int, version: str, names: bool = True, digits="split", langs=LANGS,
           whole: bool = False) -> str:
    """The tokenizer of this size for this dataset version and these
    languages (`langs_of`), made if missing: digits split unless `digits`
    says "retrained" (or "glued", the plain base, which only `split_digits`
    reads); with `whole`, the decisive words whole."""
    name = name_of(vocab, version, names, digits, langs, whole)
    if (TOKENIZERS / name / "meta.json").exists():
        return name
    if digits == "glued":
        return train(vocab, langs, names=names, whole=whole)
    if digits_of(digits) == "split":
        return split_digits(ensure(vocab, version, names, "glued", langs, whole))
    return train(vocab, langs, names=names, digits=True, whole=whole)


def for_data(d: dict, version: str, whole: bool | None = None) -> str:
    """The tokenizer a config's `[data]` names, made if missing: learnt from
    its languages (`langs_of`), every digit a token of its own (`digits_of`
    refuses a config that asks otherwise); `whole` as the config's decoder
    makes it (`for_config`), else as `[data] whole` says (off when it says nothing)."""
    whole = bool(d.get("whole", False)) if whole is None else whole
    return ensure(d["vocab"], version, d.get("names", True), digits_of(d.get("digits")), d.get("languages", LANGS),
                  whole)


def for_config(cfg: dict, version: str) -> str:
    """Resolve the same tokenizer for measurement, training and cloud packaging: whole
    words as `common.whole_words` says, `[data] whole` or the decoder's default. A tokenizer
    pinned by `[books] tokenizer_version` is that one, whole only when `[data] whole = true`."""
    d, books = cfg["data"], cfg.get("books", {})
    if books.get("enabled") and books.get("tokenizer_version"):
        name = name_of(d["vocab"], books["tokenizer_version"], d.get("names", True), digits_of(d.get("digits")),
                       whole=d.get("whole") is True)
        if not (TOKENIZERS / name / "meta.json").is_file():
            raise FileNotFoundError(f"missing pinned tokenizer {name}")
        return name
    return for_data(d, version, whole_words(cfg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--no-names", action="store_true", help="learn no person's name as a token")
    ap.add_argument("--digits", default="split", choices=["split", "retrained"],
                    help="every digit a token of its own: split off in front of the plain BPE "
                         "(split, the default) or with the merges learnt anew (retrained)")
    ap.add_argument("--whole", action="store_true", help="each decisive word one token (vg3.1's default)")
    ap.add_argument("--langs", nargs="+", default=list(LANGS), help="the languages a config names")
    a = ap.parse_args()
    print(ensure(a.vocab, stats()["version"], not a.no_names, a.digits, a.langs, a.whole))


if __name__ == "__main__":
    main()
