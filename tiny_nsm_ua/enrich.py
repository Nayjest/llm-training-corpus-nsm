"""Corpus types that need an LLM: paraphrase and free text of a layer.

Complements the corpus that `python -m nsm` builds without a model. Each
answer goes through the closure loop: the model gets the list of words
outside the allowed layer and rewrites until the text closes.

  paraphrase  `> Скажи те саме без слова «X»: <example>`  `< paraphrase`
  text        `> Розкажи щось, де є слова: …`             `< 3-5 sentences`

    python tiny_nsm_ua/enrich.py --types paraphrase --n 1
    python tiny_nsm_ua/enrich.py --types paraphrase,text --max-layer 4

Output: `tiny_nsm_ua/out/enriched.yaml` — same format as `python -m nsm`.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import microcore as mc

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))          # to see the nsm package
CORE = ROOT.parent / "nsm" / "lexicon"

from nsm.core.corpus import Item, dump            # noqa: E402
from nsm.__main__ import dialog                   # noqa: E402
from nsm.lexicon.model import Kind, Lexicon, Word  # noqa: E402

mc.configure(DOT_ENV_FILE=ROOT / ".env", PROMPT_TEMPLATES_PATH=ROOT / "tpl",
             STORAGE_PATH=ROOT / "storage")
OUT = ROOT / "out"
TRIES = 3


def content_words(lex: Lexicon, layer: int) -> list[str]:
    free = {w.lemma for w in lex.words.values() if w.free}
    return sorted(lex.allowed(layer) - free)


def closed_answer(lex: Lexicon, prompt, layer: int, key: str) -> str | None:
    """The model's answer field `key`, closed on the layer."""
    messages = [mc.UserMsg(prompt)]
    for _ in range(TRIES):
        answer = mc.llm(messages, retries=2, file_cache=True)
        try:
            text = answer.parse_json(required_fields=[key])[key]
        except mc.BadAIAnswer as e:
            messages += [answer.as_message(),
                         mc.UserMsg(f"Помилка: {e}. Поверни коректний JSON.")]
            continue
        outside = lex.check(text, layer)
        if not outside:
            return text
        messages += [answer.as_message(), mc.UserMsg(
            f"Є слова поза дозволеними: {', '.join(outside)}. "
            f"Перепиши без них, поверни повний JSON.")]
    return None


def paraphrase(word: Word, lex: Lexicon, rng) -> str | None:
    prompt = mc.tpl("paraphrase.j2", word=word.lemma, definition=word.definition,
                    sentence=word.example,
                    allowed=", ".join(content_words(lex, word.layer - 1)))
    text = closed_answer(lex, prompt, word.layer - 1, "paraphrase")
    return text and dialog(
        ("u", f"Скажи те саме без слова «{word.lemma}»: {word.example}"), ("a", text))


def free_text(word: Word, lex: Lexicon, rng, siblings: list[Word]) -> str | None:
    others = [w.lemma for w in siblings if w.lemma != word.lemma]
    words = [word.lemma] + rng.sample(others, min(2, len(others)))
    prompt = mc.tpl("text.j2", words=", ".join(words),
                    allowed=", ".join(content_words(lex, word.layer)),
                    names=", ".join(w.lemma for w in lex.of_kind(Kind.NAME)))
    text = closed_answer(lex, prompt, word.layer, "text")
    return text and dialog(("u", f"Розкажи щось, де є слова: {', '.join(words)}."),
                           ("a", text))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--types", default="paraphrase,text")
    ap.add_argument("--n", type=int, default=1, help="how many per word")
    ap.add_argument("--max-layer", type=int, default=99)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    lex = Lexicon.load(CORE)
    molecules = [w for w in lex.of_kind(Kind.MOLECULE)
                 if w.definition and w.layer <= a.max_layer]
    types = a.types.split(",")
    items: list[Item] = []

    for word in molecules:
        siblings = [w for w in molecules if w.layer == word.layer]
        for kind in types:
            for _ in range(a.n):
                if kind == "paraphrase":
                    text = paraphrase(word, lex, rng)
                elif kind == "text":
                    text = free_text(word, lex, rng, siblings)
                else:
                    raise SystemExit(f"unknown type: {kind}")
                if not text:
                    print(f"✗ {kind} {word.lemma}: did not close")
                    continue
                items.append(Item(kind, word.layer, text, word.lemma))
                print(f"✓ {kind} {word.lemma}")

    OUT.mkdir(exist_ok=True)
    dump(items, OUT / "enriched.yaml")
    print(f"{len(items)} records → {OUT / 'enriched.yaml'}")


if __name__ == "__main__":
    main()
