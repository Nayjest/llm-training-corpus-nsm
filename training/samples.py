"""What the model writes on its own: continuations of fixed prompts.

The prompts are the first sentence of the first `PER_LANG` stories of
`valid` in each language, one per scenario; greedy, so a run repeats.
`vocabulary` says how many of the words written train never shows: a
model that learned the corpus's language uses its words.
"""

from __future__ import annotations

import re

import torch

from training.common import records
from training.model import autocast, device_of

PER_LANG = 10
WORD = re.compile(r"\w+(?:['’]\w+)*")
SENTENCE = re.compile(r"^[^\n>\[|<]+?[.!?](?= |$)")


def prompts(langs, types: dict[str, dict[str, str]], per_lang: int = PER_LANG) -> list[dict]:
    """The first sentence of stories of valid, one per type, the first ones in the file."""
    found = []
    for lang in langs:
        seen = set()
        for i, text in enumerate(records(lang, "valid")):
            kind = types.get(lang, {}).get(text, "")
            m = SENTENCE.match(text)
            if not m or kind in seen or "\n" not in text or text.startswith(("> ", "[", "|", "—")):
                continue
            seen.add(kind)
            found.append({"lang": lang, "record": i, "type": kind, "prompt": m.group(0)})
            if len(seen) == per_lang:
                break
    return found


@torch.no_grad()
def continue_(model, tok, eos: int, items: list[dict], max_new: int = 200) -> list[dict]:
    """Each prompt's greedy continuation, up to <|endoftext|>: all at once,
    padded on the left."""
    if not items:
        return []
    model.eval()
    encoded = [[eos] + tok.encode(item["prompt"], add_special_tokens=False).ids for item in items]
    width = max(map(len, encoded))
    ids = torch.full((len(encoded), width), eos, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, seq in enumerate(encoded):
        ids[row, width - len(seq):] = torch.tensor(seq)
        mask[row, width - len(seq):] = 1
    device = device_of(model)
    with autocast(device):
        made = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=max_new,
                              do_sample=False, eos_token_id=eos, pad_token_id=eos)
    out = []
    for item, row in zip(items, made[:, width:].cpu().tolist()):
        ended = eos in row
        new = row[:row.index(eos)] if ended else row
        out.append({**item, "text": tok.decode(new, skip_special_tokens=True), "ended": ended})
    model.train()
    return out


def vocabulary(samples: list[dict], known: dict[str, set[str]]) -> dict:
    """Words written, and those train never shows, per language."""
    found = {}
    for lang in sorted({s["lang"] for s in samples}):
        words = [w.lower() for s in samples if s["lang"] == lang for w in WORD.findall(s["text"])]
        unknown = sorted({w for w in words if w not in known[lang]})
        found[lang] = {"words": len(words), "unknown": sum(w not in known[lang] for w in words),
                       "unknown_forms": unknown[:50]}
    return found


def known_words(langs) -> dict[str, set[str]]:
    return {lang: {w.lower() for r in records(lang, "train") for w in WORD.findall(r)} for lang in langs}
