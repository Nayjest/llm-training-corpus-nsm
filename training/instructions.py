"""Fresh chat instructions in spare space after complete NSM conversations."""

from collections import Counter
from functools import cache
import random

from nsm import release
from nsm.core import choices
from nsm.core.choices import held_out
from nsm.core.corpus import Item
from nsm.core.realize import Language

__all__ = ["cases", "held_out", "insert"]


@cache
def _held(code: str) -> release.Held:
    return release.Held.of(Language.load(code))


def _practice(code: str, text: str) -> bool:
    # Pair hashing already excludes validation. The release also reserves
    # names and other content for probe, including names used as distractors.
    return not _held(code).shows(Item("instruction", text=text))


def cases(languages, seed, *, testing=False):
    """Fresh draws in these languages; training draws keep out what the release holds for probe."""
    if not languages or set(languages) - set(Language.available()):
        raise ValueError(f"unsupported instruction languages: {languages}")
    return choices.cases([Language.load(code) for code in languages], seed,
                         testing=testing, accept=_practice)


def insert(seqs, masks, tok, eos, languages, seed, rate):
    """Add at most one conversation per selected row. Never overwrite an existing token."""
    import torch
    from training import data

    rng = random.Random(f"instruction-rows:{seed}")
    positions = (seqs >= 0).sum(dim=1).tolist()
    rows = list(range(len(positions)))
    rng.shuffle(rows)
    # Use the largest holes first. Break ties at random, independently of the prompt.
    rows.sort(key=positions.__getitem__)
    stream = cases(languages, seed)
    by_lang, by_task = Counter(), Counter()
    answer_tokens = tokens = 0
    for i in rows[:round(len(rows) * rate)]:
        start = positions[i]
        if start == 0 or start + 8 >= seqs.shape[1]:
            break
        lang, task, prompt, answer = next(stream)
        text, ((lo, hi),) = data.chat_layout_text([dict(role="user", content=prompt),
                                                  dict(role="assistant", content=answer)])
        enc = tok.encode(text, add_special_tokens=False)
        ids = enc.ids + [eos]
        end = start + len(ids)
        if end > seqs.shape[1]:
            continue
        supervision = [int(y > lo and x < hi) for x, y in enc.offsets] + [0]
        seqs[i, start:end] = torch.tensor(ids, dtype=seqs.dtype)
        masks[i, start:end] = torch.tensor(supervision, dtype=masks.dtype)
        tokens += len(ids)
        answer_tokens += sum(supervision)
        by_lang[lang] += 1
        by_task[task] += 1
    return dict(records=sum(by_lang.values()), tokens=tokens, answer_tokens=answer_tokens,
                by_language=dict(by_lang), by_task=dict(by_task))
