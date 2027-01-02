"""Fresh instructions in spare space after complete NSM records."""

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


def insert(seqs, masks, tok, eos, languages, seed, rate, *, chat=True):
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
    draws = []
    for i in rows[:round(len(rows) * rate)]:
        start = positions[i]
        if start == 0 or start + 8 >= seqs.shape[1]:
            break
        lang, task, prompt, answer = next(stream)
        if chat:
            text, ((lo, hi),) = data.chat_layout_text([dict(role="user", content=prompt),
                                                      dict(role="assistant", content=answer)])
        else:
            text = choices.text_of(prompt, answer)
            lo, hi = len(text) - len(answer), len(text)
        enc = tok.encode(text, add_special_tokens=False)
        ids = enc.ids + [eos]
        supervision = [int(y > lo and x < hi) for x, y in enc.offsets] + [int(not chat)]
        draws.append((lang, task, ids, supervision))

    # Match the tightest selected row first. Keep its original draw when
    # possible. A shorter one can take its place, leaving a larger hole
    # for a long question that would otherwise drop out of its family.
    by_lang, by_task = Counter(), Counter()
    answer_tokens = tokens = 0
    for i in reversed(rows[:len(draws)]):
        start = positions[i]
        room = seqs.shape[1] - start
        at = next((k for k in reversed(range(len(draws))) if len(draws[k][2]) <= room), None)
        if at is None:
            continue
        lang, task, ids, supervision = draws.pop(at)
        end = start + len(ids)
        seqs[i, start:end] = torch.tensor(ids, dtype=seqs.dtype)
        masks[i, start:end] = torch.tensor(supervision, dtype=masks.dtype)
        tokens += len(ids)
        answer_tokens += sum(supervision)
        by_lang[lang] += 1
        by_task[task] += 1
    return dict(records=sum(by_lang.values()), tokens=tokens, answer_tokens=answer_tokens,
                by_language=dict(by_lang), by_task=dict(by_task))


def corpus_rows(seqs, skill_at, schedule, epoch):
    """Keep the original NSM rows, excluding skills and scheduled book passages."""
    import torch

    eligible = torch.ones(len(seqs), dtype=torch.bool) if skill_at is None else ~skill_at
    if schedule and schedule.places[epoch]:
        text = eligible.nonzero().flatten()[-schedule.count(epoch):]
        eligible[text[schedule.book_rows(epoch)]] = False
    return eligible


def main_window(seqs, end, skill_at, schedule, epoch, tok, eos, languages, seed, rate, chat):
    """Fill the same bounded window in a run without a chat phase.

    The skill mask is in mixed row order. Book positions count only text
    rows and start after any first passes. Only the new prompts are excluded from the loss.
    """
    import torch
    from training.common import INSTRUCTION_ROWS

    eligible = corpus_rows(seqs, skill_at, schedule, epoch)
    indices = eligible[:end].nonzero().flatten()[:INSTRUCTION_ROWS]
    rows = seqs[indices]
    # The original main loss includes every non-padding target. The caller
    # will still ignore padding. Only the inserted exchange needs a mask.
    mask = torch.ones_like(rows, dtype=torch.bool)
    stats = insert(rows, mask, tok, eos, languages, seed, rate, chat=chat)
    seqs[indices] = rows
    limit = int(indices[-1]) + 1 if len(indices) else 0
    keep = torch.ones_like(seqs[:limit], dtype=torch.bool)
    keep[indices] = mask
    return keep, stats
