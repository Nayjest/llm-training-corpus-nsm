"""One forward pass over all prompt/answer combinations, with a matched CE control."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from training.common import END, EOS, SPECIALS
from training.data import chat_prompt

from .groups import ANSWERS, LANGS, Group


@dataclass
class Encoded:
    group: Group
    prompts: list[list[int]]
    answers: list[list[int]]


def encode(tok, groups):
    if any(tok.token_to_id(t) is None for t in SPECIALS):
        raise ValueError("the export needs the NSM chat tokenizer")
    eos, end = tok.token_to_id(EOS), tok.token_to_id(END)
    result = []
    for group in groups:
        prompts = [chat_prompt([{"role": "user", "content": p}]) for p in group.prompts()]
        prefix = [[eos] + tok.encode(p, add_special_tokens=False).ids for p in prompts]
        answers = [tok.encode(a, add_special_tokens=False).ids + [end] for a in ANSWERS[group.lang]]
        result.append(Encoded(group, prefix, answers))
    return result


def schedule(train, steps, seed):
    """Shuffle whole groups. One per language per update with rotating translation offsets."""
    by_lang = [[g for g in train if g.group.lang == lang] for lang in LANGS]
    keys = [[g.group.key for g in rows] for rows in by_lang]
    if not keys[0] or any(k != keys[0] for k in keys):
        raise ValueError("missing or misaligned translations")
    rng = random.Random(seed)
    n = len(keys[0])
    order = list(range(n))
    batches = []
    for step in range(steps):
        if step % n == 0:
            rng.shuffle(order)
        batches.append([rows[order[(step + i * n // len(LANGS)) % n]] for i, rows in enumerate(by_lang)])
    return batches


def collate(batch, pad, context, device):
    sequences, positions, targets = [], [], []
    for record in batch:
        for prompt in record.prompts:
            for answer in record.answers:
                start = len(prompt) - 1
                sequences.append(prompt + answer[:-1])
                positions.append(list(range(start, start + len(answer))))
                targets.append(answer)
    width = max(map(len, sequences))
    if width > context:
        raise ValueError(f"input needs {width} tokens but context is {context}")
    length = max(map(len, targets))

    def tensor(rows, size, fill):
        return torch.tensor([r + [fill] * (size - len(r)) for r in rows], dtype=torch.long, device=device)

    return tensor(sequences, width, pad), tensor(positions, length, 0), tensor(targets, length, -100)


def scores(model, tensors):
    """[group, prompt, answer] mean token log probability and exact greedy match."""
    ids, positions, targets = tensors
    # Causal attention cannot see right padding. Project only the response positions.
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    row = torch.arange(len(ids), device=ids.device)[:, None]
    logits = model.lm_head(hidden[row, positions]).float()
    nll = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    valid = targets != -100
    logp = -nll.sum(-1) / valid.sum(-1)
    exact = ((logits.detach().argmax(-1) == targets) | ~valid).all(-1)
    return logp.view(-1, 3, 3), exact.view(-1, 3, 3)


def objective(logp, weight, temperature=0.25):
    """Compare prompts for the SAME answer so a constant answer prior cannot win."""
    gold = logp.diagonal(dim1=1, dim2=2)
    ce = -gold.mean()
    contrast = -F.log_softmax(logp / temperature, dim=1).diagonal(dim1=1, dim2=2).mean()
    return ce + weight * contrast, ce, contrast


def group_results(batch, logp, exact):
    hits = exact.diagonal(dim1=1, dim2=2).tolist()
    # Ties are not wins. The forced diagnostic cannot count invalid free text as exact.
    best = logp.topk(2, dim=2).values
    forced = ((logp.diagonal(dim1=1, dim2=2) == best[:, :, 0]) & (best[:, :, 0] > best[:, :, 1])).tolist()
    return [{"key": g.group.key, "lang": g.group.lang, "relation": g.group.relation,
             "exact": h, "whole": all(h), "forced": f, "forced_whole": all(f), "logp": s}
            for g, h, f, s in zip(batch, hits, forced, logp.tolist(), strict=True)]
