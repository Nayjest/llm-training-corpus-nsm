"""Fresh chat instructions in spare space after complete NSM conversations."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from nsm.core.realize import Language


def held_out(kind, a, b):
    """Keep both orders, targets, output forms and translations together."""
    prefix = "letter-routing" if kind == "number" else "people-routing"
    key = f"{prefix}:{min(a, b)}:{max(a, b)}"
    return hashlib.sha256(key.encode()).digest()[0] < 32


def cases(languages, seed, *, testing=False):
    """Generate an unambiguous user message and one assistant turn per draw."""
    rng = random.Random(f"chat-instructions-v2:{seed}")
    forms = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    if not languages or set(languages) - forms.keys():
        raise ValueError(f"unsupported instruction languages: {languages}")
    names = {lang: list(dict.fromkeys(n["name"] for n in Language.load(lang).names)) for lang in languages}
    # Match the output to the instruction. A majority of label targets teaches
    # a shortcut: always answer A/B whenever options appear, even for name requests.
    # Calibrated on the four-language L runs and the six-language book run.
    # The book run needed more label examples to retain name-to-letter accuracy.
    lookup = "find_letter" if len(names) == 6 else "find_name"
    tasks = ["repeat", "fact_letter", "find_number", lookup] + ["find_name"] * 2 + ["fact_name"] * 2
    order = [(lang, task, side) for lang in sorted(names) for task in tasks for side in (0, 1)]
    seen = set()
    while True:
        rng.shuffle(order)
        for lang, task, side in order:
            f = forms[lang]
            numeric = task in ("find_number", "repeat")
            kind = "number" if numeric else "name"
            for _ in range(1000):
                a, b = rng.sample(range(10, 10000) if numeric else range(len(names[lang])), 2)
                if held_out(kind, a, b) != testing:
                    continue
                values = (str(a), str(b)) if numeric else (names[lang][a], names[lang][b])
                label, target = "AB"[side], values[side]
                options = f"A. {values[0]}\nB. {values[1]}"
                if task == "repeat":
                    prompt = options + "\n" + rng.choice(f["repeat"]).format(x=label)
                    answer = label
                else:
                    if task.startswith("fact"):
                        actions = rng.sample(range(len(f["fact"])), 2)
                        facts = [f["fact"][i].format(x=x) for i, x in zip(actions, values)]
                        rng.shuffle(facts)
                        body = " ".join(facts + [f["ask"][actions[side]]])
                        by_letter = task == "fact_letter"
                    else:
                        body = rng.choice(f["find"]).format(x=target)
                        by_letter = task == "find_letter"
                    answer = label if by_letter else target
                    suffix = rng.choice(f["letter" if by_letter else kind])
                    pieces = [body]
                    if by_letter or task.startswith("find") or rng.choice((True, False)):
                        pieces.insert(rng.randrange(2), options)
                    prompt = "\n".join(pieces + [suffix])
                if prompt not in seen:
                    seen.add(prompt)
                    yield lang, task, prompt, answer + "."
                    break
            else:
                raise ValueError(f"exhausted unique {lang}/{task} instructions")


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
