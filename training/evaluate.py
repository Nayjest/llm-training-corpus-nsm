"""Evaluate a model on the records of valid and probe.

Per language and split: bits per character in all, of the text and of
the answers (`data.py` says which is which), and the share of answers
the model gives exactly, as greedy decoding would write them. With
`keep`, also what a later comparison needs: one row per answer (right or
not, its bits, the model's most likely line) and the loss of every token.

A reply of `hello` (and of a conversation's opening or closer) has more
than one right text: «Привіт! Як справи?» may get any of the grammar's
greetings back, words that all is well, and invitations
(`chatfacts.reply_table`). Given the tokenizer, `evaluate` counts such
an answer right if greedy decoding writes any of them (`checked`).

`skills` scores the skill stream's held-out records (`data.SkillStream`):
per skill, the share whose whole answer greedy decoding writes exactly.

`number_sums` sums the natural records by the numbers they hold: in
digits, in words only, or none, and the answers that say a number —
where symbolic training that shares the text's notation would help.
"""

from __future__ import annotations

import gzip
import io
import json
import math
from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from nsm.chat import reply_of
from nsm.core.chatfacts import reply_table
from nsm.core.forms import requested
from nsm.core.kinds import RECORDS as NOT_A_STORY
from nsm.release import UK_EXTRA
from training.data import (THRESHOLD, WORD, Record, answer_blocks, answered, categories, char_counts, lines_of,
                           number_words, variant, variant_categories)
from training.model import autocast, device_of

LN2 = math.log(2)


def batches(recs: list[Record], batch_tokens: int):
    """Indexes of records in batches of similar length, each at most
    `batch_tokens` tokens wide once padded (a longer record alone)."""
    chunk: list[int] = []
    for j in sorted(range(len(recs)), key=lambda i: recs[i].size):
        width = recs[j].size + 1                 # the longest so far: the order is by length
        if chunk and (len(chunk) + 1) * width > batch_tokens:
            yield chunk
            chunk = []
        chunk.append(j)
    if chunk:
        yield chunk


@torch.no_grad()
def score(model, recs: list[Record], eos: int, batch_tokens: int = 8192) -> list[tuple]:
    """For each record: the loss (nats) of each target, whether it was the
    most likely token, and the most likely token; targets are the
    record's tokens and its closing <|endoftext|>, each read after
    <|endoftext|> and what came before."""
    model.eval()
    device = device_of(model)
    out: list = [None] * len(recs)
    for chunk in batches(recs, batch_tokens):
        width = max(recs[j].size for j in chunk) + 1
        ids = torch.full((len(chunk), width), eos, dtype=torch.long)
        for row, j in enumerate(chunk):
            seq = [eos] + recs[j].ids + [eos]
            ids[row, :len(seq)] = torch.tensor(seq)
        ids = ids.to(device)
        with autocast(device):
            logits = model(input_ids=ids, use_cache=False).logits
        logits = logits[:, :-1].float()
        target = ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                               reduction="none").view_as(target)
        best = logits.argmax(-1)
        right = best == target
        loss, right, best = loss.cpu().numpy(), right.cpu().numpy(), best.int().cpu().numpy()
        for row, j in enumerate(chunk):
            k = recs[j].size
            out[j] = (loss[row, :k], right[row, :k], best[row, :k])
        del logits
    torch.cuda.empty_cache()
    return out


def told(rec: Record) -> bool:
    """A story told as the answer to a request (`nsm.core.forms.told`):
    its first answer is the whole story, which has no one right text, so
    it is no answer to get exactly right. The bench scores it by a
    checker (`bench/cases/*.yaml`, skill `tell`): the story names what
    was asked for."""
    return (rec.type not in NOT_A_STORY and rec.type not in UK_EXTRA
            and requested(rec.text.split("\n")))


def newline_id(tok):
    """Only treat an independently encoded, reversible newline as a stop."""
    if tok is not None:
        ids = tok.encode("\n", add_special_tokens=False).ids
        if len(ids) == 1 and tok.decode(ids) == "\n":
            return ids[0]
    return None


def answer_parts(rec: Record, ok: np.ndarray, guess: np.ndarray, first: int, last: int, newline, eos=None):
    """Score the gold prefix and its separator independently under teacher forcing.

    Only drop a *separate* boundary token. A tokenizer can merge the final
    punctuation with a newline. Keep that whole token in the content score.
    """
    boundary = None
    if last - first > 1:
        if last == rec.size:
            boundary = "eos"
        elif not rec.starts:  # in_layout cleared offsets for chat turns
            boundary = "chat_end"
        else:
            stop = rec.starts[last] if last < len(rec.ids) else len(rec.text)
            if rec.text[rec.starts[last - 1]:stop] == "\n":
                boundary = "newline"
    if boundary is None:
        exact = bool(ok[first:last].all())
        return exact, exact, None, None
    content = bool(ok[first:last - 1].all())
    ended = bool(ok[last - 1])
    # Model.answer stops at either boundary, even between corpus turns.
    # An early EOS still loses strict credit. Chat requires its own stop.
    other_stop = newline if boundary == "eos" else eos if boundary == "newline" else None
    visible = ended or (other_stop is not None and int(guess[last - 1]) == other_stop)
    return content and visible, content, ended, boundary


class _CheckedScore(tuple):
    """Keep the original (loss, ok, guess) arrays and any accepted alternative spans.

    An alternative can have a different length. Splicing it into the original
    arrays would shift later turns and corrupt the reference token losses.
    """
    def __init__(self, original):
        self.matches = {}


def _answer(rec, scored, first, last, newline, eos):
    if isinstance(scored, _CheckedScore) and first in scored.matches:
        return scored.matches[first]
    _, ok, guess = scored
    return answer_parts(rec, ok, guess, first, last, newline, eos), guess[first:last]


def answer_rates(result: dict) -> str:
    """Keep the original whole-answer metric visible beside the two diagnostics."""
    def rate(key):
        x = result.get(key)
        return "—" if x is None else f"{x:.3f}"
    return (f"strict {rate('accuracy')}  reply {rate('reply_accuracy')}  "
            f"content {rate('content_accuracy')}  ending {rate('ending_accuracy')}")


def summarize(recs: list[Record], scored: list, cats: list | None = None, newline=None, eos=None) -> dict:
    """Bits per character (all, text, answers) and answers right, of a set of records.

    `cats` overrides each record's categories (`data.categories`): a third
    category, the chat template's special tokens, counts no characters and
    is reported apart as `bpc_format` (bits per character of the record),
    never in `bpc`, `bpc_text` or `bpc_answers`, so those stay comparable
    with runs that have no template."""
    bits = np.zeros(3)
    chars = np.zeros(2)
    answers = right = stories = 0
    reply_right = content_right = endings = ending_right = 0
    for n, (rec, (loss, ok, _)) in enumerate(zip(recs, scored)):
        cat = categories(rec) if cats is None else cats[n]
        for c in (0, 1, 2):
            bits[c] += loss[cat == c].sum() / LN2
        text_chars, answer_chars = char_counts(rec)
        chars += (text_chars, answer_chars)
        for k, (first, last, _) in enumerate(rec.answers):
            if k == 0 and told(rec):             # a story on request: counted apart
                stories += 1
                continue
            answers += 1
            (reply, content, ended, _), _ = _answer(rec, scored[n], first, last, newline, eos)
            reply_right += reply
            content_right += content
            endings += ended is not None
            ending_right += ended is True
            right += bool(ok[first:last].all())
    return {"bpc": float(bits[:2].sum() / chars.sum()) if chars.sum() else None,
            "bpc_text": float(bits[0] / chars[0]) if chars[0] else None,
            "bpc_answers": float(bits[1] / chars[1]) if chars[1] else None,
            "bpc_format": float(bits[2] / chars.sum()) if bits[2] and chars.sum() else None,
            "answers": answers, "right": right, "told": stories,
            "accuracy": right / answers if answers else None,
            "reply_right": reply_right, "reply_accuracy": reply_right / answers if answers else None,
            "content_right": content_right, "ending_only_errors": content_right - right,
            "content_accuracy": content_right / answers if answers else None,
            "endings": endings, "ending_right": ending_right,
            "ending_accuracy": ending_right / endings if endings else None,
            "records": len(recs), "chars": int(chars.sum())}


def in_layout(sets: dict[tuple[str, str], list[Record]], tok, layout: str,
              context: int) -> tuple[dict, dict]:
    """The sets' records read in `layout` (`data.variant`: in `chat`, their
    messages in the template, each answer an assistant turn with its
    `<|end|>`), and their categories for `summarize`. The characters and
    answers are the corpus format's, so bits per character compare across
    layouts; a record that no longer fits `context` is left out."""
    out, cats = {}, {}
    for key, recs in sets.items():
        made, made_cats = [], []
        for rec in recs:
            ids, answers = variant(rec, tok, layout)
            if len(ids) + 1 > context:
                continue
            # A corpus fallback still has character offsets, even in a chat run.
            starts = rec.starts if ids == rec.ids else []
            if layout == "chat" and ids != rec.ids:
                # The template gives assistant-turn indices. Per-answer reports
                # and number_sums look up the original source line instead.
                blocks = answer_blocks(rec.text)
                answers = [(a, b, blocks[turn][2]) for a, b, turn in answers]
            made.append(replace(rec, ids=ids, starts=starts, answers=answers, cache={}))
            made_cats.append(variant_categories(rec, tok, layout))
        out[key], cats[key] = made, made_cats
    return out, cats


def tests_in_layout(tests: dict[str, list[Record]], tok, layout: str, context: int) -> dict[str, list[Record]]:
    """The skills' held-out records (`data.SkillStream.tests`) read in
    `layout`, for `skills`: in `chat`, each answer an assistant turn that
    must end with its `<|end|>`; a record that no longer fits is left out."""
    found = {}
    for kind, recs in tests.items():
        made = []
        for rec in recs:
            ids, answers = variant(rec, tok, layout)
            if len(ids) + 1 <= context:
                made.append(replace(rec, ids=ids, starts=[], answers=answers, cache={}))
        found[kind] = made
    return found


CHECKED = ("hello", "conversation")      # types whose replies a checker scores


def checked(model, recs: list[Record], scored: list, tok, layout: str, eos: int) -> int:
    """Count a reply right if greedy decoding writes any reply the grammar
    allows to the user's line before it, not only the record's own: each
    other reply is scored in its place, and one whose every token is the
    most likely is what greedy decoding writes. Only exact alternatives
    change the strict flags. Keep the best matching prefix and its actual
    stop for the other metrics. Return the number of strict corrections."""
    alts, where = [], []
    for j, rec in enumerate(recs):
        if rec.type not in CHECKED:
            continue
        table = reply_table(rec.lang)
        lines = rec.text.split("\n")
        numbers = [n for n, (_, _, is_answer) in enumerate(lines_of(rec.text)) if is_answer]
        ok = scored[j][1]
        for k, (first, last, _) in enumerate(rec.answers):
            n = numbers[k] if k < len(numbers) else -1
            if n < 1 or ok[first:last].all() or not lines[n - 1].startswith("> "):
                continue
            for reply in sorted(table.get(lines[n - 1][2:], ())):
                if reply == lines[n][2:]:
                    continue
                text = "\n".join([*lines[:n], f"< {reply}", *lines[n + 1:]])
                enc = tok.encode(text, add_special_tokens=False)
                alt = answered(Record(rec.lang, rec.split, rec.index, text, enc.ids,
                                      [s for s, _ in enc.offsets], rec.type))
                ids, answers = variant(alt, tok, layout)
                starts = alt.starts if ids == alt.ids else []
                alts.append(replace(alt, ids=ids, starts=starts, answers=answers, cache={}))
                where.append((j, k))
    turned = set()
    newline = newline_id(tok) if alts else None
    for (j, k), alt, (_, alt_ok, guess) in zip(where, alts, score(model, alts, eos) if alts else []):
        if (j, k) in turned:
            continue
        first, last, _ = alt.answers[k]
        parts = answer_parts(alt, alt_ok, guess, first, last, newline, eos)
        reply, content, _, _ = parts
        if not content:
            continue
        a, b, _ = recs[j].answers[k]
        if alt_ok[first:last].all():
            scored[j][1][a:b] = True
            turned.add((j, k))
        else:
            # One accepted phrase may start with another. Prefer a closed
            # reply, then the longest matching prefix for the diagnostic.
            current, tokens = _answer(recs[j], scored[j], a, b, newline, eos)
            if (reply, content, last - first) <= (*current[:2], len(tokens)):
                continue
        if not isinstance(scored[j], _CheckedScore):
            scored[j] = _CheckedScore(scored[j])
        scored[j].matches[a] = parts, guess[first:last].copy()
    return len(turned)


def evaluate(model, sets: dict[tuple[str, str], list[Record]], eos: int,
             cats: dict | None = None, tok=None, layout: str = "corpus") -> dict:
    """`summarize` of each (language, split), and the mean over languages
    per split; `cats` (from `in_layout`) gives each set's categories.
    With `tok`, the replies of `CHECKED` types are scored by `checked`,
    the sets read in `layout`."""
    found, scored_all = {}, {}
    newline = newline_id(tok)
    for (lang, split), recs in sets.items():
        scored = score(model, recs, eos)
        if tok is not None:
            checked(model, recs, scored, tok, layout, eos)
        scored_all[(lang, split)] = scored
        found[f"{split}/{lang}"] = summarize(recs, scored, (cats or {}).get((lang, split)), newline, eos)
    for split in sorted({s for _, s in sets}):
        rows = [v for k, v in found.items() if k.startswith(f"{split}/")]
        mean = found[f"{split}/mean"] = {}
        for key in ("bpc", "bpc_text", "bpc_answers", "accuracy",
                    "reply_accuracy", "content_accuracy", "ending_accuracy"):
            values = [r[key] for r in rows if r[key] is not None]
            mean[key] = float(np.mean(values)) if values else None
        if any(r["bpc_format"] is not None for r in rows):
            found[f"{split}/mean"]["bpc_format"] = float(
                np.mean([r["bpc_format"] for r in rows if r["bpc_format"] is not None]))
    model.train()
    return found, scored_all


def books(model, corpus, eos: int, tok=None, context: int = 512) -> dict:
    """Held-out perplexity per content token, exact reading answers, and
    exact answers to the held-out passages' `book_questions` (`questions`,
    by form and language, without the close: in training a question
    row's answer is followed by its next question or by the end). With
    the short excerpts of the chat phase's questions (`asked_short`), the
    same of those (`questions_short`), and with `tok` of those in the chat
    layout (`questions_chat`, each answer an assistant turn with its
    `<|end|>`). Neither the template nor a synthetic passage boundary
    counts as prose."""
    recs = [Record(c.lang, "held", i, "", list(c.ids), []) for i, c in enumerate(corpus.held)]
    totals = defaultdict(lambda: [0.0, 0])
    for rec, (loss, _, _) in zip(recs, score(model, recs, eos)):
        for key in ("all", rec.lang):
            totals[key][0] += float(loss[:-1].sum(dtype=np.float64))
            totals[key][1] += len(rec.ids)
    ppl = {key: {"tokens": n, "perplexity": math.exp(nats / n)} for key, (nats, n) in totals.items()}
    counts = defaultdict(lambda: [0, 0])
    for rec, (_, ok, _) in zip(corpus.questions, score(model, corpus.questions, eos)):
        first, last, _ = rec.answers[0]
        for key in ("all", f"book/{rec.type}", f"lang/{rec.lang}"):
            counts[key][0] += int(ok[first:last].all())
            counts[key][1] += 1
    reading = {key: {"right": r, "questions": n, "accuracy": r / n} for key, (r, n) in counts.items()}
    def exact(tests: list[Record], close: int) -> dict | None:
        asked = defaultdict(lambda: [0, 0])
        for rec, (_, ok, _) in zip(tests, score(model, tests, eos) if tests else []):
            first, last, _ = rec.answers[0]
            for key in ("all", f"form/{rec.type}", f"lang/{rec.lang}"):
                asked[key][0] += int(ok[first:last - close].all())
                asked[key][1] += 1
        return {key: {"right": r, "questions": n, "accuracy": r / n} for key, (r, n) in sorted(asked.items())} or None

    found = {"held": ppl, "reading": reading or None, "questions": exact(getattr(corpus, "asked", []), 1)}
    short = getattr(corpus, "asked_short", [])
    if short:
        found["questions_short"] = exact(short, 1)
        if tok is not None:
            found["questions_chat"] = exact(in_layout({("books", "asked"): short}, tok, "chat", context)[0][
                ("books", "asked")], 0)
    model.train()
    return found


def skills(model, tests: dict[str, list[Record]], eos: int, facts=frozenset(),
           threshold: float = THRESHOLD) -> dict:
    """Each skill's share of its held-out records (`data.SkillStream.tests`)
    whose every answer is the model's most likely token at each of its
    tokens, the closing <|endoftext|> included: exactly what greedy
    decoding writes after the "<". How many skills reach `threshold`, the
    mean over skills, and the share right per language. A skill in `facts`
    is a table of facts, tested on recall."""
    kinds = list(tests)
    recs = [r for kind in kinds for r in tests[kind]]
    scored = score(model, recs, eos) if recs else []
    model.train()
    found, at = {}, 0
    langs: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for kind in kinds:
        n = len(tests[kind])
        right = 0
        for rec, (_, ok, _) in zip(tests[kind], scored[at:at + n]):
            good = all(bool(ok[first:last].all()) for first, last, _ in rec.answers)
            right += good
            langs[rec.lang][0] += 1
            langs[rec.lang][1] += good
        at += n
        found[kind] = {"records": n, "right": right, "accuracy": right / n if n else None,
                       "fact": kind in facts}
    rates = [v["accuracy"] for v in found.values() if v["accuracy"] is not None]
    return {"threshold": threshold, "passed": sum(r >= threshold for r in rates), "total": len(found),
            "mean": float(np.mean(rates)) if rates else None,
            "by_lang": {lang: right / n for lang, (n, right) in sorted(langs.items())},
            "kinds": found}


def type_sums(sets: dict[tuple[str, str], list[Record]], scored_all: dict,
              splits: tuple[str, ...] = ("valid", "probe")) -> dict[str, list]:
    """Per split and record type, over every language: [bits of text, bits
    of answers, characters of text, characters of answers, answers, right].
    Sums, not rates, so any group of types adds up to its bits per
    character and its share of answers right."""
    found: dict[str, list] = {}
    for (lang, split), recs in sets.items():
        if split not in splits:
            continue
        for rec, (loss, ok, _) in zip(recs, scored_all[(lang, split)]):
            cat = categories(rec)
            text_chars, answer_chars = char_counts(rec)
            right = sum(bool(ok[first:last].all()) for first, last, _ in rec.answers)
            row = found.setdefault(f"{split}/{rec.type}", [0.0, 0.0, 0, 0, 0, 0])
            row[0] += float(loss[cat == 0].sum()) / LN2
            row[1] += float(loss[cat == 1].sum()) / LN2
            row[2] += text_chars
            row[3] += answer_chars
            row[4] += len(rec.answers)
            row[5] += right
    return {k: [round(v[0], 2), round(v[1], 2), *v[2:]] for k, v in sorted(found.items())}


SYMBOLIC = "symbolic"        # the release's records of the skills: not natural text
NUMBER_GROUPS = ("digits", "words", "none")


def number_group(rec: Record) -> str:
    """`digits` for a record with a digit in it, `words` for one that says
    a number only in words, `none` otherwise."""
    if any(c.isdigit() for c in rec.text):
        return "digits"
    lexicon = number_words(rec.lang)
    return "words" if any(w.lower() in lexicon for w in WORD.findall(rec.text)) else "none"


def says_number(line: str, lang: str) -> bool:
    """Whether an answer line says a number, in digits or in words."""
    lexicon = number_words(lang)
    return any(c.isdigit() for c in line) or any(w.lower() in lexicon for w in WORD.findall(line))


def number_sums(sets: dict[tuple[str, str], list[Record]], scored_all: dict,
                splits: tuple[str, ...] = ("valid", "probe")) -> dict[str, list]:
    """Per split, over every language, the natural records (all but
    `symbolic`) by `number_group`, as `type_sums` sums them: [bits of
    text, bits of answers, characters of text, characters of answers,
    answers, right]; and `<split>/number answers`, the answers whose line
    says a number, in any group: [0, their bits, 0, their characters,
    answers, right]."""
    found: dict[str, list] = {}
    for (lang, split), recs in sets.items():
        if split not in splits:
            continue
        for rec, (loss, ok, _) in zip(recs, scored_all[(lang, split)]):
            if rec.type == SYMBOLIC:
                continue
            cat = categories(rec)
            text_chars, answer_chars = char_counts(rec)
            right = [bool(ok[first:last].all()) for first, last, _ in rec.answers]
            row = found.setdefault(f"{split}/{number_group(rec)}", [0.0, 0.0, 0, 0, 0, 0])
            row[0] += float(loss[cat == 0].sum()) / LN2
            row[1] += float(loss[cat == 1].sum()) / LN2
            row[2] += text_chars
            row[3] += answer_chars
            row[4] += len(rec.answers)
            row[5] += sum(right)
            spans = {number: (start, end) for start, end, number in answer_blocks(rec.text)}
            for (first, last, number), good in zip(rec.answers, right):
                start, end = spans[number]
                line = rec.text[start:end]
                if says_number(line[2:], lang):
                    nums = found.setdefault(f"{split}/number answers", [0.0, 0.0, 0, 0, 0, 0])
                    nums[1] += float(loss[first:last].sum()) / LN2
                    nums[3] += end - start
                    nums[4] += 1
                    nums[5] += good
    return {k: [round(v[0], 2), round(v[1], 2), *v[2:]] for k, v in sorted(found.items())}


def answer_rows(tok, sets: dict[tuple[str, str], list[Record]], scored_all: dict, eos: int) -> list[dict]:
    """One row per answer: where it is, its type, right or not, its bits, the
    true answer and the one made of the model's most likely tokens: a line,
    or a fenced block through its closing fence (`nsm.chat.reply_of`)."""
    rows = []
    newline = newline_id(tok)
    for key, recs in sets.items():
        for rec, scored in zip(recs, scored_all[key]):
            loss, ok, _ = scored
            spans = {number: (start, end) for start, end, number in answer_blocks(rec.text)}
            for k, (first, last, number) in enumerate(rec.answers):
                (reply, content, ended, boundary), tokens = _answer(rec, scored, first, last, newline, eos)
                predicted = reply_of(tok.decode([int(t) for t in tokens if t != eos],
                                                skip_special_tokens=True)).strip()
                rows.append({"lang": rec.lang, "split": rec.split, "record": rec.index, "line": number,
                             "type": rec.type, "right": bool(ok[first:last].all()),
                             "reply_right": reply, "content_right": content,
                             "ending": boundary, "ending_right": ended,
                             "told": k == 0 and told(rec),
                             "bits": round(float(loss[first:last].sum() / LN2), 3),
                             "gold": rec.text[spans[number][0] + 2:spans[number][1]],
                             "predicted": predicted})
    return rows


def token_losses(sets: dict, scored_all: dict) -> bytes:
    """Every target's loss (nats, float16) of each (language, split), in the
    records' order, and where each record starts: an .npz in bytes. The
    tokens themselves come back from the tokenizer and the text."""
    arrays = {}
    for (lang, split), recs in sets.items():
        scored = scored_all[(lang, split)]
        arrays[f"{split}/{lang}/loss"] = np.concatenate([s[0] for s in scored]).astype(np.float16)
        arrays[f"{split}/{lang}/start"] = np.cumsum([0] + [len(s[0]) for s in scored[:-1]]).astype(np.int64)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def write_rows(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def by_type(rows: list[dict]) -> dict:
    """Answers right per (split, type), over every language."""
    found = {}
    for r in rows:
        if r.get("told"):                       # a story on request is no answer to get exactly
            continue
        counts = found.setdefault(f"{r['split']}/{r['type']}", {"answers": 0, "right": 0})
        counts["answers"] += 1
        counts["right"] += r["right"]
        if "content_right" in r:  # older files and the majority baseline have no token spans
            for key, value in (("reply_right", r["reply_right"]),
                               ("content_right", r["content_right"]),
                               ("endings", r["ending_right"] is not None),
                               ("ending_right", r["ending_right"] is True),
                               ("ending_only_errors", r["content_right"] and not r["right"])):
                counts[key] = counts.get(key, 0) + value
    return dict(sorted(found.items()))
