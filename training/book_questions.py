"""Questions about a book passage that the passage alone answers.

A share of the book rows (`[books] question_share`) is read as an excerpt of
its passage followed by questions in the corpus format, "> " a question
and "< " its answer, in the chat or the corpus layout; and a share of the
chat phase's rows (`[books] chat_questions`) as short excerpts
(`question_chars`) and their questions in the chat layout, where the loss
is on the answers alone. The held-out books give the same questions as
a test (`[books] question_tests`).
Each answer is computed from the excerpt, and `solve` computes it again
from the record's text alone. The forms:

- `gap_choice`, `gap_open`: a sentence of the excerpt, quoted with one
  word replaced by ___: which word is missing, of four or open;
- `word_present`: which of four words the excerpt uses; the other three
  come from another passage and occur nowhere in the excerpt;
- `number_present`: which of four numbers the excerpt gives;
- `next_word`: which word comes right after a quoted run of words;
- `order`: which of two quoted sentences comes first.

An answer is a word or a number as the excerpt writes it, followed by a
full stop, or a sentence as the excerpt writes it. The wordings, two a
form in every language, are in nsm/langs/<code>/book_questions.yaml.
"""

from __future__ import annotations

import random
import re
from functools import cache

from nsm.core import yamlio
from nsm.core.realize import LANGS, Language

FORMS = ("gap_choice", "gap_open", "word_present", "number_present", "next_word", "order")
GAP = "___"
WORD_PATTERN = r"[^\W\d_]+(?:['’ʼ][^\W\d_]+)*"
WORD = re.compile(WORD_PATTERN)
NUMBER = re.compile(r"\d+")
QUOTES = frozenset('"“”„«»‘’‚‹›')
SENTENCE_END = re.compile(r"[.!?…]+[\"”»’)]*(?=\s)")
OPENERS = '"“„«‘(¿¡'
GAP_WORDS = (6, 30)      # words in a gapped sentence
ORDER_WORDS = (4, 16)    # words in a sentence of an order question
CONTEXT_WORDS = 3        # words quoted before the asked word
LETTERS = 4              # letters of an asked or offered word
ROUNDS = 40              # tries at drawing an absent number


@cache
def wordings() -> dict:
    return {code: yamlio.loads((LANGS / code / "book_questions.yaml").read_text(encoding="utf-8"))[0]
            for code in Language.available()}


def reflow(text: str) -> str:
    """Paragraphs one to a line, their hard line breaks and runs of spaces
    made single spaces, so a quoted sentence is always one line."""
    paragraphs = (" ".join(p.split()) for p in re.split(r"\n\s*\n", text))
    return "\n".join(p for p in paragraphs if p)


def sentences(excerpt: str) -> list[str]:
    """Sentences of each line: a run ends at . ! ? or … where the next
    word, after an opening quote or bracket, starts with a capital."""
    found = []
    for line in excerpt.split("\n"):
        start = 0
        for m in SENTENCE_END.finditer(line):
            rest = line[m.end():]
            head = rest.lstrip().lstrip(OPENERS)[:1]
            if head.isupper():
                found.append(line[start:m.end()])
                start = m.end() + len(rest) - len(rest.lstrip())
        found.append(line[start:])
    return [s.strip() for s in found if s.strip()]


def clean(span: str) -> bool:
    """A span that can be quoted: no quotes, angle brackets or underscores
    (Gutenberg's italics, and the gap mark)."""
    return not (QUOTES & set(span)) and not set("<>_") & set(span)


def whole(sentence: str) -> bool:
    """A sentence that starts with a capital: not the tail of a sentence
    the passage cut."""
    first = next((ch for ch in sentence if ch.isalpha()), "")
    return first.isupper()


def starts(flowed: str) -> list[int]:
    """Where a sentence of the reflowed passage starts: each line's start,
    and after a sentence end where the next word is capitalised."""
    found = [0] + [m.end() for m in re.finditer(r"\n", flowed)]
    for m in SENTENCE_END.finditer(flowed):
        rest = flowed[m.end():]
        gap = len(rest) - len(rest.lstrip(" "))
        if rest[gap:gap + 1] not in ("", "\n") and rest[gap:].lstrip(OPENERS)[:1].isupper():
            found.append(m.end() + gap)
    return sorted(set(s for s in found if s < len(flowed)))


def excerpt_of(text: str, chars: int, rng: random.Random | None = None) -> str | None:
    """The passage reflowed and cut after its last sentence that ends
    within `chars`, from its start, or with `rng` from a sentence it draws
    of those that leave at least half of `chars`; None when no line could
    open a question's turn."""
    flowed = reflow(text)
    if any(line.startswith((">", "<")) for line in flowed.split("\n")):
        return None
    if rng is not None:
        room = min(chars, len(flowed)) // 2
        flowed = flowed[rng.choice([s for s in starts(flowed) if len(flowed) - s >= room] or [0]):]
    if len(flowed) <= chars:
        return flowed
    cut = flowed[:chars]
    ends = [m.end() for m in SENTENCE_END.finditer(cut + " ")]
    return cut[:ends[-1]] if ends else None


def _fills(excerpt: str, before: str, after: str) -> list[str]:
    """Words that complete `before` ___ `after` to a span of the excerpt."""
    pattern = re.escape(before) + rf"(?<![^\W\d_'’ʼ])({WORD_PATTERN})(?![^\W\d_'’ʼ])" + re.escape(after)
    return [m.group(1) for m in re.finditer(pattern, excerpt)]


def _quote(lang: dict, span: str) -> str:
    left, right = lang["quote"]
    return f"{left}{span}{right}"


def _or(lang: dict, following: str) -> str:
    rule = lang.get("or_before")
    return rule["word"] if rule and re.match(rule["pattern"], following) else lang["or"]


def _options(lang: dict, items: list[str]) -> str:
    a, b, c, d = items
    return lang["options"].format(**{"a": a, "b": b, "c": c, "d": d, "or": _or(lang, d)})


def _gap(excerpt, sents, other, rng, choice):
    candidates = [s for s in sents if clean(s) and whole(s) and excerpt.count(s) == 1
                  and GAP_WORDS[0] <= len(WORD.findall(s)) <= GAP_WORDS[1]]
    rng.shuffle(candidates)
    pool = sorted({w for w in WORD.findall(excerpt) if len(w) >= LETTERS})
    for s in candidates:
        ms = [m for m in WORD.finditer(s) if len(m.group()) >= LETTERS]
        rng.shuffle(ms)
        for m in ms:
            word, before, after = m.group(), s[:m.start()], s[m.end():]
            if _fills(excerpt, before, after) != [word]:
                continue
            gapped = before + GAP + after
            if not choice:
                return dict(q=gapped), word
            others = [w for w in pool if w.casefold() != word.casefold() and w[0].isupper() == word[0].isupper()
                      and before + w + after not in excerpt]
            if len(others) < 3:
                continue
            options = rng.sample(others, 3) + [word]
            rng.shuffle(options)
            return dict(q=gapped, opts=options), word
    return None


def _word_present(excerpt, sents, other, rng):
    low = excerpt.casefold()
    mine = sorted({w for w in WORD.findall(excerpt) if len(w) >= LETTERS and w[0].islower()})
    absent = sorted({w for w in WORD.findall(other) if len(w) >= LETTERS and w[0].islower()
                     and w.casefold() not in low})
    if not mine or len(absent) < 3:
        return None
    word = rng.choice(mine)
    options = rng.sample(absent, 3) + [word]
    rng.shuffle(options)
    return dict(opts=options), word


def _number_present(excerpt, sents, other, rng):
    numbers = sorted({n for n in NUMBER.findall(excerpt) if len(n) <= 6})
    if not numbers:
        return None
    number = rng.choice(numbers)
    absent = set()
    for _ in range(ROUNDS):
        if len(absent) == 3:
            break
        digits = list(number)
        at = rng.randrange(len(digits))
        digits[at] = rng.choice([d for d in "0123456789" if d != digits[at] and (d != "0" or at or len(digits) == 1)])
        made = "".join(digits)
        if made not in excerpt:
            absent.add(made)
    if len(absent) < 3:
        return None
    options = sorted(absent) + [number]
    rng.shuffle(options)
    return dict(opts=options), number


def _next_word(excerpt, sents, other, rng):
    ms = list(WORD.finditer(excerpt))
    at = list(range(CONTEXT_WORDS, len(ms)))
    rng.shuffle(at)
    for k in at:
        first, last, target = ms[k - CONTEXT_WORDS], ms[k - 1], ms[k]
        span, between = excerpt[first.start():last.end()], excerpt[last.end():target.start()]
        if (between != " " or len(target.group()) < 2 or not clean(span) or "\n" in span
                or excerpt.count(span) != 1):
            continue
        return dict(q=span), target.group()
    return None


def _order(excerpt, sents, other, rng):
    candidates = [s for s in sents if clean(s) and whole(s) and excerpt.count(s) == 1
                  and ORDER_WORDS[0] <= len(WORD.findall(s)) <= ORDER_WORDS[1]]
    if len(candidates) < 2:
        return None
    for _ in range(4):
        a, b = rng.sample(candidates, 2)
        if a not in b and b not in a:
            return dict(a=a, b=b), (a if excerpt.index(a) < excerpt.index(b) else b)
    return None


MAKERS = {
    "gap_choice": lambda *x: _gap(*x, choice=True),
    "gap_open": lambda *x: _gap(*x, choice=False),
    "word_present": _word_present,
    "number_present": _number_present,
    "next_word": _next_word,
    "order": _order,
}


def _ask(lang: dict, form: str, slots: dict, rng) -> str:
    fill = {}
    if "q" in slots:
        fill["q"] = _quote(lang, slots["q"])
    if "opts" in slots:
        fill["opts"] = _options(lang, slots["opts"])
    if "a" in slots:
        fill["a"], fill["b"] = _quote(lang, slots["a"]), _quote(lang, slots["b"])
        fill["or"] = _or(lang, fill["b"])
    return rng.choice(lang["forms"][form]).format(**fill)


def answer_line(form: str, value: str) -> str:
    return value if form == "order" else f"{value}."


def ask(text: str, code: str, rng: random.Random, other: str, chars: int,
        forms=FORMS, n: int = 3, anywhere: bool = False) -> tuple[str, list[tuple[str, str, str]]] | None:
    """An excerpt of `text` and up to `n` (form, question, answer), each
    form at most once and one gap at most. `other` is another passage of
    the language: the source of words the excerpt does not use. With
    `anywhere`, the excerpt starts at a sentence `rng` draws."""
    lang = wordings()[code]
    excerpt = excerpt_of(text, chars, rng if anywhere else None)
    if not excerpt:
        return None
    sents = sentences(excerpt)
    order = list(forms)
    rng.shuffle(order)
    found = []
    for form in order:
        if len(found) == n:
            break
        if form.startswith("gap") and any(f.startswith("gap") for f, _, _ in found):
            continue
        made = MAKERS[form](excerpt, sents, other, rng)
        if made:
            slots, value = made
            found.append((form, _ask(lang, form, slots, rng), answer_line(form, value)))
    return (excerpt, found) if found else None


def record(excerpt: str, questions: list[tuple[str, str, str]]) -> str:
    return excerpt + "".join(f"\n> {q}\n< {a}" for _, q, a in questions)


# ------------------------------------------------------------------ solving


@cache
def _patterns(code: str) -> list[tuple[str, re.Pattern]]:
    """Each wording as a pattern whose groups are its quoted spans and options."""
    lang = wordings()[code]
    left, right = (re.escape(x) for x in lang["quote"])
    quoted = rf"{left}(.+?){right}"
    words = "|".join(re.escape(w) for w in {lang["or"], lang.get("or_before", {}).get("word", lang["or"])})
    opts = re.escape(lang["options"])
    for name in "abcd":
        opts = opts.replace(re.escape("{" + name + "}"), r"(.+?)")
    opts = opts.replace(re.escape("{or}"), f"(?:{words})")
    found = []
    for form, texts in lang["forms"].items():
        for text in texts:
            p = re.escape(text)
            p = p.replace(re.escape("{q}"), quoted).replace(re.escape("{opts}"), opts)
            p = p.replace(re.escape("{a}"), quoted).replace(re.escape("{b}"), quoted)
            p = p.replace(re.escape("{or}"), f"(?:{words})")
            found.append((form, re.compile(p)))
    return found


def solve(code: str, excerpt: str, question: str) -> tuple[str, str] | None:
    """(form, answer line) of a question, computed from the excerpt alone;
    None when the question is not one of the wordings or has no single
    answer in the excerpt."""
    for form, pattern in _patterns(code):
        m = pattern.fullmatch(question)
        if not m:
            continue
        g = m.groups()
        if form in ("gap_choice", "gap_open"):
            if g[0].count(GAP) != 1:
                return None
            before, after = g[0].split(GAP)
            fills = _fills(excerpt, before, after)
            if len(fills) != 1 or (form == "gap_choice" and fills[0] not in g[1:]):
                return None
            value = fills[0]
        elif form == "word_present":
            mine = {w.casefold() for w in WORD.findall(excerpt)}
            hits = [o for o in g if o.casefold() in mine]
            if len(hits) != 1:
                return None
            value = hits[0]
        elif form == "number_present":
            mine = set(NUMBER.findall(excerpt))
            hits = [o for o in g if o in mine]
            if len(hits) != 1:
                return None
            value = hits[0]
        elif form == "next_word":
            if excerpt.count(g[0]) != 1:
                return None
            after = re.match(rf" ({WORD_PATTERN})", excerpt[excerpt.index(g[0]) + len(g[0]):])
            if not after:
                return None
            value = after.group(1)
        else:
            a, b = g
            if excerpt.count(a) != 1 or excerpt.count(b) != 1:
                return None
            value = a if excerpt.index(a) < excerpt.index(b) else b
        return form, answer_line(form, value)
    return None


def solve_record(code: str, text: str) -> list[str | None]:
    """The answer line `solve` gives each question of a record's text."""
    lines = text.split("\n")
    first = next(i for i, line in enumerate(lines) if line.startswith("> "))
    excerpt = "\n".join(lines[:first])
    found = []
    for line in lines[first:]:
        if line.startswith("> "):
            made = solve(code, excerpt, line[2:])
            found.append(made and made[1])
    return found
