"""Frozen first-line grader used by the 881, 925 and 977 check studies.

Copied from bench/run.py and training/bench.py at 5fd37949, with pattern
caching. Keep the historical row schema so archived runs can be verified.
Each study supplies its own frozen questions and phrases.
"""

import re
from functools import lru_cache

WORD = re.compile(r"\w+(?:'\w+)*")
APOSTROPHES = "'’ʼ"
# Where a sentence ends: at . ! or ? (and any closing quote) before a space,
# a letter or the end. "Ні.У сумці." is two sentences; "Mr. Swanger", "3.5"
# and "the words “as … as”" are not cut.
END = re.compile(r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)[.!?]+[»”\"']*(?=\s|[^\W\d_]|$)")
# What opens a reason right after an answer: the corpus's colon ("Ні: вона
# купила б…"), a dash, or a word for "because" in one of the bench's languages.
OPENS = r"\s*(?:[:—–]|,?\s*(?:because|бо|тому що|оскільки|адже|porque|ya que|bo|ponieważ|gdyż)(?!\w))"
REASON = re.compile(OPENS, re.I)


@lru_cache(maxsize=4096)
def pattern(phrase: str) -> re.Pattern:
    """The phrase as whole words, in any case: "no" is not said by "know".
    Any apostrophe stands for another (п'ять, п’ять, пʼять), and any run of
    spaces or of markdown's * for a space ("en la **caja**"). "…" stands
    for any words between: "Kate … 6 years" is said by "Kate is older than
    Paul by 6 years". Numbers are whole too: "4 7 0 3 9" is not said by
    "4 7 0 3 9 9", nor "12" by "10/12" or "1.2". A colon after a word
    stands for anything that opens a reason: "Ні: … купила б молоко" is
    said by «Ні, бо вона купила б молоко» too."""
    def word(w: str) -> str:
        opens = w.endswith(":") and len(w) > 1
        w = re.sub(f"[{APOSTROPHES}]", f"[{APOSTROPHES}]", re.escape(w[:-1] if opens else w))
        return w + OPENS if opens else w

    def words(part: str) -> str:
        return r"[\s*]+".join(map(word, part.split()))
    phrase = phrase.strip()
    before = r"(?<!\d\s)(?<!\d[.,:/])" if phrase[:1].isdigit() else ""
    after = r"(?!\s\d)(?![.,:/]\d)" if phrase[-1:].isdigit() else ""
    return re.compile(rf"(?<!\w){before}{r'\W(?:.*?\W)?'.join(map(words, phrase.split('…')))}(?!\w){after}",
                      re.I)


def where(m: re.Match) -> tuple[int, int]:
    """Earlier comes first; at the same place the longer phrase is what is
    said: "No se puede saber" is not "No"."""
    return m.start(), m.start() - m.end()


def first(answer: str, phrases: list[str]) -> re.Match | None:
    """Where the answer first says one of the phrases."""
    found = [m for p in phrases if (m := pattern(p).search(answer))]
    return min(found, key=where, default=None)


def graded(answer: str, question: str | None, phrases: list[str]) -> tuple[int, int]:
    """Where the graded part of the answer starts and ends. An answer to a
    question is its first sentence: "Martín. … «No se pueden…»" does not
    answer "No". A sentence that only repeats one word of the question,
    and says none of `phrases`, leads in: "Inés. Inés se acostó." answers
    «¿Qué pasó primero: Inés encontró… o se acostó?» with its second
    sentence. A text the model goes on with, or a reply in a chat, is
    read whole."""
    if question is None:
        return 0, len(answer)
    asked = {w.lower() for w in WORD.findall(question)}
    start = 0
    while end := END.search(answer, start):
        sentence = answer[start:end.end()]
        said = WORD.findall(sentence)
        if len(said) != 1 or said[0].lower() not in asked or first(sentence, phrases):
            return start, end.end()
        start = end.end()
    return start, len(answer)


def passed(answer: str, expect: list[str], reject: list[str], question: str | None = None) -> bool:
    """An answer is what it says first: "Стіл важчий за ключ" says "стіл",
    and a rejected word after it is only the explanation. A reason given
    right after it ("Ні: вона позичила б м'яч", "No, because …") is part
    of the answer, so it passes only if a longer phrase of `expect` says
    the reason too (`Ні: … купила б молоко`)."""
    start, end = graded(answer, question, expect + reject)
    part = answer[start:end]
    said, wrong = first(part, expect), first(part, reject)
    return (said is not None and (wrong is None or where(said) < where(wrong))
            and not REASON.match(part, said.end()))


def first_line(response: str) -> str:
    """The first line of the response. A line that only leads in ("The
    program prints:") goes on with the next one; a markdown fence (```) is
    not a line."""
    lines = [s for line in response.split("\n") if (s := line.strip()) and not s.startswith("```")]
    if len(lines) > 1 and lines[0].endswith(":"):
        return f"{lines[0]} {lines[1]}"
    return lines[0] if lines else ""


def score(asked: list[dict], answers: list[str], ended: list[bool] | None = None) -> list[dict]:
    rows = []
    for n, (item, raw) in enumerate(zip(asked, answers)):
        answer = first_line(raw)
        row = {"id": item["id"], "skill": item["skill"], "lang": item["lang"],
               "question": item["question"], "answer": answer,
               "passed": passed(answer, item["expect"], item["reject"], item["question"])}
        if ended is not None:
            row["ended"] = ended[n]
        rows.append(row)
    return rows
