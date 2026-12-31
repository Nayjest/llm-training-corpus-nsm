"""Does a model trained on the corpus do what the corpus teaches?

Each case in cases/<lang>.yaml is a short text that no dataset holds,
written in the corpus's words and record format, with questions about
it. The model continues the text. A response passes if the first
substantive answer matches an expected phrase before a rejected one.
Cases can list specific reasons to check after a short answer.

    python bench/run.py --check                  # the cases against datasets/, no model
    python bench/run.py                          # ask the model set in bench/.env
    python bench/run.py --lang uk --out uk.jsonl
    python bench/run.py --lang uk --log          # and print each request and response
"""
import argparse
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import yaml

VERSION = "7.0.0"
HERE = Path(__file__).resolve().parent
DATASETS = HERE.parent / "datasets"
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
LEAD_IN = re.compile(
    r"(?:sorry(?: about that)?|kein Problem|Entschuldigung|pardon(?:, je me suis trompé)?|"
    r"sí|¡claro|¡ah|¡exacto)[.!?]+", re.I)
NEGATED = re.compile(r"\b(?:not|nie|не(?: був| була| було| були| є)?|pas|no)\s+[*«“\"]*$", re.I)
DENIED = re.compile(r"""[*»”"']*\s+(?:is (?:wrong|incorrect)|isn't right)\b""", re.I)
ALTERNATIVE = re.compile(r"\b(?:or|o|czy|чи|oder|ou)\b", re.I)

# Explicit answers are stronger evidence than mentions in a derivation.
LABEL = re.compile(
    r"\b(?:final answer|(?:the )?answer|(?:la )?respuesta(?: final)?|réponse(?: finale)?|antwort|"
    r"odpowiedź(?: na pytanie)?|відповідь|ответ|conclusion|conclusión|висновок)"
    r"[* ]*(?::|(?:is|es)\b:?)[* ]*", re.I)
# What closes a derivation before its result: «⇒ 4.» in any language, and
# the closers of the corpus's languages ("So we get 4.", «Виходить 4.»).
THEREFORE = re.compile(
    r"(?:^|[.!?]\s+|\*\*|\d\s+)[* ]*(?:⇒|so,|so it's|so we get|so the (?:answer|result) is|"
    r"the answer is|that gives|therefore,?|thus,?|"
    r"por lo tanto,?|así que(?: da)?|entonces,|la respuesta es|resultado:|sale|"
    r"zatem|ostatecznie|czyli|wynik:|odpowiedź:|wychodzi|daje to|otrzymujemy|"
    r"отже,?|таким чином,?|таким образом,?|відповідь:|виходить|тож маємо|у результаті|результат:|"
    r"also,?|somit|das ergebnis ist|die antwort ist|das ergibt|es kommt|"
    r"ça fait donc|ça (?:fait|donne)|donc,?|la réponse est|le résultat est|on obtient)\s+", re.I)
QUANTITY = re.compile(r"\b(?:has|have|tiene|ma|має|hat)\s+[* ]*", re.I)
EQUALS = re.compile(r"(?<![=<>!])=\s*[*$ ]*(?=\d)")


def load_cases(lang: str | None = None) -> list[dict]:
    """Every case, its language taken from the name of its file."""
    cases = []
    for path in sorted((HERE / "cases").glob("*.yaml")):
        if lang in (None, path.stem):
            cases += [dict(case, lang=path.stem) for case in yaml.safe_load(path.read_text("utf-8"))]
    return cases


def name(case: dict) -> str:
    return f"{case['lang']}.{case['id']}"


def checks(case: dict) -> list[tuple[str | None, str, list | dict, list]]:
    """(question, prompt, expect, reject) for each answer the case asks for;
    for an item graded by the `block` rule, `expect` is its `block` (a dict).
    No space after "<": a word-piece model puts it into the answer's first token."""
    text = case["text"].strip()
    if "ask" not in case:
        return [(None, text, case["expect"], case.get("reject", []))]
    return [(a["q"], f"{text}\n> {a['q']}\n<", a["block"] if "block" in a else a["expect"], a.get("reject", []))
            for a in case["ask"]]


def phrases_of(expect: list | dict) -> list[str]:
    """What an item expects in words: its phrases, or a block's text."""
    return [expect["text"]] if isinstance(expect, dict) else list(expect)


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
    before = r"(?<![-−])(?<!\d\s)(?<!\d[.,:/])" if phrase[:1].isdigit() else ""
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


def copy_tokens(text: str) -> list[re.Match]:
    """Ignore dialogue markers, quotes and Markdown when comparing a copy."""
    return list(WORD.finditer(text.replace("’", "'").replace("ʼ", "'")))


def after_echo(answer: str, question: str | None, prompt: str | None) -> int:
    """Remove whole passages and questions, never just a matching fact or option."""
    sources = [question] if question else []
    if prompt:
        history, _, last = prompt.rpartition("> ")
        sources.extend((prompt, history, answer_text(prompt), last))
    tokens = copy_tokens(answer)
    words = [m.group().casefold() for m in tokens]
    copies = [[m.group().casefold() for m in copy_tokens(s)] for s in sources if s]
    # A long story replayed with one word omitted or substituted still
    # supplies no answer. Only compare a full reply, never a short extract.
    if len(words) >= 10 and prompt and len(END.findall(answer)) >= 2:
        story = [m.group().casefold() for m in copy_tokens(answer_text(prompt))]
        if len(story) in (len(words), len(words) + 1):
            mismatch = next((i for i, w in enumerate(words) if w != story[i]), len(words))
            resume = mismatch + 1 if len(words) == len(story) else mismatch
            if words[resume:] == story[mismatch + 1:]:
                return len(answer)
    # A model may replay both the passage and the question, or prefix
    # either with "Answer:". Keep offsets in the original for highlighting.
    start = n = 0
    while n < len(words):
        label = LABEL.match(answer, tokens[n].start())
        if label:
            start = label.end()
            while n < len(words) and tokens[n].start() < start:
                n += 1
            continue
        length = max((len(c) for c in copies if words[n:n+len(c)] == c), default=0)
        if not length:
            break
        n += length
        if n == len(words):
            return len(answer)
        # Keep a mathematical expression intact, e.g. "1+1=2".
        gap = answer[tokens[n-1].end():tokens[n].start()]
        if words[n - 1].isdigit() and any(sign in gap for sign in "=+-/×"):
            break
        start = tokens[n].start()
    return start


def conclusion(answer: str, start: int, phrases: list[str]) -> int:
    """Locate a stated result without preferring either side of the check."""
    end = END.search(answer, start)
    opening = answer[start:end.end() if end else None]
    initial = first(opening, phrases)
    # A direct reply like "No, …" precedes its explanation.
    if initial and not WORD.search(opening[:initial.start()]) and re.match(
            r"[* ]*(?:[,.:!?—]|es\b|$)", opening[initial.end():]):
        return start

    # Do not let a later check of a stated quantity replace it. The value
    # might be wrong and absent from both phrase lists ("Kate has 8 pears").
    # An operand ("Kate has 10 - 7") still needs its calculation.
    if any(p.isdecimal() for p in phrases):
        possession = QUANTITY.search(opening)
        at = possession.end() if possession else 0
        value = re.match(r"[* ]*\d+\b", opening[at:])
        stop = at + value.end() if value else None
        if possession and initial and initial.start() == at:
            stop = initial.end()
        # A list of premises or another explicit quantity can introduce
        # a derivation ("Daniel has 5. He gives 2. So he has 5 - 2 = 3.").
        if (stop and ":" not in opening[:at] and not (end and QUANTITY.search(answer, end.end()))
                and not re.match(r"\s*(?:[-−+×÷/=]|\*\s*\d)", opening[stop:])):
            return start

    labels = list(LABEL.finditer(answer, start))
    if labels and (not initial or re.search(r"[*#.,!?]\s*$", answer[:labels[-1].start()])):
        start = labels[-1].end()
    else:
        leads = list(THEREFORE.finditer(answer, start))
        if leads:
            last = leads[-1].end()
            tail = answer[last:].rstrip("* .!?")
            # A connective in the middle of an explanation is not a conclusion.
            if (tail and tail[-1] not in "-+:" and not END.search(tail)
                    and (not initial or first(tail, phrases) or re.search(r"\d", tail))):
                start = last

    return calculation_result(answer, start, phrases, initial)


def calculation_result(answer: str, start: int, phrases: list[str], initial: re.Match | None) -> int:
    """Skip operands in a calculation ending in a single result.
    Keep lists and full traces intact. The same phrase matcher still scores the result.
    """
    if "=" not in answer or not any(p.isdecimal() for p in phrases):
        return start
    if any(re.search(r"\d \d", p) for p in phrases):
        return start
    equations = list(EQUALS.finditer(answer, start))
    if not equations:
        return start
    result = equations[-1].end()
    # A calculation checking a quotient can end in its remainder.
    if initial:
        if start == 0 and re.search(r"=\s*[* ]*$", initial.string[:initial.start()]):
            return start
        if re.search(r"\b(?:remainder|residuo|reszta|остача)\b", answer[start:result], re.I):
            return start

    tail = answer[result:]
    # A final clause may report a different person's total.
    later = re.search(r"(?:[.!?]\s+[* ]*|,\s*więc\s+)(?=[^\d.?!]*\d+[^\d.?!]*[.!?]?[* ]*$)", tail)
    if later:
        return result + later.end()
    # Allow the result to be repeated, as in "5 - 2 = 3. She has 3 left."
    if re.fullmatch(r"(\d+)(?:[^\d=]+\b\1\b)?[^\d=]*", tail):
        return result
    return start


def graded(answer: str, question: str | None, phrases: list[str],
           *, prompt: str | None = None) -> tuple[int, int]:
    """Locate the answer after any echo or marked derivation.
    For questions, read the first substantive sentence of that reply. "Martín. … «No se pueden…»" does not
    answer "No". A sentence that only repeats one word of the question,
    and says none of `phrases`, leads in: "Inés. Inés se acostó." answers
    «¿Qué pasó primero: Inés encontró… o se acostó?» with its second
    sentence. A phrase that starts in the first sentence may finish
    in the next one. Chat replies and continuations have no sentence limit."""
    start = after_echo(answer, question, prompt)
    result = conclusion(answer, start, phrases)
    if result > start:
        start = result + after_echo(answer[result:], question, prompt)
    if question is None:
        return start, len(answer)
    asked = {w.lower() for w in WORD.findall(question)}
    while end := END.search(answer, start):
        sentence = answer[start:end.end()]
        said = WORD.findall(sentence)
        lead = (len(said) == 1 and said[0].lower() in asked) or LEAD_IN.fullmatch(sentence.strip())
        if not lead or first(sentence, phrases):
            if end.end() < len(answer) and any("…" in p for p in phrases):
                following = END.search(answer, end.end())
                limit = following.end() if following else len(answer)
                match = first(answer[start:limit], phrases)
                if match and start + match.start() < end.end() < start + match.end():
                    return start, limit
            return start, end.end()
        start = end.end()
    return start, len(answer)


def passed(answer: str, expect: list[str], reject: list[str], question: str | None = None,
           *, prompt: str | None = None) -> bool:
    """Within the selected reply, use the first matching phrase. "Стіл важчий за ключ" says "стіл",
    and a rejected word after it is usually the explanation. Only
    require a listed reason if this case specifies one for that reply."""
    if not answer:
        return False
    start, end = graded(answer, question, expect + reject, prompt=prompt)
    part = answer[start:end]
    said, wrong = first(part, expect), first(part, reject)
    if not said or (wrong and where(wrong) <= where(said)):
        return False
    if NEGATED.search(part[:said.start()]) or DENIED.match(part, said.end()):
        return False
    # Repeating both choices ("Kate or Paul") makes no selection.
    if wrong and wrong.start() >= said.end():
        between = part[said.end():wrong.start()].strip(" ,*")
        if ALTERNATIVE.fullmatch(between) or between in {"/", "|"}:
            return False
        # A connector in one language may be a preposition in another
        # ("o" in Polish). Look for the choice word used in this question.
        choices = set(ALTERNATIVE.findall((question or "").casefold()))
        if choices:
            if choices.intersection(ALTERNATIVE.findall(between.casefold())) or between.casefold() in {
                    "", "and", "i", "y", "і", "й", "und", "et"}:
                return False
    if REASON.match(part, said.end()):
        return not any(p.casefold().startswith(said.group().casefold() + ": ") for p in expect)
    return True


def marked(answer: str, expect: list[str], reject: list[str], question: str | None = None,
           *, prompt: str | None = None) -> str:
    """The answer, what it says of `expect` first in green, of `reject` in red;
    only in the part that is graded."""
    import microcore as mc
    start, end = graded(answer, question, expect + reject, prompt=prompt)
    found = [(m, color) for m, color in ((first(answer[start:end], expect), mc.ui.green),
                                         (first(answer[start:end], reject), mc.ui.red)) if m]
    out, at = "", 0
    for m, color in sorted(found, key=lambda f: f[0].start()):
        if start + m.start() >= at:
            out += answer[at:start + m.start()] + color(m.group())
            at = start + m.end()
    return out + answer[at:]


def flat(text: str) -> str:
    return " ".join(text.split())


def check(cases: list[dict]) -> list[str]:
    """What a case may not do: repeat a text of the datasets, ask a
    question of a `*_new` skill that the datasets hold, or say a word
    or a character train never shows, unless `new_words` names the word
    or a word with that character;
    or name in `related` a scenario or record type the datasets do not have;
    or, if it says what it `generalizes`, be passed without reading its text;
    or give a `block` that does not read as its format.
    Of `expect` only the first phrase is held to train: it is the corpus's
    own answer, and the others are other ways to say it (another form of
    a word, a chat model's words). A block's text is held to train whole."""
    ids = Counter(name(c) for c in cases)
    problems = [f"{i}: {n} cases have this id" for i, n in ids.items() if n > 1]
    stats = json.loads((DATASETS / "stats.json").read_text("utf-8"))["languages"]
    for lang in sorted({c["lang"] for c in cases}):
        kinds = set(stats.get(lang, {}).get("types", {}))
        raw = (DATASETS / lang / "train.txt").read_text("utf-8")
        usual = usual_answers(raw) if any("generalizes" in c for c in cases if c["lang"] == lang) else {}
        splits = {s: flat((DATASETS / lang / f"{s}.txt").read_text("utf-8"))
                  for s in ("train", "valid", "probe")}
        words = {w.lower() for w in WORD.findall(splits["train"])}
        chars = set(splits["train"])
        mine = [c for c in cases if c["lang"] == lang]
        for case in mine:
            if "generalizes" in case:
                problems += skill_not_recall(case, usual, splits["train"], even_skills(mine))
            problems += [f"{name(case)}: related {r!r} is no scenario or record type of {lang}"
                         for r in case.get("related", []) if r not in kinds]
            problems += [f"{name(case)}: the text is in {s}.txt"
                         for s, text in splits.items() if flat(case["text"]) in text]
            # a probe of wordings no record uses (`para_new`) stays unseen
            if case["skill"].endswith("_new"):
                problems += [f"{name(case)}: «{q}» is in {s}.txt" for q, *_ in checks(case) if q
                             for s, text in splits.items() if flat(q) in text]
            phrases = [p for _, _, expect, reject in checks(case) for p in phrases_of(expect) + reject]
            problems += [f"{name(case)}: {p!r} is not a string, quote it" for p in phrases
                         if not isinstance(p, str)]
            problems += [f"{name(case)}: «{q}»: {why}" for q, _, expect, _ in checks(case)
                         if isinstance(expect, dict) and (why := block_problem(expect))]
            answers = [str(phrases_of(expect)[0]) for _, _, expect, _ in checks(case)]
            said = flat(" ".join([case["text"], *(q or "" for q, *_ in checks(case)), *answers]))
            new = {w.lower() for w in case.get("new_words", [])}
            unknown = sorted({w for w in WORD.findall(said) if w.lower() not in words | new})
            if unknown:
                problems.append(f"{name(case)}: words train never shows: {', '.join(unknown)}")
            strange = set(said) - chars - set("".join(case.get("new_words", [])))
            if strange:
                problems.append(f"{name(case)}: characters train never shows: {''.join(sorted(strange))}")
    return problems


def block_problem(block: dict) -> str:
    """What keeps a `block` from grading a reply, or "": a key it does not
    know, an order that is none of ORDERS, a text that does not read as
    its format, or a text that fails itself."""
    if not isinstance(block.get("text"), str) or not block.get("format"):
        return "a block needs a text and a format"
    if set(block) - {"text", "format", "order", "exact"}:
        return f"a block has no {', '.join(sorted(set(block) - {'text', 'format', 'order', 'exact'}))}"
    if not set(block.get("order", [])) <= set(ORDERS):
        return f"a block's order is some of {', '.join(ORDERS)}"
    try:
        structured().read_as(block["format"], block["text"].strip("\n").split("\n"))
    except Exception as e:
        return f"the block does not read as {block['format']}: {e}"
    if not block_passed(f"{FENCE}\n{block['text']}\n{FENCE}", block):
        return "the block's own text fails it"
    return ""


def answer_text(response: str, *, prompt: str | None = None) -> str:
    """Keep the first reply, including wrapped lines, up to the next dialogue turn."""
    # Some models replay the last user turn(s) before writing "< answer".
    # Only skip a prefix that really is the end of the supplied dialogue.
    if prompt and response.lstrip().startswith(">"):
        for reply in re.finditer(r"(?m)^\s*<", response):
            if flat(prompt).endswith(flat(response[:reply.end()])):
                response = response[reply.end():]
                break
    lines = []
    for line in response.splitlines():
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        if lines and line.startswith((">", "<")):
            break
        if line.startswith(">"):
            # A leading Markdown quote is a reply, unless it starts a
            # different dialogue. Never give credit for its assistant turn.
            if re.search(r"(?m)^\s*<", response):
                break
            line = line.lstrip("> ").strip()
        if (len(lines) == 1 and re.fullmatch(r"\**\d+\**", lines[0])
                and re.match(r"\d", line) and re.search(r"[^\d\s.]", line)):
            # Keep a standalone answer separate from a numeric explanation.
            # A wrapped sequence of digits still counts as a single list.
            lines[0] += "."
        if line:
            lines.append(line)
    return " ".join(lines).replace("...", "…")


FENCE = "```"
ORDERS = ("rows", "keys")        # what order a `block` item may say counts


def opens_block(line: str) -> bool:
    """A line that opens a fenced block: three backticks and a language tag
    or nothing, as `nsm.chat.opens_block` reads a record's answer."""
    return line.startswith(FENCE) and "`" not in line[len(FENCE):]


def block_lines(reply: str) -> list[str]:
    """The lines of a reply's first fenced block, inside its fences (to the
    reply's end where it is not closed); the whole reply where it has none."""
    lines = [line.rstrip() for line in reply.strip().split("\n")]
    for k, line in enumerate(lines):
        if opens_block(line.strip()):
            end = next((n for n in range(k + 1, len(lines)) if lines[n].strip() == FENCE), len(lines))
            return lines[k + 1:end]
    return lines


def structured():
    """The validator's readers, `nsm.structured_read`; the repository on
    the path, for `python bench/run.py`."""
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from nsm import structured_read
    return structured_read


def datum(value, keys: bool):
    """A value as data: a word without the spaces around it, a number, a
    yes-no, a list or an object (its keys in order where `keys` counts);
    the type kept, so the number 1 is neither "1" nor true."""
    if isinstance(value, str):
        return "str", value.strip()
    if isinstance(value, list):
        return "list", tuple(datum(v, keys) for v in value)
    if isinstance(value, dict):
        items = tuple((k, datum(v, keys)) for k, v in value.items())
        return "dict", items if keys else tuple(sorted(items))
    return type(value).__name__, value


def same_data(got, want, order: list[str]) -> bool:
    """Whether two `Data` hold the same columns and rows: the columns in
    their order where `keys` counts, else by their names; the rows in
    their order where `rows` counts, else in any."""
    keys = "keys" in order
    at = list(range(len(want.names)))
    if got.names != want.names:
        if keys or sorted(got.names) != sorted(want.names) or len(set(want.names)) < len(want.names):
            return False
        at = [got.names.index(n) for n in want.names]

    def rows(data, at):
        return [datum(r, keys) if not isinstance(r, list) else tuple(datum(r[i], keys) for i in at)
                for r in data.rows]
    mine, theirs = rows(got, at), rows(want, range(len(want.names)))
    return mine == theirs if "rows" in order else sorted(mine, key=repr) == sorted(theirs, key=repr)


def block_passed(reply: str, block: dict) -> bool:
    """The `block` rule: the reply's first fenced block, read as the
    block's `format` by `nsm.structured_read`, holds the data of its
    `text` (`same_data`, with the `order` it says counts); with `exact`,
    its lines are the text's lines, spaces at their ends aside. A reply
    in another format, or one the reader cannot read, fails."""
    lines = block_lines(reply)
    want = block["text"].strip("\n").split("\n")
    if block.get("exact"):
        return lines == [line.rstrip() for line in want]
    sr = structured()
    try:
        got = sr.read_as(block["format"], lines)
    except Exception:                   # whatever the reader meets in a reply: it does not read
        return False
    return same_data(got, sr.read_as(block["format"], want), block.get("order", []))


def graded_reply(reply: str, question: str | None, prompt: str, expect: list | dict,
                 reject: list) -> tuple[str, bool]:
    """The answer kept of a reply, and whether it passes: for a `block`
    item the reply as it is, by the `block` rule; for any other its first
    reply (`answer_text`), by its phrases."""
    if isinstance(expect, dict):
        return reply.strip(), block_passed(reply, expect)
    answer = answer_text(reply, prompt=prompt)
    return answer, passed(answer, expect, reject, question, prompt=prompt)


def ask(prompt: str) -> str:
    """The reply the model writes after the prompt.

    How to sample is the model's setting, not the bench's: temperature,
    max_tokens and stop come from LLM_DEFAULT_ARGS in .env, since not
    every API takes them. A reply that opens a fenced block, which the
    stop at "\\n" ends at the fence, is asked again with no stop and
    BLOCK_TOKENS new tokens, and runs to its closing fence (`reply_of`).
    The reply is graded by `graded_reply`.
    """
    import microcore as mc
    reply = str(mc.llm(prompt))
    if opens_block(reply.split("\n")[0].strip()) and reply_of(reply) == reply:      # a block not closed
        reply = reply_of(str(mc.llm(prompt, max_tokens=BLOCK_TOKENS, stop=None)))
    return reply


BLOCK_TOKENS = 400       # new tokens for a reply that opens a fenced block


def reply_of(text: str) -> str:
    """A reply cut where its answer ends, as `nsm.chat.reply_of` cuts one:
    at its first line break, or, for a first line that opens a fenced
    block, after the line that closes it; all of it where none does."""
    lines = text.split("\n")
    if not opens_block(lines[0].strip()):
        return lines[0]
    for k in range(1, len(lines)):
        if lines[k].strip() == FENCE:
            return "\n".join(lines[:k + 1])
    return text


YES, NO = {"yes", "sí", "tak", "так", "ja", "oui"}, {"no", "nie", "ні", "nein", "non"}
GENERALIZES = ("transfer", "twist", "beyond", "compose")


def form(question: str) -> str:
    """A question with its names and numbers left out: «Where is N's 9th cup?»."""
    return " ".join("N" if n and w[:1].isupper() else "9" if any(c.isdigit() for c in w) else w.casefold()
                    for n, w in enumerate(question.split()))


def usual_answers(train: str) -> dict[str, Counter]:
    """What train answers each form of question, from its `> …` and `< …` turns."""
    answers: dict[str, Counter] = {}
    lines = train.splitlines()
    for asked, said in zip(lines, lines[1:]):
        if asked.startswith("> ") and said.startswith("< "):
            answers.setdefault(form(asked[2:]), Counter())[said[2:].strip()] += 1
    return answers


def polar(expect: list | dict) -> bool | None:
    """Whether a yes/no question wants yes; None for any other."""
    said = {e.casefold() for e in expect} if isinstance(expect, list) else set()
    return bool(said & YES) if said & (YES | NO) else None


def even_skills(cases: list[dict]) -> set[str]:
    """The skills whose cases of one yes/no question each, among `cases`,
    want yes as often as no: a repair case asks of one input whether it
    is valid, and its skill holds as many valid inputs as broken ones."""
    wants: dict[str, Counter] = {}
    for case in cases:
        said = [p for _, _, expect, _ in checks(case) if (p := polar(expect)) is not None]
        if len(said) == 1:
            wants.setdefault(case["skill"], Counter())[said[0]] += 1
    return {skill for skill, n in wants.items() if n[True] == n[False]}


def skill_not_recall(case: dict, usual: dict[str, Counter], train: str,
                     even: set[str] = frozenset()) -> list[str]:
    """A case that says what it generalizes must be passed by reading its text,
    not by what train usually answers: its yes/no questions take both
    answers (or it asks one, and its skill is in `even`), and a question
    that the usual answer to its form would pass, or whose question and
    answer train holds as they are, has another of the same form in the
    case that the usual answer fails."""
    problems = [f"{name(case)}: {key} is missing" for key in ("subskill", "form", "novelty")
                if not case.get(key)]
    if case["generalizes"] not in GENERALIZES:
        problems.append(f"{name(case)}: generalizes is one of {', '.join(GENERALIZES)}")
    if case.get("form") not in (None, "seen", "new"):
        problems.append(f"{name(case)}: form is seen or new")
    asked = [(q, expect, reject) for q, _, expect, reject in checks(case) if q]
    said = [p for _, expect, _ in asked if (p := polar(expect)) is not None]
    if len(set(said)) == 1 and not (len(said) == 1 and case["skill"] in even):
        problems.append(f"{name(case)}: its yes/no questions all want «{'yes' if said[0] else 'no'}»")
    for q, expect, reject in asked:
        if isinstance(expect, dict) or polar(expect) is not None or form(q) not in usual:
            continue
        top, k = usual[form(q)].most_common(1)[0]
        n = sum(usual[form(q)].values())
        recalled = flat(f"> {q}\n< {expect[0]}") in train
        if passed(top, expect, reject, q) and (recalled or n >= 5 and 2 * k >= n) and not any(
                form(other) == form(q) and not passed(top, e, r, other)
                for other, e, r in asked if other != q):
            why = "train holds it with this answer" if recalled else f"{k} of {n} train answers"
            problems.append(f"{name(case)}: «{q}» passes with «{top}» ({why}); "
                            "ask another of its form that this answer fails, or change it")
    return problems


def run(cases: list[dict], log: bool = False) -> list[dict]:
    """Ask every question; `log` has microcore print each request and the
    whole response, before the answer is limited to one turn."""
    import microcore as mc
    # No embedding database: the bench stores nothing, and microcore would
    # otherwise import chromadb wherever it is installed.
    mc.configure(DOT_ENV_FILE=HERE / ".env", USE_LOGGING=log, EMBEDDING_DB_TYPE="")
    total = sum(len(checks(case)) for case in cases)
    results = []
    for case in cases:
        for question, prompt, expect, reject in checks(case):
            answer, ok = graded_reply(ask(prompt), question, prompt, expect, reject)
            results.append(dict(bench_version=VERSION, text=case["text"].strip(),
                                id=name(case), skill=case["skill"], lang=case["lang"],
                                **({"generalizes": case["generalizes"]} if "generalizes" in case else {}),
                                question=question, answer=answer, passed=ok))
            if isinstance(expect, dict):
                wanted = "" if ok else mc.ui.yellow(f"  expect: {flat(expect['text'])}")
                shown = flat(answer)
            else:
                wanted = "" if ok else mc.ui.yellow(f"  expect: {' | '.join(expect)}")
                shown = marked(answer, expect, reject, question, prompt=prompt)
            print(f"{len(results):>{len(str(total))}}/{total}  {mc.ui.green('pass') if ok else mc.ui.red('FAIL')}  "
                  f"{name(case)}  {question or '(continues the text)'}  → {shown}{wanted}",
                  flush=True)
    return results


def summary(results: list[dict]) -> None:
    """The score by skill, by language and, for the cases that say what
    they generalize, by that: transfer, twist, beyond, compose."""
    for key in ("skill", "lang", "generalizes"):
        total = Counter(r[key] for r in results if key in r)
        if not total:
            continue
        print(f"\nby {key}:")
        good = Counter(r[key] for r in results if r["passed"] and key in r)
        for value in sorted(total):
            print(f"  {value:<10} {good[value]}/{total[value]}")
    good = sum(r["passed"] for r in results)
    print(f"\ntotal: {good}/{len(results)} ({good / len(results):.0%})")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--lang", help="only the cases of this language (en, uk, ...)")
    parser.add_argument("--check", action="store_true",
                        help="check the cases against datasets/ instead of asking a model")
    parser.add_argument("--out", type=Path, help="write every answer to this JSON-lines file")
    parser.add_argument("--log", action="store_true",
                        help="print every request and the whole response (microcore's logging)")
    args = parser.parse_args()

    print(f"Benchmark v{VERSION}")
    cases = load_cases(args.lang)
    if args.check:
        problems = check(cases)
        print("\n".join(problems) or f"{len(cases)} cases: no problems")
        sys.exit(1 if problems else 0)

    results = run(cases, log=args.log)
    summary(results)
    if args.out:
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), "utf-8")


if __name__ == "__main__":
    main()
