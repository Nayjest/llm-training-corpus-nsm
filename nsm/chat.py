"""A record as chat messages, and back: the corpus stays template-free.

    python -m nsm.chat --lang uk                     # datasets/uk/records.yaml as JSONL, to stdout
    python -m nsm.chat --lang en --out nsm/out/chat-en.jsonl
    python -m nsm.chat --lang uk --limit 3           # the first few records

One JSON object per record: {"type", "split", "layer", "messages"}, plus
"word" where the record has one. `messages` is a list of
{"role": "user"|"assistant", "content": str} in the shape `transformers`
takes, or null for a record with no answer (the `defrule` records that are
a definition and a case with no conclusion asked).

The split is the corpus's own format read as roles: each `< ` line is an
assistant turn, and each maximal run of the other lines is a user turn,
with the `> ` taken off the lines that had one. A text before its first
question, a question before its text, and two instructions in a row
(`newword`) are all one user turn, as they are one run in the record.

An answer of several lines is a fenced block that opens on its `< ` line
and runs through the next line that is exactly ```` ``` ````:

    > Write this table as CSV.
    < ```csv
    name,age
    Kate,34
    ```

The block is one assistant turn, fence and all, with the `< ` taken off
(`answer_end`). No line inside it starts with `> ` or `< `, and a reply
of one line that opens a fence is read the same way (`reply_of`).

`corpus_of` renders messages back to a record's text, for the models that
read only `>`/`<`: a system turn becomes plain lines at the top, the
first user turn keeps its lines plain except its last, which takes the
`> `, each later user turn takes `> ` on its first line, and each
assistant turn `< ` on its first. The placement of `>` inside the first
user turn cannot be recovered from messages alone — a run may open with
its question (the question-first forms) or close with it (a text, then
its question), and the messages are the same either way — so this
renderer puts it on the last line. What is guaranteed, and tested, is
that the contents survive unchanged: splitting the rendered text gives
the same messages back, and every assistant turn is exactly a `< ` line
of the record it came from, or a block from its `< ` line through its
closing fence. `datasets/` itself is not changed by this
module: publishing `chat.jsonl` is a release of its own.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Collection
from functools import cache
from pathlib import Path

from nsm.core import yamlio

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
LANGS = tuple(sorted(p.name for p in (ROOT / "nsm" / "langs").iterdir() if p.is_dir()))
ROLES = ("system", "user", "assistant")
FENCE = "```"

Message = dict[str, str]


def messages_of(text: str, system_lines: Collection[str] = ()) -> list[Message] | None:
    """A record's text as messages, or None where it holds no answer.

    A first line that is one of `system_lines` (a language's rule and
    instruction wordings, as `system_lines_for` collects them) becomes a
    system turn: it is the one line of a record that is not text, a
    question or an answer."""
    lines = text.rstrip("\n").split("\n")
    messages: list[Message] = []
    if lines and lines[0] in system_lines:
        messages.append({"role": "system", "content": lines[0]})
        lines = lines[1:]
    messages += _turns(lines)
    if not any(m["role"] == "assistant" for m in messages):
        return None
    return messages


def opens_block(line: str) -> bool:
    """A line that opens a fenced block: three backticks and a language tag
    or nothing (```` ```csv ````, ```` ``` ````), no backtick after them."""
    return line.startswith(FENCE) and "`" not in line[len(FENCE):]


def answer_end(lines: list[str], n: int) -> int:
    """The line after the answer that `lines[n]`, a `< ` line, opens: the
    next one, or, for a line that opens a fenced block, the one after its
    closing fence."""
    if not opens_block(lines[n][2:]):
        return n + 1
    for k in range(n + 1, len(lines)):
        if lines[k] == FENCE:
            return k + 1
        if lines[k].startswith(("> ", "< ")):
            raise ValueError(f"a line inside an answer's block starts with '> ' or '< ': {lines[k]!r}")
    raise ValueError(f"an answer's block is not closed: {lines[n]!r}")


def answer_spans(lines: list[str]) -> list[tuple[int, int]]:
    """(first line, line after the last) of each answer of a record's lines:
    a `< ` line, or a fenced block from its `< ` line through its closing
    fence (`answer_end`)."""
    spans, n = [], 0
    while n < len(lines):
        if lines[n].startswith("< "):
            end = answer_end(lines, n)
            spans.append((n, end))
            n = end
        else:
            n += 1
    return spans


def reply_of(text: str) -> str:
    """A model's continuation cut where its answer ends: at its first line
    break, or, for a first line that opens a fenced block (the space after
    a `<` aside), after the line that closes it; all of it where no line
    closes it."""
    lines = text.split("\n")
    if not opens_block(lines[0].lstrip(" ")):
        return lines[0]
    for k in range(1, len(lines)):
        if lines[k] == FENCE:
            return "\n".join(lines[:k + 1])
    return text


def _turns(lines: list[str]) -> list[Message]:
    """Lines of the corpus format as turns: each answer (`answer_spans`) an
    assistant turn, each maximal run of the other lines a user turn."""
    messages: list[Message] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            messages.append({"role": "user", "content": "\n".join(run)})
            run.clear()

    n = 0
    while n < len(lines):
        line = lines[n]
        if line.startswith("< "):
            flush()
            if not messages or messages[-1]["role"] != "user":
                raise ValueError(f"an answer with no question before it: {line!r}")
            end = answer_end(lines, n)
            messages.append({"role": "assistant", "content": "\n".join([line[2:], *lines[n + 1:end]])})
            n = end
        else:
            run.append(line[2:] if line.startswith("> ") else line)
            n += 1
    flush()
    return messages


def _checked(messages: list[Message]) -> list[Message]:
    if not messages:
        raise ValueError("no messages")
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {i}: not a dict of role and content")
        role, content = message.get("role"), message.get("content")
        if role not in ROLES:
            raise ValueError(f"message {i}: role must be one of {ROLES}, not {role!r}")
        if role == "system" and i:
            raise ValueError("a system turn comes first, and there is one of it")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"message {i}: empty content")
    # After an optional system turn, user and assistant turns alternate,
    # starting with user: the shape a record has, and the only shape the
    # corpus format renders back unchanged.
    roles = [m["role"] for m in messages]
    if roles[0] == "system":
        roles = roles[1:]
    if not roles or roles[0] != "user" or any(
            a == b for a, b in zip(roles, roles[1:])):
        raise ValueError("a conversation alternates user and assistant turns, "
                         "starting with a user turn")
    return messages


def _render(messages: list[Message]) -> list[str]:
    _checked(messages)
    lines: list[str] = []

    def plain(content: list[str]) -> list[str]:
        # A line the corpus format leaves unmarked must not look marked,
        # or splitting the result back would read it as another turn.
        for line in content:
            if line.startswith(("> ", "< ")):
                raise ValueError(f"a line of content starts with '> ' or '< ': {line!r}")
        return content

    def block(content: list[str]) -> list[str]:
        # An answer's lines after its first: none, or the rest of a fenced
        # block that the first opens, through its closing fence.
        if not opens_block(content[0]):
            if len(content) > 1:
                raise ValueError("an answer of several lines is a fenced block: "
                                 f"its first line opens a fence, not {content[0]!r}")
            return []
        if len(content) < 2 or content[-1] != FENCE or FENCE in content[1:-1]:
            raise ValueError(f"an answer's block ends with its one closing fence: {content!r}")
        return plain(content[1:])

    seen_user = False
    for message in messages:
        content = message["content"].split("\n")
        if message["role"] == "system":
            lines += plain(content)
        elif message["role"] == "user":
            if seen_user:
                lines += [f"> {content[0]}", *plain(content[1:])]
            else:                      # the first turn: `>` on its last line
                lines += [*plain(content[:-1]), f"> {content[-1]}"]
                seen_user = True
        else:
            lines += [f"< {content[0]}", *block(content)]
    return lines


def corpus_of(messages: list[Message]) -> str:
    """Messages as a record's text, in the corpus's own `>`/`<` format."""
    return "\n".join(_render(messages))


def check_prompt(messages: list[Message]) -> None:
    """The checks a conversation to be answered passes in any layout: the
    roles in their order, no empty turn, and a user turn last. The
    corpus format checks more as it renders (no line of a turn may look
    like another turn); the chat template needs no more."""
    _checked(messages)
    if messages[-1]["role"] != "user":
        raise ValueError("a prompt ends with a user turn, to be answered")


def prompt_of(messages: list[Message]) -> str:
    """Messages as the prompt a `>`/`<` model reads to answer the last turn:
    the record so far, ending at the `<` its answer follows."""
    check_prompt(messages)
    return corpus_of(messages) + "\n<"


def messages_of_prompt(prompt: str) -> list[Message]:
    """A `>`/`<` prompt as the conversation it asks to answer, split as
    `messages_of` splits a record: the open `<` at its end left off, the
    turns before it, a user turn last. The inverse of `prompt_of`."""
    lines = prompt.rstrip("\n").split("\n")
    if lines[-1] == "<":
        lines = lines[:-1]
    messages = _turns(lines)
    check_prompt(messages)
    return messages


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


@cache
def system_lines_for(lang_code: str) -> frozenset[str]:
    """The lines of a language that open a record as a system turn: the
    `logic` and `relation` rules, the `chat` wordings and the `form`
    instructions, as the records say them (filled)."""
    from nsm.core.realize import Language
    lang = Language.load(lang_code)
    said = _strings(lang.logic.get("rule")) + _strings(lang.relation.get("rule"))
    for section in ("chat", "form"):
        said += _strings(getattr(lang, section, {}))
    return frozenset(lang.fill(s) for s in said if s)


def export(lang: str, limit: int = 0) -> list[dict]:
    """One record of `datasets/<lang>/` as one JSON-ready dict."""
    if limit < 0:
        raise ValueError("limit must not be negative (0 is all of them)")
    rows = yamlio.loads((DATASETS / lang / "records.yaml").read_text(encoding="utf-8"))
    out = []
    for row in rows[:limit] if limit else rows:
        item = {"type": row["type"], "split": row["split"], "layer": row["layer"]}
        if "word" in row:
            item["word"] = row["word"]
        item["messages"] = messages_of(row["text"], system_lines_for(lang))
        out.append(item)
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="uk", choices=LANGS)
    ap.add_argument("--out", help="write the JSONL here instead of to stdout")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N records (0, the default, is all of them)")
    a = ap.parse_args()
    if a.limit < 0:
        ap.error("--limit must not be negative")
    rows = export(a.lang, a.limit)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"{len(rows)} records → {a.out}")
    else:
        sys.stdout.write(text)
        print(f"{len(rows)} records", file=sys.stderr)


if __name__ == "__main__":
    main()
