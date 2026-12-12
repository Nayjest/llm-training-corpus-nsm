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
of the record it came from. `datasets/` itself is not changed by this
module: publishing `chat.jsonl` is a release of its own.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nsm.core import yamlio

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
LANGS = ("en", "es", "pl", "uk")
ROLES = ("system", "user", "assistant")

Message = dict[str, str]


def messages_of(text: str) -> list[Message] | None:
    """A record's text as messages, or None where it holds no answer."""
    messages: list[Message] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            messages.append({"role": "user", "content": "\n".join(run)})
            run.clear()

    for line in text.rstrip("\n").split("\n"):
        if line.startswith("< "):
            flush()
            if not messages or messages[-1]["role"] != "user":
                raise ValueError(f"an answer with no question before it: {line!r}")
            messages.append({"role": "assistant", "content": line[2:]})
        else:
            run.append(line[2:] if line.startswith("> ") else line)
    flush()
    if not any(m["role"] == "assistant" for m in messages):
        return None
    return messages


def _checked(messages: list[Message]) -> list[Message]:
    if not messages:
        raise ValueError("no messages")
    for i, message in enumerate(messages):
        role, content = message.get("role"), message.get("content")
        if role not in ROLES:
            raise ValueError(f"message {i}: role must be one of {ROLES}, not {role!r}")
        if role == "system" and i:
            raise ValueError("a system turn comes first, and there is one of it")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"message {i}: empty content")
    if messages[0]["role"] == "assistant" or (
            len(messages) > 1 and messages[0]["role"] == "system"
            and messages[1]["role"] == "assistant"):
        raise ValueError("a conversation starts with a user turn")
    return messages


def _render(messages: list[Message]) -> list[str]:
    _checked(messages)
    lines: list[str] = []
    seen_user = False
    for message in messages:
        content = message["content"].split("\n")
        if message["role"] == "system":
            lines += content
        elif message["role"] == "user":
            if seen_user:
                lines += [f"> {content[0]}", *content[1:]]
            else:                      # the first turn: `>` on its last line
                lines += [*content[:-1], f"> {content[-1]}"]
                seen_user = True
        else:
            lines += [f"< {content[0]}", *content[1:]]
    return lines


def corpus_of(messages: list[Message]) -> str:
    """Messages as a record's text, in the corpus's own `>`/`<` format."""
    return "\n".join(_render(messages))


def prompt_of(messages: list[Message]) -> str:
    """Messages as the prompt a `>`/`<` model reads to answer the last turn:
    the record so far, ending at the `<` its answer follows."""
    _checked(messages)
    if messages[-1]["role"] != "user":
        raise ValueError("a prompt ends with a user turn, to be answered")
    return corpus_of(messages) + "\n<"


def export(lang: str, limit: int = 0) -> list[dict]:
    """One record of `datasets/<lang>/` as one JSON-ready dict."""
    rows = yamlio.loads((DATASETS / lang / "records.yaml").read_text(encoding="utf-8"))
    out = []
    for row in rows[:limit] if limit else rows:
        item = {"type": row["type"], "split": row["split"], "layer": row["layer"]}
        if "word" in row:
            item["word"] = row["word"]
        item["messages"] = messages_of(row["text"])
        out.append(item)
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="uk", choices=LANGS)
    ap.add_argument("--out", help="write the JSONL here instead of to stdout")
    ap.add_argument("--limit", type=int, default=0, help="only the first N records")
    a = ap.parse_args()
    rows = export(a.lang, a.limit)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"{len(rows)} records → {a.out}")
    else:
        sys.stdout.write(text)
        print(f"{len(rows)} records", file=sys.stderr)


if __name__ == "__main__":
    main()
