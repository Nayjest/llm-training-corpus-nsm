"""Talk to a trained model as a chat: in a loop, or from Python.

    python -m training.chat <run>                    # load once, then a conversation per line
    python -m training.chat <run> --hub              # weights from the Hub
    python -m training.chat <run> --system "Answer only from the text."
    python -m training.chat <run> --temperature 0.7
    python -m training.chat <run> --fresh          # every message a new conversation

    you › Kate had a cat. She gave it to Tom. Who has the cat?
    model › Tom.

In the loop, each line is one user turn ("\\n" in a line is a line break);
give a text and its first question together, as in a record. The loop
keeps the conversation's messages and sends them whole each turn, until
the context fills: then it drops the oldest question and answer after
the system turn and the first user turn, and says so on stderr.

    /new        a new conversation (the system turn is kept)
    /system <text>   set the system turn; /system alone removes it
    /history    the conversation as the model reads it, special tokens included
    /retry      ask for the last turn again
    /undo       take back the last question and its answer
    /temp <t>   temperature; 0 is greedy
    /save <file>   the conversation as JSON messages
    /help  /quit

From Python:

    from training.chat import Model
    m = Model.load("<run>")
    messages = [{"role": "user", "content": "Kate had a cat. She gave it to Tom.\\nWho has the cat?"}]
    reply = m.chat(messages)                    # "Tom."
    messages += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": "Who had it first?"}]
    m.chat(messages, stream=print)

`chat` does not change `messages`; the caller appends the reply it
returns. It raises ValueError where the first turn alone does not fit
the context.

How the messages reach the model depends on the run. A tokenizer with a
`chat_template` renders them with `apply_chat_template`, and the reply
ends at `<|end|>`. Every run so far has none, so the messages are
rendered as a record of the corpus (a system turn becomes plain lines
at the top, the first user turn becomes the text, later turns become
`> ` lines and replies `< ` lines; see `nsm.chat`), and the loop says
which layout it uses when it starts. For writing a text on, or one-off
questions, `training.ask` stays as it was.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from nsm.chat import corpus_of, prompt_of
from training.common import END, write_json

CONTEXT = 512                     # as at training (training.ask.CONTEXT)
Messages = list[dict[str, str]]

HELP = """/new        a new conversation (the system turn is kept)
/system <text>   set the system turn; /system alone removes it
/history    the conversation as the model reads it, special tokens included
/retry      ask for the last turn again
/undo       take back the last question and its answer
/temp <t>   temperature; 0 is greedy
/save <file>   the conversation as JSON messages
/help  /quit"""


def trim(messages: Messages, size_of: Callable[[Messages], int],
         budget: int) -> tuple[Messages, int]:
    """`messages` with its oldest exchanges dropped until `size_of` fits
    `budget`: the system turn and the first user turn (which holds the
    text) are never dropped. Returns the kept messages and the count
    dropped; what still does not fit is the caller's to report."""
    kept = list(messages)
    at = 1 if kept and kept[0]["role"] == "system" else 0
    dropped = 0
    while size_of(kept) > budget:
        pair = next((i for i in range(at + 1, len(kept) - 1)
                     if kept[i]["role"] == "user"
                     and kept[i + 1]["role"] == "assistant"), None)
        if pair is None:
            break
        del kept[pair:pair + 2]
        dropped += 1
    return kept, dropped


@dataclass
class Model:
    """A trained model that answers a conversation, in either layout."""
    model: object                 # a training.ask.Model
    tok: object

    @classmethod
    def load(cls, run: str, weights: str = "final", hub: bool = False,
             device: str | None = None) -> "Model":
        from training.ask import Model as AskModel
        ask = AskModel.load(run, weights, hub, device)
        return cls(ask, ask.tok)

    @property
    def last(self) -> dict:
        return self.model.last

    @property
    def has_template(self) -> bool:
        """The tokenizer carries a `chat_template`, as a chat run's does."""
        return bool(getattr(self.tok, "chat_template", None))

    def prompt(self, messages: Messages) -> str:
        """The prompt that asks for the reply to the last user turn."""
        fallback = prompt_of(messages)         # the same checks in both layouts
        if self.has_template:
            return self.tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
        return fallback

    def render(self, messages: Messages) -> str:
        """The conversation as the model reads it, with no reply asked for."""
        if self.has_template:
            return self.tok.apply_chat_template(messages, tokenize=False)
        return corpus_of(messages)

    def size(self, messages: Messages) -> int:
        return len(self.tok.encode(self.prompt(messages), add_special_tokens=False))

    def chat(self, messages: Messages, stream: Callable[[str], object] | None = None,
             temperature: float = 0.0, max_new: int = 100) -> str:
        """The model's reply to the last user turn of `messages`."""
        if max_new < 1:
            raise ValueError("max_new must be at least 1")
        messages = [dict(m) for m in messages]
        budget = CONTEXT - max_new - 1         # generation prepends <|endoftext|>
        if self.size(messages) > budget:
            messages, dropped = trim(messages, self.size, budget)
            if dropped:
                print(f"warning: dropped {dropped} oldest exchange(s) to fit "
                      f"the {CONTEXT} tokens", file=sys.stderr)
            if self.size(messages) > budget:
                raise ValueError(
                    f"the text alone is {self.size(messages)} tokens of the "
                    f"{CONTEXT} the model saw; it is too long for the model")
        started = False

        def piece(s: str) -> None:            # the format's leading space is not the reply's
            nonlocal started
            if not started:
                s = s.lstrip()
                if not s:
                    return
                started = True
            stream(s)

        said = self.model.generate(
            self.prompt(messages), stop=END if self.has_template else "\n",
            max_new=max_new, temperature=temperature,
            stream=piece if stream else None)
        return said.strip()


# ------------------------------------------------------------------ the loop

def loop(m: Model, temperature: float = 0.0, max_new: int = 100,
         system: str | None = None, fresh: bool = False) -> None:
    from training.ask import Colours, colours_on
    c = Colours(colours_on())
    try:
        import importlib
        importlib.import_module("readline")      # history and editing, where Python has it
    except ImportError:
        pass
    messages: Messages = ([{"role": "system", "content": system}] if system else [])
    layout = ("the chat template" if m.has_template
              else "the corpus format (> / <): this run has no chat_template")

    def say(s: str) -> None:
        print(f"{c.model}{s}{c.reset}", end="", flush=True)

    def stats() -> None:
        t = m.last
        print(f"{c.dim}  ({t['tokens']} tokens, {t['tokens'] / max(t['seconds'], 1e-9):.0f}/s){c.reset}")

    def answer_last() -> bool:
        """Ask for the reply to the last user turn; False where the model
        wrote nothing, leaving the conversation ending with that turn."""
        print(f"{c.mark}model ›{c.reset} ", end="", flush=True)
        reply = m.chat(messages, stream=say, temperature=temperature, max_new=max_new)
        stats()
        if not reply:
            print(f"{c.dim}(the model wrote nothing){c.reset}")
            return False
        messages.append({"role": "assistant", "content": reply})
        return True

    print(f"{c.dim}layout: {layout}. Give a text and its first question together. "
          f"/help for more; Ctrl+C or Ctrl+Z, Enter to end.{c.reset}")
    if fresh:
        print(f"{c.dim}fresh: every message starts a new conversation "
              f"(the system turn, if any, is kept).{c.reset}")
    while True:
        try:
            line = input(f"{c.bold}{c.user}you ›{c.reset} {c.user}")
        except (EOFError, KeyboardInterrupt):
            print(c.reset)
            return
        finally:
            print(c.reset, end="", flush=True)
        line = line.replace("\\n", "\n").strip()
        if not line:
            continue
        if line.startswith("/"):
            command, _, value = line.partition(" ")
            value = value.strip()
            if command in ("/quit", "/exit"):
                return
            if command == "/new":
                messages = messages[:1] if messages and messages[0]["role"] == "system" else []
                print(f"{c.dim}(a new conversation){c.reset}")
            elif command == "/system":
                first = messages[:1] if messages and messages[0]["role"] == "system" else []
                rest = messages[len(first):]
                messages = ([{"role": "system", "content": value}] if value else []) + rest
                print(f"{c.dim}" + (f"system: {value}" if value else "no system turn") + c.reset)
            elif command == "/history":
                print(f"{c.dim}" + (m.render(messages) if messages else "(no conversation)") + c.reset)
            elif command == "/retry":
                if messages and messages[-1]["role"] == "assistant":
                    old = messages.pop()
                    try:
                        if not answer_last():
                            messages.append(old)
                    except ValueError as error:
                        messages.append(old)
                        print(f"{c.dim}{error}{c.reset}")
                else:
                    print(f"{c.dim}nothing to retry{c.reset}")
            elif command == "/undo":
                if messages and messages[-1]["role"] == "assistant":
                    messages.pop()
                if messages and messages[-1]["role"] == "user":
                    messages.pop()
                    print(f"{c.dim}(took back the last exchange){c.reset}")
                else:
                    print(f"{c.dim}nothing to undo{c.reset}")
            elif command == "/temp":
                try:
                    temperature = float(value)
                    print(f"{c.dim}temperature {temperature}{' (greedy)' * (temperature == 0)}{c.reset}")
                except ValueError:
                    print(f"{c.dim}/temp takes a number, 0 for greedy{c.reset}")
            elif command == "/save":
                if value:
                    write_json(Path(value), messages)
                    print(f"{c.dim}saved {len(messages)} messages → {value}{c.reset}")
                else:
                    print(f"{c.dim}/save takes a file{c.reset}")
            elif command == "/help":
                print(f"{c.dim}{HELP}{c.reset}")
            else:
                print(f"{c.dim}unknown command; /help lists them{c.reset}")
            continue
        if fresh:                    # each message is the first of a new conversation
            messages = messages[:1] if messages and messages[0]["role"] == "system" else []
        messages.append({"role": "user", "content": line})
        try:
            if not answer_last():
                messages.pop()                 # no reply: the turn did not happen
        except ValueError as error:
            messages.pop()
            print(f"{c.dim}{error}{c.reset}")


def main() -> None:
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure") and (stream is sys.stdout or not stream.isatty()):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a run's folder name, e.g. 2026-12-10_qwen3-s_d0.1.0_s0")
    ap.add_argument("--weights", default="final", choices=("final", "best"))
    ap.add_argument("--hub", action="store_true", help="load from the Hub instead of training/checkpoints")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--system", help="an opening system turn")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 (the default) is greedy")
    ap.add_argument("--max-new", type=int, default=100, help="the most tokens the model writes on")
    ap.add_argument("--fresh", action="store_true",
                    help="every message starts a new conversation (the system turn is kept)")
    a = ap.parse_args()
    if not 1 <= a.max_new < CONTEXT:
        ap.error(f"--max-new must be between 1 and {CONTEXT}")
    m = Model.load(a.run, a.weights, a.hub, "cpu" if a.cpu else None)
    loop(m, a.temperature, a.max_new, a.system, fresh=a.fresh)


if __name__ == "__main__":
    main()
