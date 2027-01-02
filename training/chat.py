"""Talk to a trained model as a chat: in a loop, or from Python.

    python -m training.chat <run>                    # load once, then a conversation per line
    python -m training.chat <run> --hub              # weights from the Hub
    python -m training.chat <run> --system "Answer only from the text."
    python -m training.chat <run> --temperature 0.7
    python -m training.chat <run> --fresh            # every message a new conversation
    python -m training.chat <run> --layout corpus    # the layout, instead of the run's own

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

How the messages reach the model depends on what the run was trained
on, as its `run.json` says. A run that read records in the chat layout
(`chat` among its `layouts`, or a chat phase) gets them rendered with
the tokenizer's `chat_template`, and the reply ends at `<|end|>`. Any
other run gets them as a record of the corpus (a system turn becomes
plain lines at the top, the first user turn becomes the text, later
turns become `> ` lines and replies `< ` lines; see `nsm.chat`), even
where its tokenizer carries the template: a tokenizer made for the
template has its tokens, but a model that never read them answers a
template prompt with a story of its own. `--layout` overrides the
choice, and the loop says which layout it uses when it starts. For
writing a text on, or one-off questions, `training.ask` stays as it was.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from nsm.chat import check_prompt, corpus_of, prompt_of
from training.common import END, RUNS, read_json, write_json

CONTEXT = 512                     # as at training (training.ask.CONTEXT), unless the model says more
LAYOUTS = ("chat", "corpus")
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


def trained_layout(info: dict, weights: str = "final") -> str:
    """The layout a run's weights answer in, from its `run.json`: `chat`
    where they read chat layouts, contrast chats in main training or,
    for `final` alone, a chat phase. Historical text runs use `corpus`."""
    dataset = info.get("dataset") or {}
    layouts = dataset.get("layouts") or {}
    windows = (dataset.get("contrast") or {}).get("windows", [])
    if weights == "best":
        windows = windows[:info.get("best_epoch", 0)]
    families = any(w["records"] and w["phase"] != "chat" for w in windows)
    phase = weights == "final" and info.get("chat_steps", 0) > 0
    return "chat" if layouts.get("chat", 0) > 0 or families or phase else "corpus"


def run_info(run: str, hub: bool = False) -> dict | None:
    """A run's `run.json`: from training/runs, else, with `hub`, from the
    Hub folder beside its weights; None where neither has it."""
    path = RUNS / run / "run.json"
    if path.exists():
        return read_json(path)
    if hub:
        from huggingface_hub import hf_hub_download
        from training.ask import HUB
        try:
            return read_json(Path(hf_hub_download(HUB, f"{run}/run.json")))
        except Exception:                # no such file there: the caller decides
            return None
    return None


@dataclass
class Model:
    """A trained model that answers a conversation, in either layout."""
    model: object                 # a training.ask.Model
    tok: object
    layout: str | None = None     # "chat" or "corpus"; None: the tokenizer decides

    @classmethod
    def load(cls, run: str, weights: str = "final", hub: bool = False,
             device: str | None = None, layout: str | None = None) -> "Model":
        """`layout` overrides what the run's `run.json` says it was
        trained on; a run with no `run.json` is read as `corpus`."""
        from training.ask import Model as AskModel
        if layout is not None and layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
        ask = AskModel.load(run, weights, hub, device)    # with hub, also reads the token
        if layout is None:
            info = run_info(run, hub)
            layout = trained_layout(info, weights) if info else "corpus"
        if layout == "chat" and not getattr(ask.tok, "chat_template", None):
            raise ValueError(f"{run}'s tokenizer has no chat_template to answer in")
        return cls(ask, ask.tok, layout)

    @property
    def last(self) -> dict:
        return self.model.last

    @property
    def context(self) -> int:
        """The tokens the model saw at once: its longest training row (the config's
        `max_position_embeddings`, longer with `[books] context`), else 512."""
        config = getattr(getattr(self.model, "model", None), "config", None)
        return int(getattr(config, "max_position_embeddings", None) or CONTEXT)

    @property
    def has_template(self) -> bool:
        """The messages go to the model in the chat template: the run was
        trained in it (`layout`), and its tokenizer carries it."""
        carried = bool(getattr(self.tok, "chat_template", None))
        return carried if self.layout is None else carried and self.layout == "chat"

    def prompt(self, messages: Messages) -> str:
        """The prompt that asks for the reply to the last user turn. The
        template takes any text in a turn; the corpus format turns away a
        line that would read as another turn (`nsm.chat.prompt_of`)."""
        if self.has_template:
            check_prompt(messages)
            return self.tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
        return prompt_of(messages)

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
        budget = self.context - max_new - 1    # generation prepends <|endoftext|>
        if self.size(messages) > budget:
            messages, dropped = trim(messages, self.size, budget)
            if dropped:
                print(f"warning: dropped {dropped} oldest exchange(s) to fit "
                      f"the {self.context} tokens", file=sys.stderr)
            if self.size(messages) > budget:
                raise ValueError(
                    f"the text alone is {self.size(messages)} tokens of the "
                    f"{self.context} the model saw; it is too long for the model")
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
    from training.terminal import Colours, colours_on, line_editing, prompt
    c = Colours(colours_on())
    editing = line_editing()
    messages: Messages = ([{"role": "system", "content": system}] if system else [])
    layout = ("the chat template" if m.has_template
              else "the corpus format (> / <): this run was not trained in the chat template")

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

    fresh_note = ("; every message starts a new conversation"
                  + (" (the system turn is kept)" if system else "")) if fresh else ""
    print(f"{c.dim}Asked in {layout}{fresh_note}.\n"
          f"The model answers questions about a short text of the corpus's kind: give the\n"
          f"text and its question in one message, e.g.\n"
          f"  Kate had a cat. She gave it to Tom. Who has the cat?\n"
          f"/help for commands; /quit or Ctrl+C to end.{c.reset}")
    while True:
        try:
            line = input(prompt(f"{c.bold}{c.user}you ›{c.reset} {c.user}", editing))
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
    ap.add_argument("--layout", choices=LAYOUTS,
                    help="how the messages reach the model, instead of what run.json says it was trained on")
    a = ap.parse_args()
    if a.max_new < 1:
        ap.error("--max-new must be at least 1")
    from training.terminal import quiet_loading
    quiet_loading()
    try:
        m = Model.load(a.run, a.weights, a.hub, "cpu" if a.cpu else None, a.layout)
    except ValueError as error:
        ap.error(str(error))
    if a.max_new >= m.context:
        ap.error(f"--max-new must be below the model's {m.context} tokens")
    loop(m, a.temperature, a.max_new, a.system, fresh=a.fresh)


if __name__ == "__main__":
    main()
