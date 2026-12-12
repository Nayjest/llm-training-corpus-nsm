"""Ask a trained model: in a loop of requests, from the command line, or from Python.

    python -m training.ask <run>                       # load once, then a request per line
    python -m training.ask <run> --text "Kate had a cat. She gave it to Tom." --question "Who has the cat?"
    python -m training.ask <run> --text "Kate had a cat."    # what comes next
    python -m training.ask <run> --hub                 # weights from the Hub

In the loop, each line is a request, and the model's reply is printed as
it is written, in its own colour:

    Kate had a cat. She gave it to Tom.             the model goes on with the record
    Kate had a cat. She gave it to Tom. > Who has the cat? > How does Tom feel?
                                                    the text, then its questions, one by one
    > Who had the cat first?                        one more question about the same text
    /new  /text  /temp 0.7  /help  /quit            (and Ctrl+C or Ctrl+Z, Enter)

"\\n" in a line is a line break. A question sees the text and the
questions and answers before it, as a record of the corpus does.

From Python:

    from training.ask import Model
    m = Model.load("2026-12-10_qwen3-s_d0.1.0_s0")
    m.answer("Kate had a cat. She gave it to Tom.", "Who has the cat?")
    m.complete("Kate had a cat.")                    # the rest of a record
    m.complete("Kate had a cat.", stream=print)      # and each piece as it is written

The models know only the corpus's format: a text, then questions as
"> question" lines, each answered on a "< answer" line; a record ends
with <|endoftext|>. `answer` writes the text that way, adds the question
and reads the model's line after "<". The weights are a run's
`checkpoints/<run>/final` (or `best`), or, with `hub=True`, the same
folder of the private Nayjest/nsm-lm (the token from training/.env).
Decoding is greedy unless a temperature is given. A text of one short
sentence is not what the models read (every record is longer), and its
answers are often wrong; two or three sentences are enough.
For a conversation kept as messages (system, user, assistant) rather
than one record grown line by line, see `training.chat`.
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable

import torch

from training.common import CHECKPOINTS, EOS, load_env

HUB = "Nayjest/nsm-lm"
CONTEXT = 512
QUESTION = re.compile(r"(?:^|\s)>\s+")       # "> " that opens a question, in a line of a request


@dataclass
class Model:
    model: object
    tok: object
    eos: int
    device: str

    @classmethod
    def load(cls, run: str, weights: str = "final", hub: bool = False, device: str | None = None) -> "Model":
        from transformers import PreTrainedTokenizerFast, Qwen3ForCausalLM
        if hub:
            load_env()
            where, extra = HUB, {"subfolder": f"{run}/{weights}"}
        else:
            where, extra = CHECKPOINTS / run / weights, {}
            if not where.exists():
                raise SystemExit(f"no {where}: train the run here, or pass hub=True (--hub)")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = PreTrainedTokenizerFast.from_pretrained(where, **extra)
        model = Qwen3ForCausalLM.from_pretrained(where, **extra).to(device).eval()
        return cls(model, tok, tok.convert_tokens_to_ids(EOS), device)

    @torch.no_grad()
    def generate(self, prompt: str, max_new: int = 200, stop: str | None = None, temperature: float = 0.0,
                 stream: Callable[[str], object] | None = None) -> str:
        """What the model writes after `prompt`, which a record begins: up
        to <|endoftext|>, `max_new` tokens, or the first `stop` (left out).
        `stream` gets the text piece by piece as it is written."""
        ids = [self.eos] + self.tok.encode(prompt, add_special_tokens=False)
        self.last = {"prompt_tokens": len(ids), "tokens": 0, "seconds": 0.0}
        if len(ids) + max_new > CONTEXT:
            print(f"warning: {len(ids)} prompt tokens; the models saw at most {CONTEXT} at once",
                  file=sys.stderr)
        start = time.perf_counter()
        x, past, made, shown = torch.tensor([ids], device=self.device), None, [], 0
        text = ""
        for _ in range(max_new):
            out = self.model(input_ids=x, past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1].float()
            if temperature > 0:
                token = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1))
            else:
                token = int(logits.argmax())
            if token == self.eos:
                break
            made.append(token)
            text = self.tok.decode(made)
            if stop and stop in text:
                text = text[:text.index(stop)]
                break
            ready = text.rstrip(chr(0xFFFD))         # a character still split between tokens waits
            if stream and len(ready) > shown:
                stream(ready[shown:])
                shown = len(ready)
            x = torch.tensor([[token]], device=self.device)
        if stream and len(text) > shown:
            stream(text[shown:])
        self.last.update(tokens=len(made), seconds=time.perf_counter() - start)
        return text

    def answer(self, text: str, question: str, stream: Callable[[str], object] | None = None, **kw) -> str:
        """The model's answer to a question about a text."""
        prompt = f"{text.rstrip()}\n> {question.strip()}\n<"
        started = False                            # the space after "<" is the format's, not the answer's

        def piece(s: str) -> None:
            nonlocal started
            if not started:
                s = s.lstrip(" ")
                if not s:
                    return
                started = True
            stream(s)
        said = self.generate(prompt, stop="\n", max_new=kw.pop("max_new", 100),
                             stream=piece if stream else None, **kw)
        return said.strip()

    def complete(self, text: str, **kw) -> str:
        """The rest of a record that begins with `text`."""
        return self.generate(text, **kw)


# ------------------------------------------------------------------ the loop

class Colours:
    def __init__(self, on: bool):
        code = (lambda c: f"\033[{c}m") if on else (lambda c: "")
        self.user, self.model, self.mark = code("36"), code("32"), code("33")
        self.dim, self.bold, self.reset = code("2"), code("1"), code("0")


def colours_on() -> bool:
    """ANSI colours, where the terminal shows them (NO_COLOR turns them off)."""
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle, mode = kernel.GetStdHandle(-11), ctypes.c_uint32()
        if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        kernel.SetConsoleMode(handle, mode.value | 0x0004)   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    return True


def loop(m: Model, temperature: float, max_new: int) -> None:
    c = Colours(colours_on())
    try:
        importlib.import_module("readline")      # history and editing, where Python has it
    except ImportError:
        pass
    text: list[str] = []          # the record so far: the text, then questions and answers

    def say(s: str) -> None:
        print(f"{c.model}{s}{c.reset}", end="", flush=True)

    def stats() -> None:
        t = m.last
        print(f"{c.dim}  ({t['tokens']} tokens, {t['tokens'] / max(t['seconds'], 1e-9):.0f}/s){c.reset}")

    def ask(question: str) -> None:
        print(f"{c.mark}<{c.reset} ", end="", flush=True)
        said = m.answer("\n".join(text), question, stream=say, temperature=temperature)
        stats()
        text.extend([f"> {question}", f"< {said}"])

    print(f"{c.dim}A text, and questions after '>'. /help for more; Ctrl+C or Ctrl+Z, Enter to end.{c.reset}")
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
            if command in ("/quit", "/exit"):
                return
            if command == "/new":
                text = []
                print(f"{c.dim}(a new text){c.reset}")
            elif command == "/text":
                print(f"{c.dim}" + ("\n".join(text) or "(no text)") + c.reset)
            elif command == "/temp":
                try:
                    temperature = float(value)
                    print(f"{c.dim}temperature {temperature}{' (greedy)' * (temperature == 0)}{c.reset}")
                except ValueError:
                    print(f"{c.dim}/temp takes a number, 0 for greedy{c.reset}")
            else:
                print(f"{c.dim}{__doc__.split('In the loop, ')[1].split('From Python')[0].strip()}{c.reset}")
            continue
        parts = QUESTION.split(line)
        if parts[0].strip():                      # a new text
            text = [parts[0].strip()]
            if len(parts) == 1:
                print(f"{c.model}{c.dim}…{c.reset}", end="", flush=True)
                m.complete(text[0], stream=say, temperature=temperature, max_new=max_new)
                print()
                stats()
                continue
        elif not text:
            print(f"{c.dim}a question needs a text first{c.reset}")
            continue
        for question in (q.strip() for q in parts[1:]):
            if question:
                ask(question)


def main() -> None:
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure") and (stream is sys.stdout or not stream.isatty()):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a run's folder name, e.g. 2026-12-10_qwen3-s_d0.1.0_s0")
    ap.add_argument("--weights", default="final", choices=("final", "best"))
    ap.add_argument("--hub", action="store_true", help=f"load from {HUB} instead of training/checkpoints")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--text", help="a text; with no --question, the model goes on with it")
    ap.add_argument("--question", action="append", help="a question about --text (may repeat)")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 (the default) is greedy")
    ap.add_argument("--max-new", type=int, default=300, help="the most tokens the model writes on")
    a = ap.parse_args()
    m = Model.load(a.run, a.weights, a.hub, "cpu" if a.cpu else None)
    if a.text is None:
        loop(m, a.temperature, a.max_new)
    elif a.question:
        text = a.text
        for q in a.question:
            said = m.answer(text, q, temperature=a.temperature)
            print(f"> {q}\n< {said}")
            text += f"\n> {q}\n< {said}"
    else:
        print(a.text + m.complete(a.text, temperature=a.temperature, max_new=a.max_new))


if __name__ == "__main__":
    main()
