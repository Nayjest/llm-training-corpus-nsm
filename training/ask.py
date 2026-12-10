"""Ask a trained model: from Python, from the command line, or in a dialogue.

    python -m training.ask <run>                                   # a dialogue
    python -m training.ask <run> --text "Kate had a cat." --question "Who had a cat?"
    python -m training.ask <run> --text "Kate had a cat."          # what comes next
    python -m training.ask <run> --hub                             # weights from the Hub

From Python:

    from training.ask import Model
    m = Model.load("2026-12-10_qwen3-s_d0.1.0_s0")
    m.answer("Kate had a cat. She gave it to Tom.", "Who has the cat?")   # "Tom."
    m.complete("Kate had a cat.")                                         # the rest of a record

The models know only the corpus's format: a text, then questions as
"> question" lines, each answered on a "< answer" line; a record ends
with <|endoftext|>. `answer` writes the text that way, adds the question
and reads the model's line after "<". The weights are a run's
`checkpoints/<run>/final` (or `best`), or, with `hub=True`, the same
folder of the private Nayjest/nsm-lm (the token from training/.env).
Decoding is greedy unless a temperature is given. A text of one short
sentence is not what the models read (every record is longer), and its
answers are often wrong; two or three sentences are enough.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import torch

from training.common import CHECKPOINTS, EOS, load_env

HUB = "Nayjest/nsm-lm"
CONTEXT = 512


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
    def generate(self, prompt: str, max_new: int = 200, stop: str | None = None,
                 temperature: float = 0.0) -> str:
        """What the model writes after `prompt`, which a record begins: up
        to <|endoftext|>, `max_new` tokens, or the first `stop`."""
        ids = [self.eos] + self.tok.encode(prompt, add_special_tokens=False)
        if len(ids) + max_new > CONTEXT:
            print(f"warning: {len(ids)} prompt tokens; the models saw at most {CONTEXT} at once",
                  file=sys.stderr)
        x = torch.tensor([ids], device=self.device)
        sample = temperature > 0
        out = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new,
                                  do_sample=sample, temperature=temperature if sample else None,
                                  top_k=None, top_p=None, eos_token_id=self.eos, pad_token_id=self.eos)
        text = self.tok.decode(out[0, len(ids):], skip_special_tokens=True)
        return text.split(stop)[0] if stop else text

    def answer(self, text: str, question: str, **kw) -> str:
        """The model's answer to a question about a text."""
        prompt = f"{text.rstrip()}\n> {question.strip()}\n<"
        return self.generate(prompt, stop="\n", max_new=kw.pop("max_new", 100), **kw).strip()

    def complete(self, text: str, **kw) -> str:
        """The rest of a record that begins with `text`."""
        return self.generate(text, **kw)


def dialogue(m: Model, temperature: float) -> None:
    print("Write a text, line by line. A line that starts with '?' asks about the text so far; "
          "'+' lets the model go on with it; an empty line starts a new text; Ctrl+C or Ctrl+Z ends.")
    text: list[str] = []
    while True:
        try:
            line = input(": ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line.strip():
            text = []
            print("(a new text)")
        elif line.startswith("?"):
            question = line[1:].strip()
            said = m.answer("\n".join(text), question, temperature=temperature)
            print("<", said)
            text += [f"> {question}", f"< {said}"]    # the next question sees this one, as in the corpus
        elif line.strip() == "+":
            print(m.complete("\n".join(text) + "\n", temperature=temperature).rstrip())
        else:
            text.append(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a run's folder name, e.g. 2026-12-10_qwen3-s_d0.1.0_s0")
    ap.add_argument("--weights", default="final", choices=("final", "best"))
    ap.add_argument("--hub", action="store_true", help=f"load from {HUB} instead of training/checkpoints")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--text", help="a text; with no --question, the model goes on with it")
    ap.add_argument("--question", action="append", help="a question about --text (may repeat)")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 (the default) is greedy")
    a = ap.parse_args()
    m = Model.load(a.run, a.weights, a.hub, "cpu" if a.cpu else None)
    if a.text is None:
        dialogue(m, a.temperature)
    elif a.question:
        text = a.text
        for q in a.question:
            said = m.answer(text, q, temperature=a.temperature)
            print(f"> {q}\n< {said}")
            text += f"\n> {q}\n< {said}"
    else:
        print(a.text + m.complete(a.text, temperature=a.temperature))


if __name__ == "__main__":
    main()
