"""Sanity check with two final-state symbols supplied by the independent reader."""
import argparse
import json
from pathlib import Path
import random

import torch

from experiments.paired_answers.run import STEPS, BATCH, HELD, prepare, train
from experiments.paired_answers.examples import examples
from nsm import booking_text
from nsm.core.realize import Language


def annotate(prompt, mode):
    body, turn = prompt.split("\n> ")
    question = turn.removesuffix("\n<")
    asked, fields = booking_text._read("en", ["booked", "waiting"], question)
    if mode == "question":
        return f"{prompt} {asked}"
    probe = next(q for q in booking_text.words("en")["booked"] if "{name}" in q)
    status = booking_text.solve("en", body, probe.format(name=next(iter(fields.values()))))
    actual = "booked" if status == Language.load("en").answers["yes"] else "waiting"
    if mode in ("state", "predict", "unrelated"):
        return f"{prompt} {actual}"
    return f"{prompt} {actual} {asked}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=("state", "question", "control", "predict", "unrelated"),
                        default="control")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    sets = (json.loads(args.inputs.read_text(encoding="utf-8")) if args.inputs else
            examples(STEPS, BATCH, args.seed, HELD))
    annotated = {s: [(axis, [(annotate(p, args.mode), y) for p, y in items]) for axis, items in rows]
                 for s, rows in sets.items()}
    if args.mode == "control":
        for groups in annotated.values():
            for _, items in groups:
                for prompt, y in items:
                    actual, asked = prompt.split()[-2:]
                    assert (actual == asked) == bool(y)
    if args.mode == "unrelated":
        # Preserve the multiset of intermediate tokens, prompts and answer labels.
        labels = [p.rsplit(" ", 1)[1] for _, items in annotated["train"] for p, _ in items]
        random.Random(args.seed).shuffle(labels)
        annotated["train"] = [(axis, [(p.rsplit(" ", 1)[0] + " " + labels.pop(), y)
                                      for p, y in items]) for axis, items in annotated["train"]]
    data, vocab = prepare(annotated)
    arm = "predict" if args.mode in ("predict", "unrelated") else "weighted"
    result = train(data, vocab, args.seed, arm, STEPS, 96)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.seed, result["probe"])


if __name__ == "__main__":
    main()
