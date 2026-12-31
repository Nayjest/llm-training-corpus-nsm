"""Small supervised exercise. Only visible text and the two candidate names enter prediction."""

from collections import Counter
from dataclasses import dataclass
from math import tanh
import re

CLOCK = re.compile(r"\b\d\d:\d\d\b")


def cues(text):
    """Allow a clock comparator. Neither the winning direction nor a verb lexicon is provided."""
    words = sorted(set(re.findall(r"[^\W\d_]+", text.lower())))
    times = CLOCK.findall(text)
    if times:
        a, b = times
        sign = 1 if a < b else -1
        return {word: sign for word in words}
    return {word: 1 for word in words}


@dataclass(frozen=True)
class Example:
    source: str
    event: str
    choices: tuple[str, str]  # ordered by first mention in the visible event
    first_wins: bool
    starter: str
    winner: str

    @property
    def targets(self):
        return self.first_wins, self.starter == self.choices[0], self.winner == self.choices[0]


def update(weights, features, error):
    for word, value in features.items():
        weights[word] += error * value


class Reader:
    """Three online binary classifiers. The third only sees the first two predictions."""

    def __init__(self):
        self.writer, self.roles, self.apply = Counter(), Counter(), Counter()

    def forward(self, source, event, choices):
        # Mask both names, without telling the network which name has which role.
        for name in choices:
            event = re.sub(r"\b" + re.escape(name) + r"\b", "PERSON", event)
        s, e = cues(source), cues(event)
        rule = tanh(sum(self.writer[w] * x for w, x in s.items()))
        order = tanh(sum(self.roles[w] * x for w, x in e.items()))
        # No answer table. Include both main effects and their interaction.
        joint = {"bias": 1, "s": rule, "e": order, "se": rule * order}
        result = tanh(sum(self.apply[k] * x for k, x in joint.items()))
        return (rule, order, result), (s, e, joint)

    def predict(self, source, event, choices):
        (rule, order, result), _ = self.forward(source, event, choices)
        return rule >= 0, choices[int(order < 0)], choices[int(result < 0)]

    def step(self, batch, sources, lr):
        grads = (Counter(), Counter(), Counter())
        for example, source in zip(batch, sources, strict=True):
            scores, inputs = self.forward(source, example.event, example.choices)
            for grad, features, score, label in zip(grads, inputs, scores, example.targets, strict=True):
                update(grad, features, ((1 if label else -1) - score) * lr / len(batch))
        for weights, grad in zip((self.writer, self.roles, self.apply), grads, strict=True):
            weights.update(grad)
