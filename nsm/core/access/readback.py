"""Check user/assistant text without the draw, sampled answers or solver.

Compile the question grammar to an inverse lexicon. Keep argument bindings
only, then query the full relations, including unsampled alternatives.
"""

from collections import defaultdict
import re

from nsm.core import estimate, geography, history, meaning, measure
from .plan import exclusions
from .questions import queries


def punctuate(value):
    return meaning.upper_first(value) + ("" if value.endswith((".", "!", "?")) else ".")


class Reader:
    def __init__(self, db, seed=0):
        self.db = db
        self.labels = db.labels
        self.relations = defaultdict(set)
        self.members = defaultdict(list)
        self.prompts = defaultdict(set)
        for f in db.facts:
            if f.key in db.blocked:
                continue
            if f.relation == "member":
                self.members[f.value].append(self.labels[f.subject])
                if f.source != "pos":
                    continue
            self.relations[f.relation, f.subject].add(f.value)
            self.relations["~" + f.relation, f.value].add(f.subject)
        # German surnames with ss and ß can be different spellings.
        self.allowed = {k: {v.lower() for v in group} for k, group in self.members.items()}
        for q in queries(db, seed):
            self.prompts[q.prompt].add(self.binding(q))

    def binding(self, q):
        f = q.facts[0]
        if q.mode == "forward":
            return "lookup", f.relation, f.subject, ()
        if q.mode == "back" and q.op != "compare":
            return "lookup", "~" + f.relation, f.value, ()
        if q.mode in ("ordered", "list", "filter"):
            return q.mode, "", "", q.args
        if q.mode == "explain":
            return q.mode, f.subject, f.value, ()
        if q.mode == "mask":
            return q.mode, f.value, "", ()
        if q.mode in ("direction", "back"):
            return q.mode, f.relation, (f.subject, f.value), q.args
        return q.mode, f.relation, tuple(t.subject for t in q.facts), q.args

    def accepts(self, text):
        lines = text.split("\n")
        if len(lines) != 2 or not lines[0].startswith("> ") or not lines[1].startswith("< "):
            return False
        prompt, answer = lines[0][2:], lines[1][2:]
        if not answer or prompt.strip() != prompt or "{" in text or "}" in text:
            return False
        return any(self.matches(prompt, answer, *key) for key in self.prompts.get(prompt, ()))

    def matches(self, prompt, answer, mode, r, keys, args):
        spec = self.db.lang.access["special"]
        if mode in ("list", "filter"):
            if mode == "filter":
                rel, parent, size = args
                allowed = {self.labels[k].lower() for k in self.relations["~" + rel, parent]}
                prefix = ""
            else:
                group, size, prefix = args
                allowed = self.allowed[group]
            if not answer.endswith("."):
                return False
            words = answer[:-1].rsplit(" " + spec["and"][0] + " ", 1) if size > 1 else [answer[:-1]]
            if len(words) == 2:
                words = words[0].split(", ") + words[1:]
            values = {w.lower() for w in words}
            # An indefinite request for a few examples has no exact N.
            count = 2 <= len(words) <= 5 if prefix is None else len(words) == size
            return (count and len(values) == len(words) and values <= allowed
                    and all(x.startswith((prefix or "").lower()) for x in values))
        if mode == "ordered":
            words = self.members[args[0]]
            return answer == punctuate(", ".join(words[:-1]) + " " + spec["and"][0] + " " + words[-1])
        if mode == "mask":
            return answer.endswith(".") and self.labels[r] in prompt.replace("___", answer[:-1])
        if mode == "explain":
            return answer == self.labels["def:" + r + ":0"]
        if mode == "lookup":
            return any(punctuate(self.labels[v]) == answer for v in self.relations[r, keys])
        key = keys[0]
        if mode in ("sentence", "contrast", "blank"):
            examples = [self.db.lang.access["prime"][k[6:]][1] for k in keys]
            if mode == "blank":
                return answer == re.search(r"\[(.+?)\]", examples[0])[1] + "."
            return answer == " ".join(re.sub(r"[\[\]]", "", s) for s in examples)
        if mode == "via":
            mid, = args
            return (mid in self.relations[r, key]
                    and any(answer == punctuate(self.labels[y]) for y in self.relations[r, mid]
                            if y in self.relations[r, key]))
        if mode in ("product", "number", "cardinal", "larger"):
            counts = {k: int(next(iter(self.relations["count", k]))) for k in keys}
            if mode == "larger":
                return answer == punctuate(self.db.lang.access["parts"][max(keys, key=counts.get)][1])
            if mode == "cardinal":
                gender = "f" if key in self.db.lang.access["feminine"] else "m"
                if answer == punctuate(self.db.lang.numeral(counts[key], gender, "nom")):
                    return True
            return answer == str(sum(counts[key] for _ in range(args[0] if args else 1))) + "."
        if mode == "estimate":
            n = 1
            for factor in estimate.FACTS[key]:
                n *= factor
            return answer == f"{n}."
        if mode == "back":
            if r in geography.AXES:
                axis, sign = geography.AXES[r]
                score = lambda k: sign * geography.COORDS[k.split(":")[1]][axis]
            elif r == "earlier_event":
                score = lambda k: -history.EVENTS[k.split(":")[1]]
            else:
                score = lambda k: -measure.ORDERS[r].index(k)
            return answer == punctuate(self.labels[max(keys, key=score)])
        if mode == "direction":
            first, last = (next(k for k in keys if self.labels[k] == name) for name in args)
            positive = last in self.relations[r, first]
            negative = first in self.relations[r, last]
            if positive == negative:
                return False
            truth = 0 if positive else 1
        elif mode == "equals":
            values = self.relations[r, key]
            if len(values) != 1:
                return False
            truth = 0 if args[0] in values else 1
        elif mode in ("category", "possible"):
            target = args[0]
            positive = all(target in self.relations["is", k] for k in keys)
            negative = all(any(exclusions().get(c) == target for c in self.relations["is", k]) for k in keys)
            if positive and negative:
                raise ValueError(f"contradictory categories: {keys}")
            truth = 0 if positive else 1 if negative else 2
        else:
            raise ValueError(mode)
        return answer == spec["truth"][truth]


def check(lang):
    from . import generate, inventory
    db = inventory(lang)
    reader = Reader(db)
    return [f"access: {text}" for _, text in generate(db) if not reader.accepts(text)]
