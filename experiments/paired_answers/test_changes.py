"""Read the actual English prompts and check split ownership after renaming."""

import unittest

from experiments.paired_answers import binding_cases, changes
from nsm import booking_text


class Cancellations(unittest.TestCase):
    def setUp(self):
        self.people = {p["name"] for p in booking_text._people("en").values()}
        self.counts = dict(zip(("two", "three", "four", "five"), range(2, 6)))

    def read(self, text):
        _, *lines, action = text.splitlines()
        name = action.split()[0].removesuffix("'s")
        self.assertIn(name, self.people)
        seats = {}
        for line in lines:
            words = line.replace("'s", "").split()
            (person,) = self.people.intersection(words)
            (size,) = self.counts.keys() & set(words)
            seats[person] = 0 if "waiting" in words else self.counts[size]
        self.assertEqual(len(seats), len(lines))
        return f"{seats[name]}."

    def test_one_and_two_groups(self):
        for width in (1, 2):
            owners = changes.keys(width)
            self.assertEqual(sum(map(len, owners.values())), 164 if width == 1 else 820 * 16)
            for split in owners:
                for group in changes.draw(width, split, 128, 0):
                    self.assertEqual(len(group), 2 * width)
                    self.assertEqual(sum(a == "0." for _, _, a in group), width)
                    for text, _, answer in group:
                        self.assertEqual(self.read(text), answer)

    def test_renaming_and_splits(self):
        owners = {}
        seen = {}
        for split, groups in binding_cases.sets(0).items():
            for names, group in groups:
                key = tuple(sorted(names))
                self.assertEqual(owners.setdefault(key, split), split)
                for text, answer in group:
                    story = text.split("\n> ")[0]
                    self.assertEqual(self.read(story), answer)
                    tokens = binding_cases.tokens(text, names, "local")
                    self.assertFalse(self.people.intersection(tokens))
                    self.assertEqual(tokens.count("GuestA") + tokens.count("GuestB"), 3)
                    self.assertEqual(seen.setdefault(tuple(tokens), split), split)

    def test_control_inputs_and_vocabulary(self):
        source = {s: groups[:12] for s, groups in binding_cases.sets(0).items()}
        arms = {
            arm: binding_cases.prepare(source, arm, 0, "cpu")
            for arm in ("local", "local_random", "split", "random", "same_vocab", "same_vocab_random")
        }
        self.assertEqual(arms["split"][1], arms["same_vocab"][1])
        for direct, control in (
            ("local", "local_random"),
            ("split", "random"),
            ("same_vocab", "same_vocab_random"),
        ):
            self.assertEqual(arms[direct][1], arms[control][1])
            self.check_permutation(arms[direct][0], arms[control][0])

    def check_permutation(self, source, control):
        for split in source:
            labels, random_labels = [], []
            for (x, y, at), (rx, ry, rat) in zip(source[split], control[split], strict=True):
                self.assertTrue(at.equal(rat))
                for i, index in enumerate(at):
                    self.assertTrue(x[i, : index + 1].equal(rx[i, : index + 1]))
                    labels.append(int(y[i, index]))
                    random_labels.append(int(ry[i, index]))
            self.assertCountEqual(labels, random_labels)
            self.assertEqual(labels == random_labels, split != "train")
