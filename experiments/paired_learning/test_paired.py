import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as t
import release
from worlds import (HERE, TRAIN, STEPS, BATCH, PLOTS, SEEDS, ASK, read, sha, signatures, project,
                    branches, branch_release, Language)


@unittest.skipUnless((HERE/"worlds.npz").exists(), "run prepare.py to regenerate the inputs")
class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dict(np.load(HERE/"worlds.npz"))

    def test_hashes_and_true_splits(self):
        self.assertEqual(t.manifest(), read("manifest.json"))
        self.assertEqual(read("manifest.json")["code"]["PLAN.md"], read("initial_manifest.json")["code"]["PLAN.md"])
        self.assertEqual(signatures(self.data), read("worlds.json")["arrays"])
        self.assertEqual(sha(HERE/"worlds.py"), read("worlds.json")["generator"])
        vocab = self.data["vocab"]
        keys = {}
        for split in ("train", "valid", "probe"):
            pairs = self.data[split+"_pairs"]
            for edges, groups in zip(pairs, self.data[split], strict=True):
                np.testing.assert_array_equal(np.sort(edges, axis=-1), np.sort(groups[:, 0, [2, 4]], axis=-1))
                for u, v in np.unique(edges, axis=0):
                    pair = tuple(str(vocab[i]) for i in (u, v))
                    self.assertEqual(branch_release.split(*pair), split)
                    self.assertEqual(keys.setdefault(pair, split), split)
            if split != "train":
                self.assertEqual(self.data[split].shape, (2, 64, 8, 26))

    def test_rendered_english_and_state(self):
        lang = Language.load("en")
        for split in ("train", "valid", "probe"):
            for i, plot in enumerate(PLOTS):
                salt = f"pilot-40/{plot}/{self.data[split+'_salts'][i, 0]}"
                worlds = [branches.draw(plot, o, salt) for o in ("XY", "YX")]
                sides, why = branches.render(lang, worlds, salt)
                self.assertFalse(why)
                for w, (text, turns) in enumerate(sides):
                    for j, (question, answer) in enumerate(turns):
                        self.assertEqual(branch_release.solve("en", text, question), answer)
                        compact = self.data[split][i, 0, 2*j+w]
                        self.assertEqual(answer, self.data["vocab"][compact[23]])
                        self.assertEqual(self.data["vocab"][compact[:23]].tolist(), project(lang, worlds[w])[j][0])

    def test_every_answer_from_prompt(self):
        for split in ("train", "valid", "probe"):
            rows = self.data[split].reshape(-1, 26)
            self.assertEqual(len(np.unique(rows[:, :23], axis=0)), len(rows))
            for slot, pos in ((19, 10), (21, 12)):
                self.assertTrue(np.all((rows[:, slot] == rows[:, pos]) ^ (rows[:, slot] == rows[:, pos+4])))
            a = (rows[:, 19] == rows[:, 14]).astype(int)
            b = (rows[:, 21] == rows[:, 16]).astype(int)
            np.testing.assert_array_equal(rows[:, 23], a == b)
            np.testing.assert_array_equal(rows[:, 24], 2+a)
            np.testing.assert_array_equal(rows[:, 25], 2+b)
            np.testing.assert_array_equal(rows[::2, 18:23], rows[1::2, 18:23])
            np.testing.assert_array_equal(rows[::2, 23], 1-rows[1::2, 23])
            np.testing.assert_array_equal(rows[::2, [10, 14]], rows[1::2, [14, 10]])

    def test_schedules(self):
        variants = [t.treatment(name) for name in t.ARMS[:-1]]
        variants.extend(dict(dense=dense, paired=True, margin=True, roles=True) for dense in (True, False))
        multisets = []
        for setting in variants:
            trial, mask = t.schedule(self.data["train"], SEEDS[0], setting)
            self.assertEqual(trial.shape, (STEPS, BATCH, 24))
            expected = TRAIN*4 if setting["paired"] and setting["dense"] else 0
            if not setting["roles"]:
                self.assertEqual(mask.sum(), expected)
            elif setting["dense"]:
                self.assertEqual(mask.sum(), expected*3//4)
            valid = trial.reshape(-1, 2, 24)[mask.ravel().astype(bool)]
            np.testing.assert_array_equal(valid[:, 0, 18:23], valid[:, 1, 18:23])
            np.testing.assert_array_equal(valid[:, 0, 23], 1-valid[:, 1, 23])
            if setting["roles"]:
                self.assertFalse(mask[:t.ROLE_STEPS].any())
                self.assertTrue(np.all(trial[:t.ROLE_STEPS, :, 23] >= 2))
                self.assertEqual(set(trial[:t.ROLE_STEPS, :, 22].ravel()), {5, 6})
            else:
                self.assertTrue(np.all(trial[:, :, 23] < 2))
            self.assertTrue(np.all(trial[t.ROLE_STEPS:, :, 22] == 4))
            self.assertEqual(len(ASK), 3)
            if not setting["roles"] and setting["dense"]:
                multisets.append([sorted(row.tobytes() for row in block)
                                  for block in trial.reshape(-1, BATCH*32, 24)])
        self.assertEqual(multisets[0], multisets[1])
        self.assertEqual(multisets[1], multisets[2])

    def test_margin_direction_and_masking(self):
        torch = t.torch
        y = torch.tensor([1, 0])
        correct = torch.tensor([[0., 1.], [1., 0.]])
        wrong = correct.flip(0)
        penalties = []
        for logits in (correct, wrong):
            ce = torch.nn.functional.cross_entropy(logits, y)
            self.assertEqual(ce, t.loss_fn(logits, y, torch.zeros(1), .5))
            penalties.append(t.loss_fn(logits, y, torch.ones(1), .5)-ce)
        self.assertLess(0, penalties[0])
        self.assertLess(penalties[0], penalties[1])


@unittest.skipUnless((HERE/"release.npz").exists(), "run release.py --freeze first")
class English(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dict(np.load(HERE/"release.npz"))

    def test_text_round_trip(self):
        records = release.published()
        vocab = self.data["vocab"]
        for split in ("train", "valid", "probe", "extra"):
            for row in self.data[split]:
                length, answer, first, second = row[-4:]
                self.assertEqual(row[length-1], 4)
                self.assertTrue((row[length:-4] == 7).all())
                prompt = "".join(vocab[row[:length-1]])
                text, question = prompt.removesuffix("\n<").split("\n> ")
                self.assertEqual(" "+branch_release.solve("en", text, question), vocab[answer])
                self.assertEqual(answer, int(first == second))
                if split != "extra":
                    key = (split, prompt+vocab[answer])
                    self.assertEqual(records[key], 1)
                    records[key] -= 1
        self.assertFalse(any(records.values()))

    def test_every_example_every_epoch(self):
        source = self.data["train"]
        for seed in SEEDS:
            baseline = release.schedule(source, seed, "E40")
            paired = release.schedule(source, seed, "E45")
            for schedule in (baseline, paired):
                self.assertEqual(schedule[:, :, -4].sum(), 4421504)
                blocks = schedule.reshape(-1, len(source), schedule.shape[-1])
                original = {tuple(x[:x[-4]-1]) for x in source}
                self.assertEqual(len(original), len(source))
                for block in blocks:
                    self.assertEqual({tuple(x[:x[-4]-1]) for x in block}, original)
            self.assertEqual(set(baseline[:, :, -3].ravel()), {0, 1})
            self.assertEqual(set(paired[:t.ROLE_STEPS, :, -3].ravel()), {2, 3})
            self.assertEqual(set(paired[t.ROLE_STEPS:, :, -3].ravel()), {0, 1})
            direct = paired[t.ROLE_STEPS:].reshape(-1, 2, paired.shape[-1])
            np.testing.assert_array_equal(direct[:, 0, -3], 1-direct[:, 1, -3])
            practice = paired[:t.ROLE_STEPS].reshape(-1, paired.shape[-1])
            index = np.arange(len(practice))
            role = practice[index, practice[:, -4]-1]-5
            self.assertEqual(set(role), {0, 1})
            np.testing.assert_array_equal(practice[:, -3], practice[index, -2+role])


@unittest.skipUnless((HERE/"release.npz").exists() and (HERE/"worlds.npz").exists(),
                     "regenerate inputs to verify the prediction archive")
class Archive(unittest.TestCase):
    def test_results(self):
        from analyze import report
        self.assertEqual((HERE/"RESULTS.md").read_text(encoding="utf-8"), report())


if __name__ == "__main__":
    unittest.main()
