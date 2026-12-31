"""Check the wording independently of which panel families a seed draws."""
from itertools import product
import unittest

from nsm.core.contrast import panels
from nsm.core.contrast.panel_words import LEX, SYMBOLS, label, wording
from nsm.core.contrast.read import solve


class PanelWords(unittest.TestCase):
    def test_polarity_in_the_actual_text(self):
        # A generator and a reader using the same two mislabeled strings could agree.
        # Check direction words and the three replies against independent readings.
        readings = {
            "de": ("oben", "unten", "dieselbe|gleiche", "entgegengesetzte|gegensätzliche",
                   ["Nach oben.", "Nach unten.", "Unbekannt."]),
            "en": ("up", "down", "same", "opposite", ["Up.", "Down.", "Unknown."]),
            "es": ("arriba", "abajo", "mismo", "opuestos|contrarios",
                   ["Hacia arriba.", "Hacia abajo.", "No se sabe."]),
            "fr": ("haut", "bas", "même", "opposés|contraire", ["Vers le haut.", "Vers le bas.", "On ne sait pas."]),
            "pl": ("górę", "dół", "ten sam|tę samą", "przeciwne", ["W górę.", "W dół.", "Nie wiadomo."]),
            "uk": ("вгору", "вниз", "один бік|однаково", "протилежні", ["Вгору.", "Вниз.", "Невідомо."]),
        }
        self.assertEqual(readings.keys(), LEX.keys())
        for code, (up, down, same, opposite, answers) in readings.items():
            lang = LEX[code]
            self.assertEqual(lang["answers"], answers)
            for pin in lang["pin"]:
                self.assertIn(up, pin[0])
                self.assertIn(down, pin[1])
            for link in lang["link"]:
                self.assertRegex(link[0], same)
                self.assertRegex(link[1], opposite)
            for question in lang["ask"]:
                self.assertIn(answers[2][:-1], question)

    def test_all_phrasings_of_an_override_and_a_permanent_link(self):
        for code, lang in LEX.items():
            a, b, c = [label(code, s) for s in "ABC"]
            for key, options in lang.items():
                if key not in ("answers", "labels"):
                    self.assertIn(len(options), (2, 3))
                    self.assertEqual(len(options), len(set(map(str, options))))
            for mode, i, j in product(("lamp", "time"), range(2), range(2)):
                heads = lang["phase"][i] if mode == "time" else [lang["usual"][i], lang["special"][j]]
                always = lang["always"][j]
                self.assertTrue(all(t.endswith(":") for t in (*heads, always)))
                question = lang["ask"][i].format(a=c)
                for bit, intro in product(range(2), lang["intro"]):
                    lines = [intro, heads[0], lang["link"][i][0].format(a=a, b=b),
                             heads[1], lang["link"][j][1].format(a=a, b=b),
                             always, lang["link"][i][1].format(a=b, b=c),
                             lang[mode][j][bit], lang["pin"][i][0].format(a=a)]
                    self.assertEqual(solve(code, "\n".join(lines), question), lang["answers"][1-bit])
                    lines[3] = heads[0]
                    with self.assertRaisesRegex(ValueError, "incomplete scope"):
                        solve(code, "\n".join(lines), question)

    def test_surface_changes_neither_the_family_nor_the_intervention(self):
        family = panels.family("panel-partial", "ABCDE")
        for code in LEX:
            labels = {label(code, s) for s in SYMBOLS}
            self.assertEqual(len(labels), len(SYMBOLS))
            chosen = wording(code, family.key[1])
            for trace in family.members.values():
                self.assertEqual(wording(code, trace), chosen)
        case = panels.render("uk", family).cases[0]
        self.assertNotRegex(case.messages[0]["content"], "[A-Z]")
        self.assertEqual(case.key, ("panel-partial", "ABCDE"))
