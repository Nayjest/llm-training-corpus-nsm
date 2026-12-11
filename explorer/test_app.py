"""Smoke test: every page answers and shows what it is for.

    python -m unittest explorer.test_app
"""

import unittest
from unittest import mock

from fastapi.testclient import TestClient

from explorer.app import app
from nsm import validate

client = TestClient(app)


class Pages(unittest.TestCase):
    def get(self, url: str) -> str:
        response = client.get(url)
        self.assertEqual(response.status_code, 200, url)
        return response.text

    def test_datasets(self):
        self.assertIn("matching records", self.get("/"))
        page = self.get("/?lang=en&kind=hide_find&split=train&q=apple&page=2")
        self.assertIn("<mark>apple</mark>", page)
        self.assertIn("bad regex", self.get("/?lang=en&q=%5B&regex=1"))
        self.assertIn("word «дати»", self.get("/?lang=uk&word=дати"))
        self.assertIn("<mark>red cup</mark>", self.get("/?lang=en&split=probe&q=red+cup"))
        self.assertEqual(client.get("/?lang=xx").status_code, 404)

    def test_generate(self):
        url = "/generate?lang=en&lang=uk&scenario=hide_find&seed=7&n=2"
        page = self.get(url)
        self.assertEqual(page.count("hide_find</a></h3>"), 2)
        self.assertIn("hide(agent=A, patient=X, other=B)", page)
        self.assertEqual(page, self.get(url))           # the seed reproduces it
        self.assertIn("No scenario fits", self.get("/generate?packs=base&scenario=lying"))
        # a skill is cast by its infinitive: it has no nominative
        self.assertRegex(self.get("/generate?lang=en&scenario=learn_skill&seed=1&n=3"),
                         r"S=(read|write|count|draw|drive|cook),")
        self.get("/generate")

    def test_rules(self):
        self.assertIn('id="scenario-hide_find"', self.get("/packs"))
        self.assertIn('id="be_at"', self.get("/grammar"))

    def test_concepts(self):
        page = self.get("/concepts")
        self.assertIn("65 NSM primes", page)
        self.assertIn("SOMEONE", page)
        self.assertIn('id="filter"', page)
        self.assertIn("said by scenes", page)                   # counts move as cards are added
        self.assertIn('<h2 class="lvl lv8" id="l8">L8', page)   # carol, the only level-8 card
        self.assertIn('title="carol (carol)', page)
        self.assertIn("people {eat} it", page)                  # food's explication, in a chip title
        self.assertIn("planned (draft", page)
        self.assertIn('href="/concepts/food?lang=en"', page)    # chips are links to item pages
        self.assertIn('href="/concepts?lang=uk"', page)         # the language switcher

        uk = self.get("/concepts?lang=uk")                      # words and primes in the chosen language
        self.assertIn("їжа", uk)
        self.assertIn("хтось", uk)
        self.assertEqual(client.get("/concepts?lang=xx").status_code, 404)

        food = self.get("/concepts/food")                       # one card, everything aggregated
        self.assertRegex(food, r"said in \d+ sampled scenes")
        self.assertIn('href="/concepts/eat?lang=en"', food)     # molecules in the explanation are links
        self.assertIn("comida", food)                           # the word in every language
        self.assertIn("/dictionary?word=", food)                # its uk lexicon lemma
        self.assertIn("q=%D1%97%D0%B6%D0%B0", food)              # datasets searched by this word (їжа)
        self.assertIn('href="/concepts/food?lang=es"', food)    # switcher keeps the item
        self.assertIn("hide_find", food)                        # a scenario that says it

        uk_food = self.get("/concepts/food?lang=uk")
        self.assertIn("їжа", uk_food)
        self.assertIn('href="/concepts/eat?lang=uk"', uk_food)

        prime = self.get("/concepts/SOMEONE?lang=uk")
        self.assertIn("хтось", prime)
        self.assertIn("субстантиви", prime)

        planned = self.get("/concepts/bored?lang=en")           # a draft card: needs only, no explanation
        self.assertIn("Planned card", planned)
        self.assertEqual(client.get("/concepts/nope").status_code, 404)

        eat = self.get("/concepts/eat?lang=en")                 # prime words in the explanation are links too
        self.assertIn('href="/concepts/SOMEONE?lang=en"', eat)
        self.assertIn(">someone</a>", eat)
        young = self.get("/concepts/young?lang=en")             # not said, but said concepts stand on it
        self.assertIn("Foundation gap", young)
        self.assertIn("Cards standing on this one", young)
        someone = self.get("/concepts/SOMEONE?lang=uk")         # cards explicated through a prime
        self.assertIn("Cards explicated through this prime", someone)
        self.assertIn("/concepts/food?lang=uk", someone)
        self.assertIn("/concepts/hide", self.get("/grammar"))   # reverse links from the other pages
        self.assertIn("/concepts/food?lang=uk", self.get("/dictionary?word=їжа"))
        self.assertIn("/concepts?lang=uk#l", self.get("/"))

        sine = self.get("/concepts/sine?lang=en")               # said only by a record kind, not a pack
        self.assertIn('href="/?lang=en&amp;kind=numbers"', sine)
        self.assertIn("said by record kinds", sine)
        self.assertIn("Said only in record kinds", sine)        # no story example exists for sine
        hide = self.get("/concepts/hide?lang=en")               # the action and template that say it
        self.assertIn("Said together with", hide)               # co-occurring concepts, from the sample
        self.assertIn(">In a story</h2>", hide)                 # a generated telling, seeded by the card
        self.assertIn("give_then_hide", hide)
        self.assertIn('href="/packs#action-hide"', hide)
        self.assertIn('href="/grammar#hide"', hide)
        self.assertIn("object: food", food)                     # source files, as written
        self.assertIn("nsm/concepts/food.yaml", food)
        self.assertIn("Same area", food)

    def test_checks(self):
        self.get("/checks")
        for run in ("audit", "closure"):
            self.assertIn("clean", self.get(f"/checks?run={run}"), run)
        # the validator itself is nsm.validate's to run: here, only that the page shows what it finds
        with mock.patch.object(validate, "check", return_value=["a finding"]):
            self.assertIn("a finding", self.get("/checks?run=validate"))

    def test_dictionary(self):
        self.assertIn("<h2>людина</h2>", self.get("/dictionary?word=людині"))
        page = self.get("/dictionary?text=Тварина — це щось живе.&layer=0")
        self.assertIn("<mark>Тварина</mark>", page)
        self.assertIn("closed at layer 2", self.get("/dictionary?text=Тварина — це щось живе.&layer=2"))
        # a submitted empty text says so; an unsubmitted form stays quiet
        self.assertIn("Nothing to check", self.get("/dictionary?text=&layer=2"))
        self.assertNotIn("Nothing to check", self.get("/dictionary"))
        # layers outside the dictionary are rejected, not silently accepted
        self.assertIn("no such layer", self.get("/dictionary?text=Тварина&layer=9"))
        self.assertIn("no such layer", self.get("/dictionary?text=Тварина&layer=-1"))
        # the words are organized by prime group and molecule layer, with lookup suggestions
        self.assertIn("Primes by group", page)
        self.assertIn("Molecules by layer", page)
        self.assertIn('id="lemmas"', page)


if __name__ == "__main__":
    unittest.main()
