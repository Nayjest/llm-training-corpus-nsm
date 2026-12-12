"""Smoke test: every page answers and shows what it is for.

    python -m unittest explorer.test_app
"""

import re
import unittest
from unittest import mock
from urllib.parse import quote, urlencode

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

    def test_episodes_and_deeper_definitions(self):
        page = self.get("/?lang=en&kind=episode")
        self.assertIn("episode · ", page)
        self.assertIn("&gt; Why did", page)
        card = self.get("/concepts/surprised?lang=uk")
        self.assertIn("Deeper definitions", card)
        self.assertIn("level 2", card)
        self.assertIn("/concepts/expect?lang=uk", card)        # the card it is said with
        self.assertIn("before, someone", card)                  # the canonical English, under the Ukrainian
        self.assertNotIn("Deeper definitions", self.get("/concepts/cat?lang=en"))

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
        self.assertIn('<h2 class="lvl lv0_5" id="l0_5">L0.5', page)   # the basic frames
        self.assertIn('<h2 class="lvl lv7" id="l7">L7', page)   # carol, among the largest cards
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
        except_page = self.get("/concepts/except?lang=en")       # the unnamed frames it rests on
        self.assertIn("Built on", except_page)
        self.assertIn('href="/concepts/kind_of?lang=en"', except_page)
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

    def test_prime_with_slash_and_404(self):
        page = self.get("/concepts/" + quote("BE (SOMEONE/SOMETHING)", safe="") + "?lang=en")
        self.assertIn("BE (SOMEONE/SOMETHING)", page)           # a slash in the name must not 404
        missing = client.get("/no_such_page")
        self.assertEqual(missing.status_code, 404)
        self.assertIn("No such page", missing.text)             # styled, with the explorer chrome
        self.assertIn("nsm explorer", missing.text)
        self.assertEqual(client.get("/concepts/no_such_card").status_code, 404)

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



class Graph(unittest.TestCase):
    """The Graph tab: graph/ seen as a research bench."""

    def get(self, url: str) -> str:
        response = client.get(url)
        self.assertEqual(response.status_code, 200, url)
        return response.text

    SALLY = ("Sally entered the kitchen. Anne entered the kitchen. The marble is in the basket. "
             "Sally exited the kitchen. Anne moved the marble to the box.")

    def test_overview(self):
        page = self.get("/graph")
        self.assertIn("a reasoning engine whose abilities are data", page)
        self.assertIn('href="/graph/kg/time.kg"', page)
        self.assertIn('href="/graph/pred/at"', page)                   # the strata list predicates
        self.assertIn('class="term"', page)                            # terms explained in place

    def test_ask_story_proof_and_minds(self):
        url = "/graph/ask?" + urlencode({"text": self.SALLY + "\nWhere will Sally look for the marble?\tbasket",
                                         "questions": "Where does Anne think that Sally searches for the marble?"})
        page = self.get(url)
        self.assertIn('<span class="answer">basket</span>', page)
        self.assertIn("1 / 1 answers as expected", page)
        self.assertIn('read by “{x:id} entered the {r:id}.”', page)
        self.assertIn('href="/graph/rule/look"', page)                 # the proof names its rule
        self.assertIn("told in sentence 3: “The marble is in the basket.”", page)
        self.assertIn("Sally&#39;s mind", page)                          # the false belief, as a context
        self.assertIn("at time5 marble basket", page)
        timeless = lambda text: re.sub(r"[\d.]+ (ms|s)\b", "", text)  # noqa: E731
        self.assertEqual(timeless(page), timeless(self.get(url)))      # the URL is the experiment

    def test_ask_why_not_and_take_back(self):
        page = self.get("/graph/ask?" + urlencode({"text": "Mary went to the kitchen.", "questions": "Where is the milk?"}))
        self.assertIn("Why not?", page)
        self.assertIn("at time1 milk ?p", page)                          # the missing fact, named
        page = self.get("/graph/ask?" + urlencode({"text": "Mary went to the kitchen. Where is Mary?", "skip": 1}))
        self.assertIn("put it back", page)
        self.assertIn("no answer", page)

    def test_ask_knowledge_is_chosen(self):
        q = {"questions": "Turn hello upside down."}
        self.assertIn("no answer", self.get("/graph/ask?" + urlencode(q)))
        self.assertIn("ollǝɥ", self.get("/graph/ask?" + urlencode({**q, "with": "upside_down.kg"})))
        extra = "facts parent: tom anna | anna ben\nrule gp:\n  if   parent ?x ?y\n       parent ?y ?z\n" \
                "  then gp ?x ?z ?x\n"
        self.assertIn("The knowledge did not load", self.get("/graph/ask?" + urlencode({**q, "extra": "rule x\n"})))
        self.get("/graph/ask?" + urlencode({**q, "extra": extra}))
        theory = self.get("/graph/ask?" + urlencode({
            "text": "Bob is red. If something is red then it is nice.", "questions": "Bob is nice.", "open": 1}))
        self.assertIn("True", theory)
        self.assertIn("a rule told", theory)
        data = client.get("/graph/ask?" + urlencode({"questions": "Reflect box horizontally.", "format": "json"})).json()
        self.assertEqual(data["result"]["questions"][0]["answer"], "xod")

    def test_situation(self):
        page = self.get("/graph/situation?file=insult.txt")
        self.assertIn('href="/graph/card/angry"', page)
        self.assertIn("X=Mary, Y=John", page)
        self.assertIn("someone did something bad to someone else", page)   # a part, as the card says it
        self.assertIn("Near misses", page)
        self.assertIn("infer:angry#r3", page)
        self.get("/graph/situation?" + urlencode({"file": "demo/8_told.txt", "suppose": "s2: KNOW subj=tom content=s3"}))
        # the placeholder example is complete and runs: every cited entity is declared
        example = ("mary = SOMEONE name=Mary\njohn = SOMEONE name=John\n"
                   "insult = SOMETHING BAD\ns1: DO subj=mary obj=insult to=john time=BEFORE\n"
                   "s2: KNOW subj=john content=s1")
        page = self.get("/graph/situation?" + urlencode({"text": example}))
        self.assertIn("Recognized", page)
        self.assertNotIn("ValueError", page)

    def test_knowledge_pages(self):
        page = self.get("/graph/kg/time.kg")
        self.assertIn('id="rule-stay"', page)
        self.assertIn('<span class="absent">not</span>', page)
        self.assertIn('id="L2592"', self.get("/graph/kg/cards.kg?at=2592"))
        rule = self.get("/graph/rule/stay")
        self.assertIn("time.kg:47", rule)
        self.assertIn("then at ?t ?x ?p", rule)
        self.assertIn('href="/graph/card/angry"', self.get("/graph/rule/" + quote("recognize:angry#r1", safe="")))
        pred = self.get("/graph/pred/at")
        self.assertIn("go-there", pred)
        self.assertIn("<svg", pred)
        self.assertEqual(client.get("/graph/pred/no-such-thing").status_code, 404)
        self.assertEqual(client.get("/graph/kg/nothing.kg").status_code, 404)

    def test_cards(self):
        self.assertIn('href="/graph/card/angry"', self.get("/graph/cards"))
        page = self.get("/graph/card/angry")
        self.assertIn("someone did something bad to someone else", page)
        self.assertIn("recognize:angry#r1", page)
        self.assertIn("Recognized as itself at <b>1.0</b>", page)
        self.assertIn('class="arcs"', page)
        self.assertIn('href="/graph/card/angry"', self.get("/concepts/angry"))     # and back from Concepts
        self.assertEqual(client.get("/graph/card/no_such_card").status_code, 404)

    def test_lab_and_sources(self):
        page = self.get("/graph/lab")
        self.assertIn("What does not connect", page)
        self.assertIn("run=gallery", page)
        self.assertIn('href="/graph/lab?run=self"', page)        # the self-recognition run is offered, not an empty table
        page = self.get("/graph/lab?" + urlencode({"run": "compare", "text": "Tweety is a bird. Can Tweety fly?",
                                                    "b_with": "defaults.kg"}))
        self.assertIn("background:#fff3bf", page)                    # the answer that differs
        self.assertIn('id="6-weights-and-soft-rules"', self.get("/graph/source/KG.md"))
        self.assertEqual(client.get("/graph/source/../README.md").status_code, 404)


if __name__ == "__main__":
    unittest.main()
