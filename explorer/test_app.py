"""Smoke test: every page answers and shows what it is for.

    python -m unittest explorer.test_app
"""

import hashlib
import html
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import quote, urlencode

from fastapi.testclient import TestClient

from explorer import answers, blocks, books, guide, lesson, reference, releases
from explorer.app import PER_PAGE, app, library, records, stats
from nsm.core import kinds
from nsm import validate

client = TestClient(app)


class RepositoryGuide(unittest.TestCase):
    def test_release_and_record_links(self):
        data = stats()
        page = client.get("/guide?lang=uk")
        self.assertEqual(page.status_code, 200)
        self.assertIn(data["version"], page.text)
        for code, info in data["languages"].items():
            self.assertIn(f'{info["records"]:,}', page.text)
            self.assertIn(f'/?lang={code}&amp;split=train', page.text)
        doc = client.get("/read/docs/records.md").text
        kinds = {k for info in data["languages"].values() for k in info["types"]}
        for kind in kinds - set(library().scenarios):
            url = guide.type_doc(kind)
            self.assertTrue(url, kind)
            if "#" in url:
                self.assertIn(f'id="{url.split("#")[1]}"', doc, kind)
        chat = client.get("/?lang=uk&kind=episode").text
        self.assertIn('href="/read/docs/records.md#episodes"', chat)
        self.assertIn("Chat view", chat)
        self.assertIn('<b>assistant</b>', chat)

    def test_reader(self):
        page = client.get("/read/docs/concepts.md").text
        self.assertIn('href="/read/docs/architecture.md"', page)
        self.assertIn('src="/figure/docs/img/levels.svg"', page)
        self.assertIn('id="levels-are-computed"', page)
        self.assertEqual(client.get("/figure/docs/img/levels.svg").status_code, 200)
        self.assertIn("text/markdown", client.get("/docs/concepts.md").headers["content-type"])
        for path in ("/read/bench/.env", "/read/.git/config", "/read/docs/%2e%2e/README.md",
                     "/figure/docs/concepts.md", "/docs/%2e%2e/README.md"):
            self.assertEqual(client.get(path).status_code, 404, path)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unsafe.md"
            path.write_text('<script>alert(0)</script>\n\n![remote](https://example.org/a.png)', "utf-8")
            with mock.patch.object(reference, "documents", return_value={"unsafe.md": path}):
                body = client.get("/read/unsafe.md").text
                self.assertNotIn("<script>alert", body)
                self.assertNotIn('src="https://example.org', body)

    def test_collection_in_this_checkout(self):
        source, rows = books.catalogue(books.ROOT)
        if not source:
            self.assertIn("No edition index", client.get("/books").text)
            return
        training = "quality/training.jsonl" if source.endswith(".tsv") else "revision/training.jsonl"
        selected = books.jsonl(books.ROOT / training)
        if source.endswith(".tsv"):
            for name in ("constitutions", "readings"):
                path = books.ROOT / f"quality/{name}.jsonl"
                if path.is_file():
                    selected += books.jsonl(path)
        self.assertEqual({r["document_id"] for r in selected},
                         {key for key, r in rows.items() if r["distribution"] == "default"})
        page = client.get("/books?group=default&lang=uk")
        uk = [r for r in selected if r["language"] == "uk"]
        self.assertEqual(page.context["total"], len(uk))
        self.assertEqual(page.context["words"], sum(r["words"] for r in uk))
        url = "/books/" + uk[0]["document_id"]
        self.assertIn("SHA-256 verified", client.get(url).text)
        self.assertEqual(client.get(url + "?window=6").status_code, 404)
        if source.endswith(".tsv") and (books.ROOT / "quality/sampling.tsv").is_file():
            window = client.get(url + "?window=2").context
            start = window["offsets"][1]
            text = (books.ROOT / uk[0]["clean_path"]).read_text(encoding="utf-8")
            self.assertEqual(window["sample"], text[start:start + 950])
        if (books.ROOT / "quality/reading.jsonl").is_file():
            first = books.jsonl(books.ROOT / "quality/reading.jsonl")[0]
            key = first["chunk"].rsplit(":", 1)[0]
            self.assertIn(first, client.get("/books/" + key).context["questions"])
            link = reference.resolve_link("civilization_books/READING.md", rows[key]["clean_path"], False)
            self.assertEqual(link, "/books/" + key)

    def test_collector_index_and_preview_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "civilization_books"
            (root / "revision").mkdir(parents=True)
            data = "текст <script>demo</script>".encode()
            (root / "a.txt").write_bytes(data)
            (root.parent / "outside.txt").write_bytes(data)
            row = dict(document_id="a", title="Приклад", language="uk", work_id="w",
                       words=2, distribution="default", clean_path="a.txt",
                       clean_sha256=hashlib.sha256(data).hexdigest(), source_url="javascript:alert(1)")
            rows = [row, dict(row, document_id="b", distribution="catalog"),
                    dict(row, document_id="c", clean_path="../outside.txt")]
            (root / "revision/combined.jsonl").write_text("\n".join(map(json.dumps, rows)), "utf-8")
            with mock.patch.object(books, "ROOT", root):
                page = client.get("/civilisation_books", params={"q": "приКЛАд", "page": 99})
                self.assertEqual(page.context["total"], 3)
                self.assertEqual(page.context["works"], 1)
                self.assertEqual(page.context["words"], 4)
                self.assertEqual(page.context["page"], 1)
                self.assertIn("No matching editions", client.get("/books?q=missing").text)
                body = client.get("/books/a").text
                self.assertIn("текст &lt;script&gt;", body)
                self.assertNotIn("javascript:", body)
                for key in ("b", "c"):
                    self.assertNotIn("текст", client.get("/books/" + key).text)
                (root / "a.txt").write_bytes(b"changed")
                self.assertIn("Preview withheld", client.get("/books/a").text)
                self.assertEqual(client.get("/books/missing").status_code, 404)

    def test_exercises_and_measurements(self):
        page = client.get("/vocabulary?lang=uk")
        self.assertEqual(page.status_code, 200)
        if "application" in stats()["languages"]["uk"]["types"]:
            self.assertIn("/concepts/fact?lang=uk", page.text)
        bench = client.get("/bench?lang=uk&skill=belief&kind=false_belief")
        self.assertIn("look_where", bench.text)
        self.assertIn("/?lang=uk&amp;kind=false_belief", bench.text)
        self.assertTrue(all(c["skill"] == "belief" for c in bench.context["rows"]))
        run = guide.runs()[0]
        result = client.get("/training", params={"version": run["version"], "model": run["model"]})
        self.assertIn(run["name"], result.text)
        self.assertIn(f'{run["scores"]["valid"]["accuracy"]:.1%}', result.text)
        self.assertTrue(all(r["version"] == run["version"] for r in result.context["rows"]))


class InteractiveGuide(unittest.TestCase):
    def test_release_history(self):
        response = client.get("/releases")
        self.assertEqual(response.status_code, 200)
        if len(releases.history()) > 1:
            data = response.context
            self.assertEqual(data["b"], stats()["languages"])
            self.assertTrue(data["kinds"])
            self.assertIn("working copy", response.text)
            self.assertEqual(client.get("/releases?before=unknown").status_code, 404)
            self.assertEqual(client.get("/releases?kind=__missing__").status_code, 404)
        with mock.patch.object(releases, "history", return_value={"workspace": {}}):
            self.assertIn("No usable Git history", client.get("/releases").text)

    def test_release_preserves_duplicates_and_splits(self):
        template = "- type: story\n  split: {}\n  text: same\n"
        with mock.patch.object(releases, "read", return_value=template.format("train") * 2
                               + template.format("probe")):
            rows = releases.records.__wrapped__("test", "uk", "story")
        self.assertEqual(rows[("train", "", "", "same")], 2)
        self.assertEqual(rows[("probe", "", "", "same")], 1)

    def test_map_both_directions(self):
        forward = client.get("/dependencies?item=food&depth=1&lang=en")
        self.assertIn(("food", "eat", "needs"), forward.context["edges"])
        self.assertIn('data-node="eat"', forward.text)
        self.assertIn('class="map-level"', forward.text)
        reverse = client.get("/dependencies?item=eat&direction=users&depth=1")
        self.assertIn(("eat", "food", "needs"), reverse.context["edges"])
        prime = client.get("/dependencies?item=SOMEONE&direction=users&depth=1")
        self.assertTrue(any(edge[2] == "prime" for edge in prime.context["edges"]))
        self.assertEqual(client.get("/dependencies?item=missing_id").status_code, 404)
        self.assertEqual(client.get("/static/dependencies.js").status_code, 200)

    def test_temporary_scenario(self):
        original = set(library().scenarios)
        for base in lesson.STARTERS:
            form = client.get("/learn", params={"base": base})
            self.assertEqual(form.context["source"], lesson.starter(base))
        draft = lesson.starter("hide_find").replace("thing_or_food", "food")
        page = client.get("/learn", params={"source": draft})
        result = page.context["result"]
        self.assertFalse(result["findings"])
        self.assertTrue(result["props"] and result["text"])
        self.assertIn('download="my_hide_find.yaml"', page.text)
        for invalid in (draft.replace("my_hide_find", "hide_find"), draft.replace("agent: A", "agent: Z"),
                        draft.replace("action: hide", "action: missing"), "<script>alert(1)</script>"):
            page = client.get("/learn", params={"source": invalid})
            self.assertTrue(page.context["result"]["findings"])
            self.assertNotIn("download=", page.text)
            self.assertNotIn("<script>alert", page.text)
        self.assertEqual(set(library().scenarios), original)

    def test_benchmark_inventory(self):
        page = client.get("/bench?lang=en&skill=chat")
        self.assertEqual(page.context["inventory"], dict(version="7.0.0", cases=1194,
                                                         checks=2818, unique=2804, skills=72))
        self.assertIn("Benchmark v7.0.0", page.text)
        self.assertIn("30 cases · 30 checks", page.text)
        self.assertIn("Reply to the last turn", page.text)
        self.assertIn("76 cases · 173 checks", client.get("/bench?lang=fr").text)
        convert = client.get("/bench?lang=uk&skill=data_convert").text
        self.assertIn("10 cases · 10 checks", convert)
        self.assertIn("Expected block · tsv", convert)
        self.assertIn("· order: rows, keys", convert)
        self.assertIn("Continue the text", client.get("/bench?lang=uk").text)

    def test_different_benchmark_versions(self):
        files = {"bench": {"one": None, "two": None}}
        runs = [dict(name=name, commit=name) for name in files["bench"]]
        key = ("uk", "uk.look_where", "Де?")
        old = {key: dict(answer="one", passed=False, skill="belief")}
        new = {key: dict(answer="two", passed=True, skill="belief", text="same", bench_version="2.0.0")}
        with (mock.patch.object(answers, "archives", return_value=files),
              mock.patch.object(guide, "runs", return_value=runs),
              mock.patch.object(answers, "outputs", side_effect=[old, new]),
              mock.patch.object(answers, "prompts", return_value={"uk.look_where": "same"})):
            page = client.get("/answers?outcome=flip")
            self.assertIn("Different benchmark versions", page.text)
            self.assertIn("Benchmark unversioned", page.text)
            self.assertIn("Benchmark v2.0.0", page.text)
            self.assertNotIn("Pass / fail changed", page.text)
            self.assertTrue(page.context["rows"][0]["verified"])
            self.assertFalse(page.context["rows"][0]["flip"])

    def test_answer_pairs(self):
        files = {"bench": {"one": None, "two": None}}
        runs = [dict(name=name, commit=name) for name in files["bench"]]
        left = {("uk", "uk.a", "q1"): dict(answer="one", passed=False, skill="belief"),
                ("uk", "uk.a", "q2"): dict(answer="two", passed=True, skill="belief"),
                ("uk", "uk.b", "q1"): dict(answer="one", passed=True, skill="reason")}
        right = {("uk", "uk.b", "q1"): left[("uk", "uk.b", "q1")],
                 ("uk", "uk.a", "other"): left[("uk", "uk.a", "q2")],
                 ("uk", "uk.a", "q1"): dict(answer="three", passed=True, skill="belief")}
        with (mock.patch.object(answers, "archives", return_value=files),
              mock.patch.object(guide, "runs", return_value=runs),
              mock.patch.object(answers, "outputs", side_effect=[left, right]),
              mock.patch.object(answers, "prompts", side_effect=[{"uk.a": "same", "uk.b": "x"},
                                                                {"uk.a": "same", "uk.b": "y"}])):
            page = client.get("/answers?case=uk.a&skill=belief&outcome=flip")
            self.assertEqual(page.context["shared"], 1)
            self.assertEqual(page.context["skipped"], 1)
            self.assertEqual(page.context["passed"], [0, 1])
            self.assertEqual(page.context["rows"][0]["y"]["answer"], "three")
        with mock.patch.object(answers, "archives", return_value={}):
            self.assertIn("No archived outputs", client.get("/answers").text)

    def test_saved_outputs(self):
        for mode in answers.archives():
            response = client.get("/answers", params={"mode": mode})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.context["examples"], mode == "samples")
            self.assertLessEqual(len(response.context["rows"]), 15)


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

    def test_contrast(self):
        from nsm.core.contrast import DOMAINS, binding, panels
        from nsm.core.contrast.read import validate
        self.assertIn("/generate/contrast", self.get("/generate"))
        for domain in (*DOMAINS, "journal", *panels.PLANS, *binding.TASKS):
            split = "probe" if domain == panels.HELD else "valid"
            url = f"/generate/contrast?lang=uk&domain={domain}&seed=7&split={split}"
            page = client.get(url)
            self.assertEqual(page.status_code, 200)
            self.assertIn("answer changes", page.text)
            self.assertIn("same answer", page.text)
            self.assertIn("/concepts/", page.text)
            self.assertIn("Multi-turn chats", page.text)
            for pair in page.context["pairs"]:
                for side in ("left", "right"):
                    row = pair[side]
                    self.assertEqual(row["split"], split)
                    self.assertEqual(row["family"], page.context["family"])
                    validate("uk", row["messages"])
        for domain in ("dependency", "visit", "space", "circuit"):
            expected = {"polarity_first_wins", "polarity_winner"} if domain == "dependency" else {"exclude"}
            for split in ("valid", "probe"):
                page = client.get(f"/generate/contrast?lang=uk&domain={domain}&seed=7&split={split}")
                axes = {p["axis"] for p in page.context["pairs"]}
                self.assertEqual(axes & expected, expected if split == "probe" else set())
        for bad in ("lang=unknown", "domain=other", "split=foreign",
                    "domain=panel-combined&split=valid", "domain=panel-combined&split=train"):
            self.assertEqual(client.get("/generate/contrast?"+bad).status_code, 404)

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
        # not said, but said concepts stand on it («young» is said by the
        # people records since they grew)
        become = self.get("/concepts/become?lang=en")
        self.assertIn("Foundation gap", become)
        self.assertIn("Cards standing on this one", become)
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



TABLE = "| name | age |\n|---|---|\n| Оля | 34 |"
CSV = "```csv\nname,age\nОля,34\n```"


def texts(page: str, lang: str) -> list[str]:
    """The record texts of a page, unescaped."""
    return [html.unescape(t) for t in re.findall(f'<div class="text" lang="{lang}">(.*?)</div>', page, re.S)]


def pres(page: str) -> list[str]:
    return [html.unescape(t) for t in re.findall(r'<pre class="text"[^>]*>(.*?)</pre>', page, re.S)]


class RecordText(unittest.TestCase):
    """Record text is shown as it is: every character, escaped, unwrapped."""

    def test_record_text_is_the_released_text(self):
        for kind in kinds.RECORDS:
            with self.subTest(kind=kind):
                page = client.get(f"/?lang=uk&kind={kind}")
                self.assertEqual(page.status_code, 200)
                expected = [r["text"] for r in records("uk") if r["type"] == kind][:PER_PAGE]
                self.assertEqual(texts(page.text, "uk"), expected)

    def test_html_is_escaped_and_tags_filter(self):
        rows = [dict(type="structured", split="train", text="<table>\n<tr><th>name</th></tr>\n</table>",
                     tags=["structured:convert", "to:html_table"]),
                dict(type="structured", split="train", text=TABLE + "\n> Скільки років Олі?\n< 34",
                     tags=["structured:read"])]
        with mock.patch("explorer.app.records", return_value=rows):
            page = client.get("/?lang=uk").text
            self.assertIn("&lt;table&gt;", page)
            self.assertNotIn("<table>\n<tr>", page)
            self.assertEqual(texts(page, "uk"), [r["text"] for r in rows])
            self.assertIn('<select name="tag"', page)
            self.assertIn("<option>to:html_table</option>", page)
            only = client.get("/?lang=uk&tag=structured:read").text
            self.assertEqual(texts(only, "uk"), [rows[1]["text"]])
            # the chat view: the table in a <pre>, the question as prose
            self.assertIn(TABLE, pres(only))
            self.assertIn("Скільки років Олі?", only)
        with mock.patch("explorer.app.records", return_value=[{**r, "tags": []} for r in rows]):
            self.assertNotIn('<select name="tag"', client.get("/?lang=uk").text)

    def test_record_text_does_not_wrap(self):
        css = (reference.ROOT / "explorer/static/explorer.css").read_text(encoding="utf-8")
        rule = re.search(r"^\.text \{([^}]*)\}", css, re.M).group(1)
        for part in ("white-space: pre;", "overflow-x: auto;", "tab-size: 8;"):
            self.assertIn(part, rule)

    def test_blocks(self):
        message = f"Ось дані:\n{TABLE}\nСкільки рядків?\n{CSV}\n  indented\n\tand a tab\nКінець."
        parts = blocks.split(message)
        self.assertEqual("\n".join(p.text for p in parts), message)
        self.assertEqual([p.block for p in parts], [False, True, False, True, False])
        self.assertEqual(parts[3].text, CSV + "\n  indented\n\tand a tab")
        # a fence holds its empty lines and runs to its closing fence of the same length
        self.assertEqual(blocks.split("````\na\n\n```\n````\nb"),
                         [blocks.Part(True, "````\na\n\n```\n````"), blocks.Part(False, "b")])
        self.assertEqual(blocks.split("name,age\nОля,34"), [blocks.Part(True, "name,age\nОля,34")])
        board = "Ось поле:\n3 X O X\n2 . X O\n1 . O .\n  1 2 3\nЧий хід?"
        self.assertEqual([p.block for p in blocks.split(board)], [False, True, False])
        code = "число = 25\nif число % 2 == 0:\n    print(1)\nelse:\n    print(2)"
        self.assertEqual(blocks.split(code), [blocks.Part(True, code)])
        line = "Точки на прямій:\n   A    B\n|----|----|"
        self.assertEqual([p.block for p in blocks.split(line)], [False, True])
        self.assertEqual(blocks.split('[{"name": "Оля"}]'), [blocks.Part(True, '[{"name": "Оля"}]')])
        for prose in ("Оля, Тарас і Ліна.", "Їй 3,5 року.", "Він сказав: «так».", "А я ж?", "1 + 6 =",
                      "[12:38] Оля: Привіт!\n[12:39] Тарас: Привіт!"):
            self.assertEqual(blocks.split(prose), [blocks.Part(False, prose)], prose)

    def test_bench_block_item(self):
        case = dict(id="data_convert_1", skill="data_convert", related=["structured"], novelty="a fixture",
                    text=TABLE, checks=1,
                    ask=[dict(q="Запиши цю таблицю як CSV.",
                              block=dict(format="csv", order=["rows"], text="name,age\nОля,34"))])
        data = dict(available=["uk"], counts={"data_convert": 1}, inventory=guide.inventory(),
                    rows=[case], checks=1)
        with mock.patch.object(guide, "benchmarks", return_value=data):
            page = client.get("/bench?lang=uk").text
        self.assertIn('id="data_convert_1"', page)
        self.assertIn("Expected block · csv", page)
        self.assertIn("order: rows", page)
        self.assertIn("name,age\nОля,34", pres(page))
        self.assertEqual(texts(page, "uk"), [TABLE])

    def test_answers_blocks(self):
        files = {"bench": {"one": None, "two": None}}
        runs = [dict(name=name, commit=name) for name in files["bench"]]
        key = ("uk", "uk.data_convert_1", "Запиши цю таблицю як CSV.")
        left = {key: dict(answer=CSV, passed=True, skill="data_convert", text=TABLE, bench_version="5.0.0")}
        right = {key: dict(answer="```csv\nname;age\nОля;34\n```", passed=False, skill="data_convert",
                           text=TABLE, bench_version="5.0.0")}
        with (mock.patch.object(answers, "archives", return_value=files),
              mock.patch.object(guide, "runs", return_value=runs),
              mock.patch.object(answers, "outputs", side_effect=[left, right])):
            page = client.get("/answers").text
        found = pres(page)
        self.assertIn(TABLE, found)                           # the prompt
        self.assertIn(CSV, found)                             # run A
        self.assertIn(right[key]["answer"], found)            # run B
        self.assertIn('<span class="ok">Pass</span>', page)
        self.assertIn('<span class="bad">Fail</span>', page)


class GenerateRecords(unittest.TestCase):
    def test_every_type_and_language(self):
        for kind in kinds.RECORDS:
            with self.subTest(kind=kind):
                page = client.get(f"/generate/records?type={kind}&seed=7&n=1")
                self.assertEqual(page.status_code, 200)
                for code in page.context["codes"]:
                    self.assertTrue(texts(page.text, code) or code in page.context["missing"], code)
        self.assertEqual(client.get("/generate/records?type=hide_find").status_code, 404)

    def test_seed_languages_and_verdict(self):
        url = "/generate/records?type=clock&lang=uk&lang=en&seed=7&n=2"
        page = client.get(url)
        self.assertEqual(page.context["codes"], ["en", "uk"])
        self.assertEqual([len(texts(page.text, c)) for c in ("en", "uk")], [2, 2])
        self.assertEqual(page.text, client.get(url).text)      # the seed reproduces it
        self.assertNotIn("Validator", page.text)
        checked = client.get(url + "&check=1")
        self.assertEqual(checked.context["findings"], {"en": (), "uk": ()})
        self.assertIn('<span class="ok">clean</span>', checked.text)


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
