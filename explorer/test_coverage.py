"""Keep Explorer discoverable as the repository grows.

    python -m unittest explorer.test_coverage

Use the generator registry, Git index and public routes as independent sources.
The checks need only dataset metadata, never a release rebuild or model files.
"""

import subprocess
import unittest
from functools import cache
from html.parser import HTMLParser
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

import yaml
from fastapi.testclient import TestClient

from explorer import guide, reference
from explorer.app import app, library, stats
from nsm.__main__ import UK_ONLY
from nsm.core import kinds

client = TestClient(app)


class Page(HTMLParser):
    """Read the actual links and fragment targets after Jinja rendering."""

    def __init__(self, path):
        super().__init__()
        response = client.get(path)
        if response.status_code != 200:
            raise AssertionError(f"{path} returned {response.status_code}")
        self.links = set()
        self.ids = set()
        self.sections = set()
        self.feed(response.text)
        self.close()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.add(values["id"])
        if tag == "h2":
            self.sections.add(values.get("id", ""))
        if tag == "a" and "href" in values:
            self.links.add(values["href"])


@cache
def document(path):
    return Page("/read/" + path)


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Page("/guide")

    def test_document_index(self):
        root = reference.ROOT
        # A source archive has no index. In a checkout include tracked files
        # even when a new directory is missing from reference.PATTERNS.
        if (root / ".git").exists():
            tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "*.md"], cwd=root)
            paths = [PurePosixPath(p) for p in tracked.decode().split("\0") if p]
            public = {str(p) for p in paths if p.name not in ("CLAUDE.md", "AGENTS.md")
                      and not any(part.startswith(".") for part in p.parts)}
            missing = public - reference.documents().keys()
            self.assertFalse(missing, f"Missing from explorer/reference.py PATTERNS or sparse checkout: {sorted(missing)}")
        for path in reference.documents():
            with self.subTest(path=path):
                self.assertTrue(reference.doc_url(path) in self.index.links, f"/guide must list {path}")

    def test_reader_sections(self):
        broken = []
        for path in reference.documents():
            page = document(path)
            for section in page.sections:
                if not section or "#" + section not in page.links:
                    broken.append(f"{path} → missing reader navigation for #{section}")
            for link in page.links:
                target = urlsplit(link)
                if target.scheme or target.netloc or not target.fragment:
                    continue
                if target.path and not target.path.startswith("/read/"):
                    continue
                dest = unquote(target.path.removeprefix("/read/")) or path
                if dest not in reference.documents() or unquote(target.fragment) not in document(dest).ids:
                    broken.append(f"{path} → {link}")
        self.assertFalse(broken, "Broken Explorer section links:\n" + "\n".join(sorted(broken)))

    def test_record_types(self):
        languages = stats()["languages"]
        released = {k for info in languages.values() for k in info["types"]}
        expected = set(kinds.RECORDS) | UK_ONLY | (released - library().scenarios.keys())
        for kind in sorted(expected):
            with self.subTest(kind=kind):
                hint = f"Link {kind} in /guide and check type_doc in explorer/guide.py"
                self.assertTrue("type-" + kind in self.index.ids, hint)
                url = guide.type_doc(kind)
                self.assertTrue(url and url in self.index.links, hint)
                target = urlsplit(url)
                path = unquote(target.path.removeprefix("/read/"))
                self.assertTrue(path in reference.documents(), hint)
                if target.fragment:
                    self.assertTrue(unquote(target.fragment) in document(path).ids, f"{hint}: {url}")
                for code, info in languages.items():
                    if info["types"].get(kind):
                        link = f"/?lang={code}&kind={kind}"
                        self.assertTrue(link in self.index.links, f"Missing released examples for {kind} in {code}")

    def test_scenario_targets(self):
        page = Page("/packs")
        for prefix, entries in [("scenario", library().scenarios), ("action", library().actions)]:
            missing = {f"{prefix}-{key}" for key in entries} - page.ids
            self.assertFalse(missing, f"Check pack_sources and packs.html for missing targets: {sorted(missing)}")

    def test_public_pages(self):
        # The Graph subnavigation is shared. Ask without a question avoids
        # loading the knowledge base. Detail pages need an ID and are linked
        # from their own collection. Hidden compatibility aliases stay hidden.
        routes = {path for path, methods in app.openapi()["paths"].items()
                  if "get" in methods and "{" not in path}
        links = self.index.links | Page("/graph/ask").links
        missing = routes - {urlsplit(link).path for link in links}
        self.assertFalse(missing, f"Link public pages from Guide or Graph navigation: {sorted(missing)}")

    def test_bench_cases(self):
        for path in sorted((reference.ROOT / "bench/cases").glob("*.yaml")):
            code = path.stem
            with self.subTest(language=code):
                self.assertIn(code, guide.case_languages(), f"Expose {path.name} in the Bench language filter")
                page = Page("/bench?lang=" + code)
                cases = yaml.safe_load(path.read_text(encoding="utf-8"))
                missing = {case["id"] for case in cases} - page.ids
                self.assertFalse(missing, f"Missing /bench?lang={code} case anchors: {sorted(missing)}")
