"""python -m unittest nsm.test_docs

The docs show what the corpus is, so their examples must be the corpus:

- a `text` block is records of `datasets/` — records apart by a blank
  line, a record cut short by a line «…» — each part found as it is in
  some language's train, valid or probe text. A change whose release
  comes in a pull request of its own (NSM_RELEASE_PENDING=1, which CI
  sets when a pull request leaves `datasets/` alone) may show examples
  that release will make: those not found yet are named and skipped,
  and the release's pull request checks them;
- a `yaml` block is lines of the packs, the languages, the concepts or
  the lexicon: each of its lines, its comment left out, is a line of
  some YAML file in `nsm/` («…» stands for lines left out);
- a `python` block runs;
- a `bash` block calls modules that exist;
- every relative link leads to a file, and its #anchor to a heading
  there.

Blocks of other kinds (a directory tree, a plain listing) are not
examples and go unchecked. The proposals are a record of what was
planned, so `docs/proposals/` is left as it was written.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from nsm.core.realize import Language

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", ROOT / "datasets" / "README.md",
        *sorted((ROOT / "docs").glob("*.md"))]
# the languages the datasets hold; a language added waits for its
# release while one is pending (NSM_RELEASE_PENDING=1)
LANGS = tuple(c for c in Language.available()
              if (ROOT / "datasets" / c).is_dir() or not os.environ.get("NSM_RELEASE_PENDING") == "1")
# a fenced block ends at a line of its own fence: a four-backtick example
# holds a record whose answer is a three-backtick block whole
BLOCK = re.compile(r"^(`{3,})(\w*)\n(.*?)^\1$", re.S | re.M)
CUT = re.compile(r"^\s*(?:\.\.\.|…)\s*$", re.M)
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
# the change's datasets come in a pull request of their own, after it
RELEASE_PENDING = os.environ.get("NSM_RELEASE_PENDING") == "1"


def flat(text: str) -> str:
    return " ".join(text.split())


def blocks(path: Path, kind: str) -> list[str]:
    return [body for _, tag, body in BLOCK.findall(path.read_text("utf-8")) if tag == kind]


def anchor(heading: str) -> str:
    """GitHub's anchor of a heading: lower case, punctuation gone,
    spaces to hyphens."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    text = BLOCK.sub("", path.read_text("utf-8"))
    return {anchor(h) for h in re.findall(r"^#+ (.+)$", text, re.M)}


class Blocks(unittest.TestCase):
    def test_a_longer_fence_holds_an_inner_one(self) -> None:
        doc = ("Text.\n\n````text\n> Write it as CSV.\n< ```csv\nname,age\nKate,34\n```\n````\n\n"
               "```bash\npython -m nsm\n```\n")
        self.assertEqual(BLOCK.findall(doc), [
            ("````", "text", "> Write it as CSV.\n< ```csv\nname,age\nKate,34\n```\n"),
            ("```", "bash", "python -m nsm\n")])
        self.assertEqual(BLOCK.sub("", doc), "Text.\n\n\n\n\n")


class Examples(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # one record per item, «\0» between: a part never spans two records
        cls.corpus = {
            code: "\0".join(flat(r) for part in ("train", "valid", "probe")
                            for r in (ROOT / "datasets" / code / f"{part}.txt")
                            .read_text("utf-8").split("\n\n"))
            for code in LANGS}
        cls.yaml_lines = {flat(line.split(" #")[0]) for path in (ROOT / "nsm").rglob("*.yaml")
                          for line in path.read_text("utf-8").splitlines()}

    def test_text_examples_are_records(self) -> None:
        pending = []
        for path in DOCS:
            for body in blocks(path, "text"):
                for record in re.split(r"\n\s*\n", body.strip()):
                    parts = [flat(p) for p in CUT.split(record) if p.strip()]
                    found = any(all(p in self.corpus[c] for p in parts) for c in LANGS)
                    if not found and RELEASE_PENDING:
                        pending.append(f"{path.name}: {record[:60]}")
                        continue
                    with self.subTest(path=path.name, record=record[:60]):
                        self.assertTrue(found, f"not a record of datasets/: {record}")
        if pending:
            print(f"\n{len(pending)} examples wait for the release:", *pending,
                  sep="\n  ", file=sys.stderr)
            self.skipTest(f"{len(pending)} examples wait for the release")

    def test_yaml_examples_are_sources(self) -> None:
        for path in DOCS:
            for body in blocks(path, "yaml"):
                for line in body.splitlines():
                    said = flat(line.split(" #")[0])
                    if said and not CUT.fullmatch(said):
                        with self.subTest(path=path.name, line=said):
                            self.assertIn(said, self.yaml_lines,
                                          f"no YAML file of nsm/ has the line «{said}»")

    def test_python_examples_run(self) -> None:
        for path in DOCS:
            for body in blocks(path, "python"):
                with self.subTest(path=path.name, code=body[:60]):
                    run = subprocess.run([sys.executable, "-c", body], cwd=ROOT,
                                         capture_output=True, text=True, encoding="utf-8")
                    self.assertEqual(run.returncode, 0, run.stderr)

    def test_commands_name_modules(self) -> None:
        for path in DOCS:
            for body in blocks(path, "bash"):
                for module in re.findall(r"python -m ([\w.]+)", body):
                    with self.subTest(path=path.name, module=module):
                        self.assertIsNotNone(importlib.util.find_spec(module), module)

    def test_links_resolve(self) -> None:
        for path in DOCS:
            text = BLOCK.sub("", path.read_text("utf-8"))
            for target in LINK.findall(text):
                if re.match(r"\w+:", target):           # http:, mailto:
                    continue
                file, _, mark = target.partition("#")
                into = (path.parent / file).resolve() if file else path
                with self.subTest(path=path.name, link=target):
                    self.assertTrue(into.exists(), f"no file {file}")
                    if mark and into.suffix == ".md":
                        self.assertIn(mark, anchors(into), f"no heading #{mark} in {into.name}")


if __name__ == "__main__":
    unittest.main()
