"""python -m unittest nsm.test_edges

A record is its text and nothing around it: no space and no line break
before or after it. The datasets put one blank line between records, so
a record that ended with a line break left two, and a reader splitting
on a blank line gave the next record a leading line break: the `defrule`
records whose scene asked nothing («Слово «знайти» означає …», 0.1.0).

- every kind of record, built in every language: four of each, so each
  of the four `defrule` words is drawn;
- the committed datasets, `records.yaml` and the text of train, valid
  and probe: checked when their release is not pending, as a code pull
  request comes before it (NSM_RELEASE_PENDING=1).
"""

from __future__ import annotations

import os
import unittest

from nsm import release, shared
from nsm.__main__ import UK_ONLY, build
from nsm.core import corpus
from nsm.core.kinds import RECORDS
from nsm.core.realize import Language

RELEASE_PENDING = os.environ.get("NSM_RELEASE_PENDING") == "1"
EACH = 4
SEED = 0
PARTS = ("train", "valid", "probe")

# all the records of a type are built once for the tests that read them (nsm/shared.py)
setUpModule, tearDownModule = shared.start, shared.stop


def edged(text: str) -> bool:
    """Whether the text starts or ends with a space or a line break."""
    return text != text.strip()


def named(found: list[str]) -> str:
    """How many, and the first few."""
    return f"{len(found)} with a space or a line break at an end:\n" + "\n".join(found[:5])


class Built(unittest.TestCase):

    def test_no_record_starts_or_ends_with_a_space(self):
        found = []
        for code in Language.available():
            types = ["stories", *RECORDS, *(sorted(UK_ONLY) if code == "uk" else ())]
            found += [f"{code} {item.type} {item.word}: {item.text!r}"
                      for item in build(types, code, 0, 99, SEED, EACH) if edged(item.text)]
        if found:
            self.fail(named(found))


@unittest.skipIf(RELEASE_PENDING, "the release comes in a pull request of its own")
class Committed(unittest.TestCase):

    def test_records(self):
        found = [f"{code} {item.type} {item.word}: {item.text!r}"
                 for code in Language.available()
                 for item in corpus.load(release.OUT / code / "records.yaml")
                 if edged(item.text)]
        if found:
            self.fail(named(found))

    def test_one_blank_line_between_records(self):
        found = []
        for code in Language.available():
            for part in PARTS:
                text = (release.OUT / code / f"{part}.txt").read_text(encoding="utf-8")
                if not text.endswith("\n"):
                    found.append(f"{code}/{part}.txt: no line break at the end")
                found += [f"{code}/{part}.txt: {record!r}"
                          for record in text[:-1].split("\n\n") if edged(record)]
        if found:
            self.fail(named(found))


if __name__ == "__main__":
    unittest.main()
