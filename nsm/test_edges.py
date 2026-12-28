"""python -m unittest nsm.test_edges

A record is its text and nothing around it: no space and no line break
before or after it. The datasets put one blank line between records, so
a record that ended with a line break left two, and a reader splitting
on a blank line gave the next record a leading line break: the `defrule`
records whose scene asked nothing («Слово «знайти» означає …», 0.1.0).

Build four records of every kind in every language, so each of the
four `defrule` words is drawn. The committed datasets are checked
separately in nsm.test_release, once the language folders are present.
"""

from __future__ import annotations

import unittest

from nsm import shared
from nsm.__main__ import UK_ONLY, build
from nsm.core.kinds import RECORDS
from nsm.core.realize import Language

EACH = 4
SEED = 0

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


if __name__ == "__main__":
    unittest.main()
