"""python -m unittest nsm.test_shared

Shared records (nsm/shared.py) are the records: the same as built anew,
built once, and a caller that changes its list changes no other's. After
`stop` every call builds anew.
"""

from __future__ import annotations

import unittest
from unittest import mock

from nsm import shared
from nsm.core import chatfacts, clock, names
from nsm.core.realize import Language


class Shared(unittest.TestCase):

    def setUp(self):
        built = mock.patch.dict(shared._BUILT, clear=True)
        built.start()
        self.addCleanup(built.stop)
        self.addCleanup(shared.stop)
        self.lang = names.marked(Language.load("en"))

    def test_the_same_records_built_once(self):
        anew = clock.records(self.lang)
        with mock.patch.object(clock, "records", mock.Mock(side_effect=clock.records)) as own:
            shared.start()
            first, again = clock.records(self.lang), clock.records(self.lang)
            shared.stop()
            self.assertEqual(own.call_count, 1)
        self.assertEqual(first, anew)
        first.clear()
        self.assertEqual(again, anew)

    def test_each_call_has_its_own(self):
        shared.start()
        hello, form = chatfacts.records(self.lang, "hello"), chatfacts.records(self.lang, "form")
        self.assertNotEqual(hello, form)
        self.assertNotEqual(clock.records(self.lang), clock.records(names.marked(Language.load("es"))))

    def test_after_stop_the_module_has_its_own_function(self):
        own = clock.records
        shared.start()
        shared.start()                       # two test modules of one process
        self.assertIsNot(clock.records, own)
        shared.stop()
        self.assertIs(clock.records, own)


if __name__ == "__main__":
    unittest.main()
