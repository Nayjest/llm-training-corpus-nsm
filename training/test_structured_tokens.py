"""No structured record goes over the context (docs/proposals/formats.md §6).

All models read 512 tokens, and a longer record is dropped whole
(`data.fitting`). The generator cannot count tokens, so it caps a record
by characters (640, `schemas.yaml`). This counts the tokens of every
`structured` record of every language with the release's tokenizer, as
the corpus layout and in the chat template, and fails on one over 511,
so no record is dropped without notice.

    python -m unittest training.test_structured_tokens
"""

from __future__ import annotations

import unittest

from nsm.chat import messages_of, system_lines_for
from nsm.core import structured
from nsm.core.realize import Language
from training import common, data, tokenizer

LIMIT = 511
LANGS = ("de", "en", "es", "fr", "pl", "uk")


class Tokens(unittest.TestCase):
    def test_no_record_over_the_context(self):
        tok = tokenizer.load(tokenizer.ensure(8192, common.stats()["version"], langs=LANGS))
        longest, over = 0, []
        for code in LANGS:
            for _, text in structured.iter_records(Language.load(code)):
                counts = [len(tok.encode(text, add_special_tokens=False).ids)]
                messages = messages_of(text, system_lines_for(code))
                if messages:
                    chat = data.chat_layout_text(messages)[0]
                    counts.append(len(tok.encode(chat, add_special_tokens=False).ids))
                longest = max(longest, *counts)
                if max(counts) > LIMIT:
                    over.append(f"{code}: {max(counts)} tokens\n{text}")
        self.assertEqual(over[:3], [], f"{len(over)} records over {LIMIT} tokens; the longest has {longest}")


if __name__ == "__main__":
    unittest.main()
