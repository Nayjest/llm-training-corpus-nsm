"""Verify the new composed pairs reach the ordinary mixture with intact replies."""
from collections import Counter
import unittest

from nsm import cancellation_release, release
from nsm.core.realize import Language
from training import data, tokenizer


class CancellationPacking(unittest.TestCase):
    def test_training_targets(self):
        tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.36.0-chat-digits")
        expected = Counter()
        records = []
        for lang in Language.available():
            items = []
            held = release.Held.of(Language.load(lang))
            release.add_groups(items, cancellation_release.groups(lang, 0), held)
            texts = {i.text: i.type for i in items if release.split_of(i, held) == "train"}
            records.extend(data.encode(tok, lang, "train", texts, list(texts)))
            expected.update(text.rsplit("\n< ", 1)[1] for text in texts)
        rows = data.mixed(data.fitting(data.training_sources(records, False), 512), {})
        self.assertEqual(len(rows), 1512)
        for layout in ("corpus", "chat"):
            seq, _, mask = data.packed(rows, 512, data.eos_id(tok), 7, 0, tok,
                                       {layout: 1.0}, answer_only=True)
            actual = Counter()
            for tokens, flags in zip(seq.tolist(), mask.tolist(), strict=True):
                buf = []
                for token, flag in zip(tokens + [-1], flags + [0], strict=True):
                    if flag:
                        buf.append(token)
                    elif buf:
                        actual[tok.decode(buf, skip_special_tokens=True).strip()] += 1
                        buf = []
            self.assertEqual(actual, expected, layout)