"""python -m unittest training.test_forms

`form_of` reads a story's form from its markup alone: on records copied
from the datasets, and in every language at the shares
`nsm.core.forms.LAYOUTS` draws them."""

from __future__ import annotations

import unittest
from collections import Counter

from nsm.core.forms import LAYOUTS
from nsm.core.kinds import RECORDS
from training import data
from training.common import records
from training.forms import form_of, from_table

TABLE = """На початку:
| Хто | Що |
|---|---|
| Роксана | Вісім телефонів |
| Афанасія | Чотири телефони |
Афанасія дала Роксані ще два телефони.
> Хто дав Роксані ще два телефони?
< Афанасія.
> Можеш сказати, скільки телефонів у Роксани?
< Десять телефонів.
> У кого більше телефонів: у Роксани чи в Афанасії?
< У Роксани."""

EXAMPLES = {
    "table": TABLE,
    "listed": """Mrs. Champ had a book.
1. Mrs. Champ hid it. That is why Janita did not see it. She did not know where it was.
2. Janita looked for it for a long time.
> Who looked for the book for a long time?
< Janita.""",
    "asked_first": """> For what reason was Lilla Klimek afraid? Read the text and answer the question.
Lilla was alone. She thought, “Something bad might happen.” So she was afraid.
< Because Lilla thought, “Something bad might happen.”""",
    "titled": """Abram Powe and Raymond
Powe was alone and thought that something bad could happen, and so he was afraid.
> Do you know why Powe was afraid?
< Because Powe thought that something bad could happen.""",
    "lines": """“Mr. Carreras, I looked for the book for a long time!”
“Kia, I hid it.”
> Can you say who hid the book?
< Mr. Carreras.""",
    "plain": """Adela had a book. She hid it.
> Who hid the book?
< Adela.""",
}


class Forms(unittest.TestCase):
    def test_examples(self) -> None:
        for form, text in EXAMPLES.items():
            self.assertEqual(form_of(text), form, text)

    def test_an_answer_only_the_table_holds(self) -> None:
        self.assertTrue(from_table(TABLE, "Вісім телефонів."))   # «вісім» is only in a cell
        self.assertFalse(from_table(TABLE, "У Роксани."))        # the text names her too
        self.assertFalse(from_table(TABLE, "Десять телефонів."))

    def test_every_language_at_the_drawn_shares(self) -> None:
        drawn = {f: n / sum(LAYOUTS.values()) for f, n in LAYOUTS.items()}
        for lang in ("en", "es", "pl", "uk"):
            kinds = data.types(lang)
            found = Counter(form_of(t) for t in records(lang, "valid")
                            if kinds.get(t.strip(data.NL)) not in RECORDS)
            stories = sum(found.values())
            for form in ("titled", "asked_first", "listed"):
                with self.subTest(lang=lang, form=form):
                    share = found[form] / stories
                    # Only a scene that can be told step by step is listed,
                    # so its drawn share is an upper bound.
                    low = 0 if form == "listed" else drawn[form] / 2
                    self.assertTrue(low < share < drawn[form] * 1.5, (share, drawn[form]))
            self.assertTrue(found["table"], lang)


if __name__ == "__main__":
    unittest.main()
