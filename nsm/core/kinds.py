"""Every record type that is no story, by name, in one order. The lists
of them that `python -m nsm`, the releases, `nsm.validate`, the concept
count and the tests keep come from here, so a new type is added to one
list; `test_kinds` checks that each has its check and its concepts.

`ONE_PASS` types draw nothing from the run. Their module's `records(lang)`
gives (record, text) pairs, and `concepts.IDS` what a record says, so its
layer. A type may also expose `iter_records(lang)` in the same order so
`--each` can stop after the requested number of pairs, and
`marks(lang, record, text)`: what the generator knows of a record's text
that the text does not say (`corpus.Mark`), which `build` asks for only
when training wants marks (docs/extending.md#marks). `arithmetic`,
`words` and `meaning` are one pass too but built their own way, and a
`talk` is drawn like a story."""

ONE_PASS = ("clock", "calendar", "explain", "science", "measure", "geography", "history", "grid",
            "shape", "numbers", "logic", "relation", "sequence", "mind", "episode", "predict", "steps",
            "estimate", "people", "propername", "figure", "game", "program", "spelling",
            "unknown", "followup", "form", "symbolic", "hello", "known", "about", "conversation",
            "translate", "application", "pretend", "vocabulary", "access", "transfer",
            "instruct", "structured")
RECORDS = ("arithmetic", *ONE_PASS, "words", "talk", "meaning")

# These have their own grammars, replay checks and family splitters.
# The release takes complete groups, never independent one-pass records.
GROUPED = ("dialogue", "branch", "contrast", "roles", "guided", "composed", "lesson")
