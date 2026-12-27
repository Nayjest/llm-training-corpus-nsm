# Civilization books

The [training manifest](quality/training.jsonl) is the quality-filtered
index of the collection. Only the files named by `clean_path` are input
to training. Paths to raw editions and review material describe the
upstream collection and are not needed here.

The [attribution table](quality/attribution.tsv) keeps the source credits,
edition, translators, links, license information and processing notes for
these document IDs. The source notices in [partners/pl/notices](partners/pl/notices/)
are keyed by document ID. These notices and the OpenStax preface are
attribution material only.

- *Chemistry 2e* by Paul Flowers, Klaus Theopold, Richard Langley,
  William R. Robinson and [other contributors](logs/chemistry-notice.txt).
  OpenStax, Rice University. [Access for free at OpenStax](https://openstax.org/books/chemistry-2e/pages/1-introduction).
  [Source edition](https://github.com/openstax/osbooks-chemistry-bundle/tree/32c719622fbb7a0ca729cd645c1df4cf4e7d5b3a)
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The collection converted CNXML to plain text, linearized math and
  tables, simplified references, separated the preface and omitted
  graphics, captions, footnotes and four third-party exercises.
- TextGrid Repository, Digitale Bibliothek, Editura supplied
  [*Die Göttliche Komödie*](https://textgridrep.org/browse/m5s9.0)
  by Dante Alighieri, translated by Karl Witte, and
  [*Das verlorene Paradies*](https://textgridrep.org/browse/sf3j.0)
  by John Milton, translated by Adolf Böttger, under
  [CC BY 3.0 DE](https://creativecommons.org/licenses/by/3.0/de/).
  The collection extracted the body text and removed TEI markup,
  notes and illustrations.

See [training](../training/README.md#external-books) for the configs
and evaluation procedure.
