# Civilization books

The [base collection](quality/training.jsonl) supplies training text.
Starting with dataset 0.29.0, releases also select a versioned
[constitutional supplement](CONSTITUTIONS.md). From 0.31.0 they add
[Spanish and Ukrainian readings](READINGS.md). The
[evaluation files](quality/held.jsonl) and [reading questions](quality/reading.jsonl)
are reserved for scoring. See the [revision notes](REVISIONS.md) and
[sampling record](SAMPLING.md) for quality checks.

The [attribution table](quality/attribution.tsv) keeps the source credits,
edition, translators, links, license information and processing notes for
these document IDs. The source notices in [partners/pl/notices](partners/pl/notices/)
are keyed by document ID. These notices and the OpenStax preface are
attribution material only.

## Spanish and Ukrainian readings

Keep the [edition credits](quality/attribution.tsv), source URLs, licenses
and notices with these selections. The [paragraph table](quality/readings.tsv)
and [selection notes](READINGS.md) document omissions and transformations.

- OpenStax, Rice University. The credits for the pinned Spanish editions
  include the contributors and free access links for [statistics](notices/es-stat.txt),
  [precalculus](notices/es-precalc.txt) and physics
  [I](notices/es-phys1.txt), [II](notices/es-phys2.txt) and [III](notices/es-phys3.txt).
  The selected revisions carry [CC BY 4.0](notices/CC-BY-4.0.txt).
- CREAF, Open Book Publishers, the Ukrainian digital history project,
  Oleksii Molchanovskyi, the authors of *Педагогіка вищої школи* and the
  Ukrainian citation guide supply the other CC BY 4.0 selections.
  The [lesson credits](notices/digital-history.tsv) list individual
  authors, translators, original lessons and DOIs.
- The Spanish Python tutorial uses the [PSF terms and copyright notices](notices/python.txt).

## Base editions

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

## Additional editions

See the [original targets](civilization_books.md), [coverage review](COVERAGE.md),
[reading guide](READING.md), [sampling results](SAMPLING.md) and
[edition catalog](quality/catalog.tsv). Only the training manifests selected
by the release supply optimizer targets. Other texts under study/ have their
own [study index](quality/study.jsonl) and are excluded by default.
Catalog-only entries have an empty clean path. There is no bulk inclusion
of downloads, unreviewed archive uploads or local caches.

Keep each text with its credit in [attribution.tsv](quality/attribution.tsv),
including the original title, creators, source, applicable license and
changes. Rights vary by territory and edition. The texts were converted
to UTF-8, and selections omit material such as navigation, figures,
tables, notes and source boilerplate as specified for each edition.
Modern introductions, third-party illustrations and facsimiles are not
included in the historical additions. Online transcriptions are credited
through their source pages. Project Gutenberg editions retain the
historical text without the site's header and footer.

The selected Creative Commons texts retain their respective licenses.
Attribution is required. NC restricts use to noncommercial purposes and
SA requires applicable share-alike terms for distributed adaptations.
The conditions are per work. No endorsement is implied. See the linked
license texts and their warranty disclaimers. The study collection
includes personal accounts of war, displacement, disability and loss.
Consider privacy and the risk of reproducing personal details before
any reuse.

The Hurricane Ian case consists of historical U.S. National Weather
Service discussions and a post-event critique, with the original dates.
The URLs for all six sources appear in its training entry. The case
omits current advisories, illustrations, seals and third-party material.
See the [NWS information policy](https://www.weather.gov/disclaimer).

## Changes and attributions

See the [source notes](quality/source_notes.tsv) for edition-specific
notes in the source language, [German word edits](quality/edits-de.tsv),
[Shevchenko sources](quality/shevchenko.tsv) and the [Franko collation](quality/franko.tsv).
The source notices, catalog and editorial notes are outside the text inputs.

The ABC of EU Law by Klaus-Dieter Borchardt, European Union, 2023,
is reproduced in selected translations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
EU & ME, European Commission, Directorate-General for Communication,
is reused with credit to the European Union under the notices on the
linked national editions and [Decision 2011/833/EU](https://eur-lex.europa.eu/eli/dec/2011/833/oj/eng).
Only selected narrative sections are included. Images, exercises,
navigation and ancillary matter were removed. The publications reflect
their dates of issue. These selections carry no endorsement by the EU.
