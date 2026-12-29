# Revised reading collection

[Scope and totals](COVERAGE.md) · [Edition catalog](quality/catalog.tsv) · [Source notices](NOTICE.md) · [Sampling](SAMPLING.md)

## Spanish and Ukrainian selections for dataset 0.31.0

The [readings](READINGS.md) add ten independent work groups. Each
selection retains the boundaries between its source sections. The two
extra indexes are pinned separately in the release metadata.

## Constitutional texts in dataset 0.29.0

The [supplement](CONSTITUTIONS.md) adds 76 training files to the 252
base files. It leaves the base index, held files and questions unchanged.
The measurements below describe the earlier collection on its own.

## Base collection and language budgets

An addition is one edition, chapter selection or volume. The 151 additions contribute 10,097,933 words and 141 additional work identifiers. Four new editions are held out. The remaining 147 are available to the sampler. The last three columns use the active training collection, including retained earlier editions. The token counts include the closing token per chunk.

| Language | Added files | Added words | Training files | Available targets | Maximum copies drawn |
|---|---:|---:|---:|---:|---:|
| de | 34 | 2,273,036 | 33 | 5,438,668 | 1 |
| en | 0 | 0 | 61 | 12,550,674 | 1 |
| es | 48 | 2,889,188 | 48 | 6,720,013 | 2 |
| fr | 18 | 1,456,274 | 36 | 8,267,178 | 1 |
| pl | 28 | 2,472,258 | 41 | 8,804,282 | 1 |
| uk | 23 | 1,007,177 | 33 | 3,856,187 | 2 |

The [draw audit](quality/draws.tsv) uses seed 0, the six-language tokenizer and an illustrative budget of 480 million NSM targets before replacement. The 5% request allows up to 24 million book targets. Balancing all languages at the smallest feasible quota gives **11,074,351 targets**, equivalent to 2.31% of that reference budget. The share of actual training targets depends on packing. Requests of 10% and 30% hit the same capacity limit. No model quality was measured here.

## Selection

- [Training](quality/training.jsonl) contains the pilot sources. [Held](quality/held.jsonl) contains complete work groups for scoring. Both use the same format. Eligibility and status are checked before tokenization.
- [Historical](quality/historical.jsonl) includes old spelling, older translations and editions requiring further review. [Extended](quality/extended.jsonl) retains supplementary works and specialized material. [Study](quality/study.jsonl) keeps noncommercial and share-alike editions separate.
- Multiple editions and translations share a book ID. The sampler also shares a quota across the 26 Pérez Galdós texts, across Franko story volumes and across a group of his verse collections. These extra quotas reduce concentration from prolific authors. They do not change the work ID used to split evaluation.
- The active selection includes historical authors. Period vocabulary, dialect and some earlier spelling survive. German edits are limited to listed words. The German editions have not all been reset to the 1996 standard.

## Ukrainian editions

[Shevchenko](clean/uk/rev-uk-shevchenko-kobzar.txt) contains 205 poems and all eight from 1840. It is a broader selection in later spelling, with a [source list](quality/shevchenko.tsv). The historic 1840 and 1876 editions are preserved separately.

[Cross-Paths](clean/uk/rev-uk-franko-stezhky.txt) follows the 1960 New York edition. Its scan skips printed pages 30–31. The corresponding 721 words come from the Leipzig edition, with spelling edits in the [collation](quality/franko.tsv). All 60 chapters are present. This is a composite reading text.

The 1879 Kaidash family edition and the Kulish Bible stay in the historical set. A later Kaidash transcription is under local review. Other additions include fiction by Chaikovskyi, Kotsiubynskyi, Stefanyk and Vasylchenko, as well as a contemporary European Commission publication in Ukrainian. See the linked sources in the catalog.
