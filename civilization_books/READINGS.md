# Spanish and Ukrainian supplementary readings

The [index](quality/readings.jsonl) adds five works in each language.
The three physics volumes share one work ID and one sampling group.
The seven digital history lessons also have a single quota. The source
files contain selected explanatory paragraphs in their published language.
No new prose was generated for this selection.

## What the selection adds

| Language | Work | Primary category | Available targets |
|---|---|---|---:|
| es | [Introducción a la estadística](clean/es/es-stat.txt) | Mathematics and logic | 22,539 |
| es | Física universitaria [I](clean/es/es-phys1.txt), [II](clean/es/es-phys2.txt), [III](clean/es/es-phys3.txt) | Natural sciences | 79,387 |
| es | [Manual Polyfarming](clean/es/es-poly.txt) | Technology and practical skills | 15,801 |
| es | [El tutorial de Python](clean/es/es-python.txt) | Computing | 3,652 |
| es | [Precálculo 2ed](clean/es/es-precalc.txt) | Mathematics and logic | 18,434 |
| uk | [Польові зйомки](clean/uk/uk-obp.txt) | Technology and practical skills | 10,088 |
| uk | [Посібник з цифрової історії](clean/uk/uk-digihist.txt) | Computing and AI | 10,018 |
| uk | [Дискретна математика](clean/uk/uk-kpi.txt) | Mathematics and logic | 4,766 |
| uk | [Педагогіка вищої школи](clean/uk/uk-ped.txt) | Language and cognition | 27,966 |
| uk | [Відкритий доступ до наукових цитувань](clean/uk/uk-open.txt) | Language and cognition | 1,815 |

These are related readings in the eight [collection categories](civilization_books.md).
The Ukrainian selection still leaves natural sciences and philosophy open.
There are no changes to the evaluation works or questions.

## Measurement and release

The release writer pins this index after the [constitutional supplement](CONSTITUTIONS.md)
from version 0.31.0. Earlier releases, saved configurations and custom
manifests retain their original selection. The table compares the 0.30.0
pool with both supplements enabled using the same
`bpe8k-de-en-es-fr-pl-uk-d0.26.0-chat-digits` tokenizer, context 512 and
minimum 64 content tokens. Each usable chunk adds one closing token.

| Pool | Before | With readings | Largest group before | With readings |
|---|---:|---:|---:|---:|
| Spanish | 8,219,962 | 8,359,775 | Galdós 48.35% | 47.54% |
| Ukrainian | 3,872,540 | 3,927,193 | Franko stories 32.36% | 31.91% |
| All six languages | 49,077,451 | 49,271,917 | | |

The increase is 139,813 Spanish and 54,653 Ukrainian targets. The
five Franko groups together account for 50.05% of the resulting Ukrainian
pool. These figures describe available text before sampling. The sampler
still applies its cap to each group separately.

## Text and attribution

The [paragraph table](quality/readings.tsv) records one-based positions
and SHA-256 digests of the UTF-8 paragraphs without separators. For each
source the locator identifies a CNXML module and paragraph ID, an HTML
page, a [lesson](notices/digital-history.tsv), a lecture PDF and page,
or a one-based PDF page. The manifest records hashes of the source
downloads and each cleaned file. See [credits](quality/attribution.tsv)
for edition links, translation credits and processing notes.

Each file contains paragraphs separated by a blank line. The inclusive
one-based `section_ends` in the manifest delimit 527 sections across
1,155 paragraphs. Each section ends with one LF for tokenization.
Chunks stay inside a single module, HTML page, lesson, lecture or
standalone PDF page. Four sections fall below the measurement minimum.
There can be gaps between the selected paragraphs in a section.

Selection excluded illustrations, exercise sets, source code blocks,
page furniture and material depending on missing figures where identified.
We normalized whitespace, preserved mathematical indices in plain text
and corrected a few spacing and degree symbols. Short cross-references
and historical terminology can remain.

No paragraph of at least 110 characters matched an existing text among
the 533 local catalog files after case folding and collapsing whitespace.
No sequence of 15 words matched the 12 held files after case folding and
splitting at punctuation and whitespace. These tests can miss paraphrases.
The combined loader removed no duplicate chunks at the settings above.
