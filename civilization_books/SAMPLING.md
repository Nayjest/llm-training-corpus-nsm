# Sampling and text integrity

## Spanish and Ukrainian selections for dataset 0.31.0

In [readings index](quality/readings.jsonl) order, the [sampling table](quality/sampling.tsv)
adds five 950-character windows per file, using one Python
`random.Random(3012)` instance and `randint(0, characters - 950)`.
Offsets count Unicode characters from zero in the cleaned LF file.
See the [overlap checks](READINGS.md#text-and-attribution).

## Constitutional texts in dataset 0.29.0

The [sampling table](quality/sampling.tsv) adds five 950-character
windows per text for the 76 training and three study editions in the
[supplement](CONSTITUTIONS.md). In document ID order, each start is
drawn with replacement using Python `random.Random(2900)` and
`randint(0, characters - 950)`. These offsets support review. The
checks and manual readings reported below cover the base collection.

## Base collection

The [sampling table](quality/sampling.tsv) covers all 454 texts across
the five manifests. The SHA-256 digest is over the bytes of each LF file.
Join on document_id, verify the digest and decode as UTF-8. Offsets are
zero-based Unicode character positions. Each of the five columns gives
the start of a 950-character window. Random starts were drawn with
replacement using Python random.Random(1464878462642) in manifest order,
after selecting the short reading sample. The offsets are authoritative.

The 2,270 windows were screened for residual markup, unusual symbol
density and isolated letters. The shorter reading sample covered 61
documents. It combined all held files, five random training files per
language, up to four further random additions per language, and the two
Ukrainian replacement texts. Overlaps count once. The last column locates
these excerpts, 300 characters into the first window.

The inspection found a misencoded French ligature in German prose,
publisher matter in two evaluation texts, a table rendered with box
characters and eleven chapter-end reference lists. They were corrected
or removed before remeasurement. The final window scan flagged three
cases. Chemistry notation, a French accented word before a closing quote
and a logic diagram accounted for all three.

All files passed SHA-256, UTF-8, NFC, control-character and exact
duplicate checks. No normalized paragraph of at least 110 source
characters was found in both active sets after collapsing whitespace
and lowercasing. The work-ID split also separates editions. Unmarked
quotations, paraphrases, occasional transcription errors and exercises
requiring missing illustrations remain possible.

The findings below refer to the earlier 303-file collection at
commit c62f16c4. Its initial random seed was 11525818000823561994.

## Earlier inspection of the first PR expansion

Full-file checks complemented the windows. They looked for invalid
UTF-8, normalization issues, duplicate files, repeated lines, download
notices, web addresses, image credits and formatting artifacts. The
review found seven files to edit.

| Source | Action |
|---|---|
| Burton, volume X | Removed indexes and the comparative table. Kept the prose in Appendix II and the close of the volume. |
| OpenStax, Chemistry 2e | Removed click prompts, web addresses, bare parenthetical references and repeated exercise banners. |
| Lesia Ukrainka, Лісова пісня | Joined spaced letters in speaker labels and one verb. Preserved verse lines. |
| Wrench and coauthors | Removed a credit fragment for a missing image. |
| Wilson and Menla Jyab | Collapsed redundant spaces. |
| Claude Bernard | Corrected a single transcription error. |

The earlier full-file scan matched a fictional email exchange and a licensing
discussion in Doctorow, and a web abbreviation and a social media handle
in Wrench. These occur in the body of the works. A chemistry inequality also resembles an HTML tag. The earlier repeat run
flagged three of the 1,515 windows. A numerical comparison, a logic
diagram and a list of cathedral dates accounted for all three.
They require context. Some textbook exercises refer to figures that the
plain-text edition omits.

The scan checks the integrity of the files and a sample of their content.
It cannot rule out every OCR error, broken reference or missing passage.
The [coverage review](COVERAGE.md) describes the scope of the editions.
