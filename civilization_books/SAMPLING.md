# Text sampling and cleanup

The first sample was drawn after commit `c62f16c4` reached the PR branch.
It included all 291 files in [training](quality/training.jsonl) and all
12 files in [study](quality/study.jsonl). The separate local check of
84 catalog-only editions does not count towards these results.

## How to repeat the inspection

The random seed was `11525818000823561994`. Five starts per document
were drawn independently, allowing overlap. This gives short books the
same representation as long ones. The [offsets](quality/sampling.tsv)
record the repeat run on the cleaned files. Join by `document_id` and
verify the SHA-256 digest of the bytes before decoding as UTF-8. Each
offset is a zero-based Python string index. Inspect `text[i:i+950]`.
All 1,515 windows were screened for residual markup and unusual
concentrations of symbols or isolated letters.

The shorter reading sample covered 50 distinct files. It combined five
random training files per language, all study files and all 13 additions,
with overlaps counted once. The last column identifies the start of
each 165-character excerpt inspected in this sample. Its value is 300
characters into the first window. For changed texts the offsets refer
to the repeat run. The first run used the same seed.

## Findings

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

The full-file scan still matches a fictional email exchange and a licensing
discussion in Doctorow, and a web abbreviation and a social media handle
in Wrench. These occur in the body of the works. A chemistry inequality also resembles an HTML tag. The repeat run
flagged three of the 1,515 windows. A numerical comparison, a logic
diagram and a list of cathedral dates accounted for all three.
They require context. Some textbook exercises refer to figures that the
plain-text edition omits.

The scan checks the integrity of the files and a sample of their content.
It cannot rule out every OCR error, broken reference or missing passage.
The [coverage review](COVERAGE.md) describes the scope of the editions.
