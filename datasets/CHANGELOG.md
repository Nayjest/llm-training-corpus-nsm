# Changelog of the datasets

The newest version comes first. `python -m nsm.release` takes it from
here and writes it into `stats.json` and `README.md`, with the sha256 of
every file. A pull request that changes `datasets/` adds a version here
before it runs the release, and CI checks the step
(`python -m nsm.version --since <base>`):

- **major** when the format changes: the files, how a record is laid
  out, the splits;
- **minor** when a record changes: any file of a language's folder;
- **patch** when only the metadata changes: `stats.json`, `README.md`.

Each version is tagged `datasets-v<version>` in git.

## 0.1.0 — 2026-12-10

The first version: the datasets as they were after
[#239](https://github.com/Nayjest/llm-training-corpus-nsm/pull/239).
English, Spanish, Polish and Ukrainian, seed 0, up to 25,000 unique
stories per language from 38 packs, the other record kinds, and in
Ukrainian the dictionary records. 38,147 records in English, 38,150 in Spanish, 38,183
in Polish and 43,028 in Ukrainian, split into `train`, `valid` and
`probe`.
