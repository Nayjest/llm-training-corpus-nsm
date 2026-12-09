# CLAUDE.md

A synthetic corpus in English, Spanish, Polish and Ukrainian, generated
without any LLM. Read [README](README.md), [PRINCIPLES](PRINCIPLES.md)
and [Extending](docs/extending.md) before changing generation.

## Rules

- Generation uses no LLM and only the Python standard library.
- Answers are computed from the world state. The validator must be able
  to answer every question again from the text alone.
- Language data lives in `nsm/langs/<code>/*.yaml`. Python code never
  branches on a language code.
- A new record type is registered in `nsm/core/kinds.py`;
  `nsm.test_kinds` fails until everything it needs exists.
- Story states and feelings are declared in packs (`state` and `pred`
  records), not in Python.
- Code, comments, docs and PR texts are in English. Generated texts use
  an adult, plain register.
- Text written by hand (bench cases, examples in docs, a new template)
  reads as a native speaker would say it. Take train's words, not its
  sentences: things that are together come in together, a person's next
  action is joined with «і / й», and a repeated noun becomes a pronoun or
  goes (PRINCIPLES 12–15). Not «Біля Софії лежала слива. Книжка лежала
  біля Софії», but «На столі лежала слива й книжка».
- Never commit `tiny_nsm_ua/.env`, `tiny_nsm_ua/storage/`,
  `nsm/lexicon/data/vesum.txt.bz2` or `.idea/`.

## Commands

```bash
python -m nsm --lang uk --types figure --print 4    # show records
python -m nsm.diff                                  # sample output against origin/main
NSM_RELEASE_PENDING=1 python -m nsm.check --fast    # all checks except the release
python -m nsm.release                               # rebuild datasets/
```

On Windows, set `PYTHONIOENCODING=utf-8` and `PYTHONPATH=.`.

## Workflow

1. Code changes and the rebuilt `datasets/` go in separate PRs, code
   first. A code PR passes `nsm.check` with `NSM_RELEASE_PENDING=1`; a
   datasets PR passes it without.
2. A refactor does not change generated text: `python -m nsm.diff`
   prints "the output is the same".
3. Before opening a PR, read the changed records and answer their
   questions from the text alone.
4. A change to what readers see (format, layout, size) and any design
   choice need the owner's approval: leave such a PR unmerged.
5. A PR that touches generation shows Ukrainian and English records
   copied from real output; if the text changes, the same record before
   and after.
6. Other sessions push to main: rebase before merging.
