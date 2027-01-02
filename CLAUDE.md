# CLAUDE.md

A synthetic corpus in English, French, German, Polish, Spanish and Ukrainian, generated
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
- A run id (`<date>_<name>_d<version>_s<seed>`) is not unique by itself:
  it names the recipe and the decoder's version, not the rest of the code.
  Before training, make sure no run of another config has the same id, and
  give a new one its own with `--tag` or `tag:` (training/README.md#run-ids).
  A change that makes old checkpoints compute something else raises the
  decoder's version in `common.DECODERS` (training/README.md#decoder-versions).
- Text must sound the way a native speaker would say it. Related things are named together, a person's consecutive actions are linked with a conjunction (і, й, та), and a repeated noun is replaced with a pronoun or dropped (PRINCIPLES 12–15). Not «На столі лежала слива. На столі лежала книжка», but «На столі лежали слива й книжка».

## Commands

```bash
python -m nsm --lang uk --types figure --print 4    # show records
python -m nsm.diff                                  # sample output against origin/main
NSM_RELEASE_PENDING=1 python -m nsm.check --fast    # all checks except the release
python -m nsm.release                               # rebuild datasets/
python -m training.cloud up my.yml                  # train on rented vast.ai GPUs
python -m training.cloud instances                  # anything still rented?
```

On Windows, set `PYTHONIOENCODING=utf-8` and `PYTHONPATH=.`.

## Workflow

1. Code changes and the rebuilt `datasets/` go in separate PRs, code
   first. A code PR passes `nsm.check` with `NSM_RELEASE_PENDING=1`; a
   datasets PR passes it without.
   A datasets PR first adds a version to `datasets/CHANGELOG.md`
   (minor when a record changes, patch when only `stats.json` or
   `README.md` do), then runs the release; CI checks it with
   `python -m nsm.version --since <base>`.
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
7. Train on rented GPUs with `training.cloud` ([its README](training/cloud/README.md)),
   not by hand. `VAST_API_KEY` is in `training/.env` of the checkout you run
   from. Run independent experiments as several machines of one launch
   (`machines`), not one after another. When done, `python -m training.cloud
   instances` must list nothing of yours: `down` destroys what is left.
8. GitHub Actions minutes are paid. Open a pull request as a draft while
   you still push to it, and mark it ready for review once it is done:
   CI does not run on drafts. Put small docs fixes together in one pull
   request. A pull request that changes only `training/` or
   `experiments/` gets pyflakes alone; run their tests yourself.

## Experiments

Training experiments serve the goal, plan and rules in
[experiments/README.md](experiments/README.md): read it before you design
a run. In short:

- Train from generators, not small fixed pools. Split by a hash of a
  canonical key, sorted for symmetric inputs. A new recipe of more than one
  epoch of the release reads a fresh pool that keeps every type's share
  ([docs/data-supply.md](docs/data-supply.md)), and a generator's fresh
  pass must pass `python -m nsm.validate --fresh 1`.
- Report steps to 90% on at least 512 held-out records, with 3 seeds and
  every phase's steps counted. A claim of transfer needs a scrambled
  control.
- A PR names the plan item it advances and adds what it found to the
  findings there. A detour that advances no plan item needs the owner's
  approval first.
