# The pre-release check: the decisive-words training changes at S, M and L

A check, not a study. It trains the release recipe once at each size, seed 0, with every
training change of the decisive-words pilot (#570) on together. It sets each run against
the release's own run at the same size and seed. It says whether the changes move the
main models enough to see on one seed, and in which direction, before they go into a
release.

## What is trained

**The control** is the release study's vg2.1 run at each size, not a run of this launch:
- the `stock` chat, with no weight averaging;
- the ten-epoch C recipe, seed 0, datasets 0.35.0, the digit-split 8K tokenizer;
- one book pass, rotated access, instructions and contrast families;
- launched from `164ab57c`; the archive is `codex/vg21-finalists-035` at `b4798d84`,
  `experiments/final035`;
- 858, 888 and 918 correct of bench 6.0.0's 2,098 checks at S, M and L.

Main has since moved to vg3 (#586). This check stays on vg2.1, the decoder its control
was trained with.

**The arms**, `qwen3-{s,m,l}-c-e10-decisive`, are those configs with three keys more and
nothing else changed:

| key | what it does |
|---|---|
| `[data] whole = true` | **TOK**: the 521 decisive words the marks point at kept whole, at the same 8,192 tokens. The release's tokenizer splits 386 of them; this one splits none. |
| `[data] pretend_per = 8` | **MORE**: pretend's one-word contrasts, 8 false values a fact instead of 2: 620 records more in each of the four languages with pretend's grammar |
| `[targets] decision_weight = 48` | **DW**: the decision token of each contrast answer weighted 48 times, for the whole run |

- **λ = 48, by the gradient-share rule.** D96 (λ 96 on 0.30.0's four-fold pool) kept the
  clip to 4% of steps, with the decision tokens at 1.8% of the loss. λ is scaled so they
  carry the same share here. The count is contrast answers per million trained
  characters, each record counted as often as an epoch reads it:

  | | answers | characters | per million |
  |---|---:|---:|---:|
  | D96: 0.30.0, ×4 pool, the one-pass records read 4 times | 45,756 | 499.1 M | 91.7 |
  | 0.35.0's release train, read once | 20,622 | 140.9 M | 146.4 |
  | the same with MORE's records (`pretend_per = 8`) | 25,582 | 141.3 M | 181.1 |

  λ = 96 × 91.7 / 181.1 = 48.6, taken as 48.
- **The same train records.** With `[targets]` and no `[data] pool`, a run trains on
  the release's own train split, as the release does. It reads the marks from the
  one-fold pool `d0.35.0-x1`, which holds that split first; `pool = 1` itself would add
  about 1% more stories. MORE's extra records are the only records added.
- **The same code otherwise.** The branch is the control's commit `164ab57c`, with the
  code of the following merged in:
  - #511 (marks);
  - #558 (determinism);
  - #559 (the probe);
  - #561 (pre-registration);
  - #570 (the pilot).

  With the three keys off, they change no model; the probe only adds an evaluation set.
  Determinism stays off, as in the release.
- **The harness differs, the recipe does not.** The release study replayed the trainer's
  batches in its own harness, with the trainer's loss, optimizer, clipping and learning
  rates, and skipped validation. This check runs the trainer itself. Both answer the
  bench through `bench.generate_chat` with the same prompts.

## The reading rule

Written before the launch. [`compare.py`](compare.py) applies it. Every difference is
**this run − the release's run**, at the same size and seed 0.

**What is compared, per size:**
- **The bench total.** Bench 6.0.0's 2,098 checks in the chat template, greedy. They
  are the checks the control answered. Bench 7.0.0 grades them the same; its 720 extra
  checks have no control answers. The control's answers are graded again here, and give
  its stored scores.
- **The bench by skill**, 66 skills.

**What is reported, not compared:** valid, probe and the composition probe. The release
study's harness skipped validation, so they have no control.

**The noise bound.** Two seeds of one recipe differ by about √2·sd. A difference inside
±2·√2·sd counts as **no detectable change**; one outside it, as a change in that
direction.
- The sd is the three-seed spread of the bench total at each size
  (`experiments/confirm_sat/results/*-base`, 977 checks).
- It is scaled to 2,098 checks by √(2098 / 977) = 1.47, as sampling noise grows.
- The equal-weight mean of the three sizes, the release study's own score, gets the
  bound of a mean of three.

| | sd (977 checks) | sd (2,098) | bound |
|---|---:|---:|---:|
| S | 9.5 | 14.0 | ±40 |
| M | 21.7 | 31.7 | ±90 |
| L | 14.6 | 21.5 | ±61 |
| mean of the three | | 13.6 | ±38 |

**A skill** is reported with its difference at each size. It is flagged only when both
are true:
- it moves by more than 2·√(2·p·(1 − p)·n) at every size, the binomial bound for a skill
  of n checks at the release's share p;
- it moves the same way at all three sizes.

**Across sizes:** whether the sign of the total is the same at S, M and L. A change that
shows at one size only is reported as that, not as a finding.

**What it can say:**
- "no detectable change" at every size;
- "a change at S, M and L, the same way at all three";
- "mixed".

One seed cannot say more. The release study's own pick, vg3 over vg2.1, was +22 on the
mean, inside this bound. A change outside the bound at all three sizes is worth a
seeded study before the changes go into a release.

## Running it

The owner launches it. The smoke goes first.

```bash
python -m training.cloud up experiments/decisive_prerelease/smoke.yml     # one machine, three smoke runs, cap $0.60
python -m training.cloud up experiments/decisive_prerelease/launch.yml    # three machines, one a size, cap $3
python -m experiments.decisive_prerelease.compare                         # when the results are home
```

Launch from a checkout with `training/pools/d0.35.0-x1` and its marks and codes drawn.
Otherwise the packer draws them at home first, in about 25 minutes.

**The smoke must show, for each size:**
- the run reads `bpe8k-de-en-es-fr-pl-uk-whole-d0.35.0-chat-digits`;
- it trains on the release's train split (no `pool` in `run.json`) and reads the marks
  of `d0.35.0-x1`;
- `targets:` prints placed decision tokens, `pretend:text` and `pretend:world` among
  them, none left out;
- the train rows of both phases log `decision_share`;
- `summary.json` has `composition` and `bench_chat` (2,098 checks);
- `record.json` and the final weights come home.

**The launch:**
- 3 runs: S, M and L, seed 0, one GPU each (an RTX 3090, 3090 Ti or 4090).
- About 1, 1.4 and 2 hours: training, the chat phase and the bench.
- About $1.5; capped at $3, `max_hours` 4.

`run.py` trains one size, resuming a lost run, and benches it in the chat template. It
brings home the run folder and its final weights for later benches.
