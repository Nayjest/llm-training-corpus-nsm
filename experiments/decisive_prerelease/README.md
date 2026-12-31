# The pre-release check: the decisive-words training changes at S, M and L

A check, not a study. It trains the release recipe once at each size, seed 0, with every
training change of the decisive-words pilot (#570) on together. It sets each run against
the release's own run at the same size and seed. It says whether the changes move the main models enough to see on one
seed, and in which direction, before they go into a release.

## What is trained

**The control** is the release that is being trained now, not a run of this launch:
- `qwen3-{s,m,l}-c-e10` at seed 0, datasets 0.35.0, decoder `vg2.1`;
- ten text epochs with the early learning-rate boost, the full book pass, rotated access,
  instructions, contrast families, then the chat phase.

**The arms**, `qwen3-{s,m,l}-c-e10-decisive`, are those configs with three keys more and nothing
else changed:

| key | what it does |
|---|---|
| `[data] whole = true` | **TOK**: the decisive words the marks point at kept whole, at the same 8,192 tokens |
| `[data] pretend_per = 8` | **MORE**: pretend's one-word contrasts, 8 false values a fact instead of 2 |
| `[targets] decision_weight = <λ>` | **DW**: the decision token of each contrast answer weighted λ times, for the whole run |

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
- **Nothing else changes.** Marks, deterministic kernels, the composition probe and
  pre-registration change no model. Determinism stays off, as in the release.
- **Base commit:** main at `eb6d014c` (#567, 11:18 on 31 December), with the code of
  #511 (marks), #558 (determinism), #559 (probe), #561 (pre-registration) and #570 (the
  pilot) merged in. #567 makes dependency families train by default, so the release must have the same
  generation and training code. **Before the launch:** take the release's `git.commit`
  from its `run.json` and check that `git diff <it> eb6d014c -- nsm training datasets`
  is empty. Otherwise build this branch again on that commit.

## The reading rule

Written before the launch. Every difference is **this run − the release's run**, at the
same size and seed 0.

**Per size:**
- the bench 7.0.0 total (2,818 checks), in the chat template;
- the bench by skill (72 skills);
- valid and probe, exact answers, chat layout.

**The noise bound.** Two seeds of one recipe differ by about √2·sd. A difference inside
±2·√2·sd is counted as **no detectable change**; one outside it, as a change in that
direction.
- The sds are the three-seed spreads of the release recipe at 0.26.0
  (`experiments/confirm_sat/results/*-base`).
- The bench sds there were on 977 checks. On bench 7.0.0's 2,818 they are scaled by
  √(2818 / 977) = 1.70, as sampling noise grows.

| size | bench sd (977 checks) | scaled to 2,818 | bound on the bench total | valid sd | bound on valid | probe sd | bound on probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| S | 9.5 | 16.1 | ±46 | 0.08 | ±0.23 | 0.12 | ±0.35 |
| M | 21.7 | 36.9 | ±104 | 0.74 | ±2.09 | 1.05 | ±2.96 |
| L | 14.6 | 24.8 | ±70 | 0.50 | ±1.42 | 0.24 | ±0.68 |

**A skill** is reported with its difference, and is flagged only when both are true:
- it moves by more than 2·√(2·p·(1 − p)·n), the binomial bound for a skill of n checks
  at the release's share p;
- it moves the same way at all three sizes.

**Agreement across sizes:**
- whether the total's sign, and valid's and probe's, is the same at S, M and L;
- a change that shows at one size only is reported as that, not as a finding.

**What it can say:**
- "no detectable change" at every size;
- "a change at S/M/L, the same way at all three";
- "mixed".

One seed cannot say more. A change outside the bound at all three sizes is worth a
seeded study before the changes go into a release.

## Running it

The owner launches it. The smoke goes first.

```bash
python -m training.cloud up experiments/decisive_prerelease/smoke.yml     # one machine, three smoke runs, cap $0.60
python -m training.cloud up experiments/decisive_prerelease/launch.yml    # three machines, one a size, cap $3
```

**The smoke must show, for each size:**
- the run reads the `-whole` tokenizer, the release's train split (no pool in `run.json`) and the marks of `d0.35.0-x1`;
- `targets:` prints placed decision tokens, the extra pretend records among them;
- the train rows log `decision_share`;
- the chat phase runs and logs it too;
- `summary.json` has `composition` and `bench_chat`;
- `record.json` and the final weights come home.

**The launch:**
- 3 runs: S, M and L, seed 0, one GPU each (an RTX 3090, 3090 Ti or 4090).
- About 1, 1.4 and 2 hours: training, the chat phase and the bench.
- About $1.5; capped at $3, `max_hours` 4.

`run.py` trains one size, resuming a lost run, benches it in the chat template, and
brings home the run folder and its final weights for later benches.
