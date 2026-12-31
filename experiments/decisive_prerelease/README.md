# The pre-release check: the decisive-words training changes at S, M and L

A check, not a study. It trains the release recipe once at each size, seed 0, with every
training change of the decisive-words pilot (#570) on together. It sets each run against
the release's own run at the same size and seed. It says whether the changes move the
main models enough to see on one seed, and in which direction, before they go into a
release.

## What is trained

**The control** is the release itself, not a run of this launch:
- launch `2026-12-31_110852`, tag `full035`;
- `training/configs/qwen3-{s,m,l}-c-e10.toml` at seed 0, with no training overrides;
- datasets 0.35.0, decoder vg2.1, the tokenizer `bpe8k-de-en-es-fr-pl-uk-d0.35.0-chat-digits`;
- from `f68406de` (#569), which comes before #567 made dependency families train by default.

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
- **The same code otherwise.** The branch is the release's commit `f68406de`, with the
  code of the following merged in:
  - #511 (marks);
  - #558 (determinism);
  - #559 (the probe);
  - #561 (pre-registration);
  - #570 (the pilot).

  With the three keys off, they change no model; the probe only adds an evaluation set.
  Determinism stays off, as in the release.
- **The same launch.** [`launch.yml`](launch.yml) is the release's own
  `training/cloud-full035.yml`, with the arms' configs and the tag `pre035`. Only two
  settings differ:
  - its budget is $1.50, against the release's $1.00 (below);
  - its dashboard port is 8837, since the release's watcher serves 8836.

## The reading rule

Written before the launch. [`compare.py`](compare.py) applies it. Every difference is
**this run − the release's run**, at the same size and seed 0.

**Before any number,** `compare.py` checks that the two runs' configs differ only in
`whole`, `pretend_per`, `[targets]`, the name and the tag.

**What is compared, per size:**
- **The bench total.** Bench 6.0.0's 2,098 checks in the chat template, greedy
  (`python -m training.bench <run> --chat` on each of the six runs, at this branch or at
  `f68406de`: the same bench).
- **The bench by skill.**
- **The final valid and probe accuracy** (`result` in `run.json`).

**What is reported, not compared:** the composition probe, which the release's code does
not run.

**The noise bound.** Two seeds of one recipe differ by about √2·sd. A difference inside
±2·√2·sd counts as **no detectable change**; one outside it, as a change in that
direction.
- The sds are the recipe's three-seed spreads at each size
  (`experiments/confirm_sat/results/*-base`).
- The bench's sd was measured on 977 checks. It is scaled to 2,098 by √(2098 / 977) =
  1.47, as sampling noise grows.
- The equal-weight mean of the three sizes gets the bound of a mean of three.

| | bench sd (977 → 2,098) | bound on the bench total | bound on valid | bound on probe |
|---|---:|---:|---:|---:|
| S | 9.5 → 14.0 | ±40 | ±0.23 pp | ±0.35 pp |
| M | 21.7 → 31.7 | ±90 | ±2.09 pp | ±2.96 pp |
| L | 14.6 → 21.5 | ±61 | ±1.42 pp | ±0.68 pp |
| mean of the three | 13.6 | ±38 | | |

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

One seed cannot say more. A change outside the bound at all three sizes is worth a
seeded study before the changes go into a release.

## Result

Launch `2026-12-31_142544`, run by the guide session from `8aa5d7a3` without the smoke. All
six runs were benched with `training.bench --chat` on one GPU. The output of `compare.py`
is in [results/compare.txt](results/compare.txt); the release's side, as compared, is in
`results/release-{s,m,l}.json`.

| size | bench, ours − release (bound) | valid (bound) | probe (bound) |
|---|---|---|---|
| S | 829 − 839 = −10 (±40) | 41.43 − 42.41 = −0.98 pp (±0.23) | 40.20 − 41.25 = −1.05 pp (±0.35) |
| M | 893 − 893 = 0 (±90) | 47.17 − 47.15 = +0.03 pp (±2.09) | 43.58 − 43.39 = +0.20 pp (±2.96) |
| L | 906 − 938 = −32 (±61) | 49.73 − 53.56 = −3.83 pp (±1.42) | 45.52 − 48.90 = −3.38 pp (±0.68) |
| mean | −14.0 (±38) | | |

**By the rule: mixed.** The changes bring no gain and cost L held-out accuracy. By this
check, the three changes together should not go into the release as they are.
- **The bench:** no detectable change at any size, nor on the mean. The signs differ
  (−, 0, −).
- **Valid and probe:** worse at S and L, unchanged at M.
  - The bounds come from seeds that scored near 83%, while these runs score 41–54%, so
    they may be too tight here. S's −1 pp may be noise at this scale.
  - L's −3.8 and −3.4 pp are past even M's looser bounds.
- **Skills:** none is flagged. Three move the same way at every size without passing their
  bounds:
  - belief +2, +14, +8 of 112;
  - chat −3, −13, −10 of 120;
  - yaml −4, −10, −7 of 60.
- **Which change costs L** is not known: all three were on together.

**The changes were on:**
- every run read the whole-word tokenizer and the release's own split;
- 51,108 decision tokens were placed;
- the decision tokens carried 2.2% of the loss in the text phase (D96: 1.8%) and 8.3% in
  chat.

**What they cost:**
- 1.9% more steps (34,060 against 33,411) and 1.7% more tokens.
- 2,566 more train records: MORE's 2,480, and 86 I have not traced.
- Training took 1,562, 2,262 and 4,185 seconds against the release's 1,608, 2,177 and
  3,833, on different hosts.

**The composition probe,** which the release does not run, gave the rule's answer to every
record, in both layouts and at every size.

## The ablation

The all-three L lost 3.8 pp of valid and 3.4 pp of probe. [`ablation.yml`](ablation.yml)
trains L three more times, seed 0, each run the release's `qwen3-l-c-e10` with one change
only. The launch settings are those of `launch.yml`; the tag is `pre035-abl`.

| config | its one change |
|---|---|
| `qwen3-l-c-e10-dw` | `[targets] decision_weight = 48` on the release's tokenizer |
| `qwen3-l-c-e10-whole` | `[data] whole = true` |
| `qwen3-l-c-e10-more` | `[data] pretend_per = 8` |

- **λ stays at 48,** the all-three value. By the gradient-share rule DW alone would take
  about 60, since without MORE's records there are 146.4 contrast answers per million
  characters, not 181.1. At 48 its decision tokens carry about a fifth less of the loss
  than in the all-three run.
- **On the release's tokenizer,** a decision whose word splits weights the word's first
  piece: ` П` of «Печиво», ` Co` of "Cookies". All 41,188 decisions are placed; none is
  left out.

**The rule,** written before its runs. [`ablation.py`](ablation.py) applies it, with L's
bounds: bench ±61, valid ±1.42 pp, probe ±0.68 pp, and the binomial bound for a skill.
- **What is compared:** each run against the release's L and against the all-three L, on
  the bench, valid, probe, and the three skills that moved the same way at every size
  (belief, chat, yaml).
- **What costs L its valid and probe:** the change whose run falls past both bounds
  against the release's L.
  - One such run names that change.
  - More than one names each of them.
  - None means the cost comes only with the changes together, or is the seed's.
- **What carries belief:** a change whose run gains belief against the release's L past
  its binomial bound. If none passes, the largest gain is reported as that, not as a
  finding.

### Result of the ablation

Launch `2026-12-31_162409`, run by the guide session from `aeff94d5` on three RTX 3090s,
for about $0.91. The three runs were benched with `training.bench --chat` on one GPU. The
output of `ablation.py` is in [results/ablation.txt](results/ablation.txt).

Each run against the release's L (bench 938, valid 53.56, probe 48.90):

| L with | bench (±61) | valid (±1.42 pp) | probe (±0.68 pp) | belief of 112 (±15) |
|---|---|---|---|---|
| DW alone | 918 (−20) | 52.81 (−0.75) | 48.88 (−0.02) | −3 |
| TOK alone | 975 (+37) | 52.24 (−1.32) | 49.02 (+0.13) | −2 |
| MORE alone | 957 (+19) | 52.57 (−0.98) | 47.80 (**−1.09**) | +2 |
| all three | 906 (−32) | 49.73 (**−3.83**) | 45.52 (**−3.38**) | +8 |

**By the rule:**
- **No single change costs L its valid and probe.** No run falls past both bounds. MORE
  alone falls past the probe's bound only. By the rule, the cost comes only with the
  changes together, or is the seed's.
  - Each change alone loses 0.75–1.32 pp of valid, inside the bound. The three losses add
    up to 3.05 pp, near the all-three's 3.83. That fits three small costs that add up, but
    one seed cannot tell this from noise.
  - Each single-change run beats the all-three on valid and probe, past both bounds.
- **No change carries belief.** None passes its bound. The largest gain is MORE's, +2 of
  112; the three together gained +8.
- **The bench:** no change is detectable against the release. TOK alone scored the most of
  the five L runs, 975, and beat the all-three past the bound (+69); against the release
  it is +37, inside the bound. Chat and yaml moved by 0 to −5, inside their bounds.

**What each change costs in steps:** DW none (33,411, the release's), TOK 1.7% (33,970: the
whole-word tokenizer cuts the same text into more tokens), MORE 0.3% (33,502). Training took 3,788, 3,991
and 3,768 seconds against the release's 3,833, on different hosts.

## Running it

The owner launches it. The smoke goes first.

```bash
python -m training.cloud up experiments/decisive_prerelease/smoke.yml     # one machine, three smoke runs, cap $0.40
python -m training.cloud up experiments/decisive_prerelease/launch.yml    # three machines, one a size, cap $1.50
python -m training.bench <run id> --chat                                  # each of the six runs, when home
python -m experiments.decisive_prerelease.compare <the release's training/runs> training/runs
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
- `summary.json` has `composition`;
- the run and its final weights come home.

**The launch:**
- 3 runs: S, M and L, seed 0, one GPU each (an RTX 3090, 3090 Ti or 4090).
- The release study timed the text and chat phases of this recipe at 23, 36 and 62
  minutes on RTX 3090s. With preparation, evaluation, boot and pulls a machine needs
  about 1, 1.2 and 1.7 hours.
- That is about $1.1 at `max_price` 0.31. The decision weight's loss adds a little, so
  the cap is $1.50; `max_hours` 3 caps each machine.
