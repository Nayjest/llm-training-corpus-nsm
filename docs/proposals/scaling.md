# Proposal: how big, how long and on what data to train

Status: **draft** (2026-12-31), for the owner's approval. The law (§1)
and the planner are in place and checked blind on the runs we have.
Nothing here is a default yet.

One law, fitted on every run trained so far, predicts a recipe's answers
at any size and budget from one cheap run of that recipe:

    logit(valid answers) = level + 0.279 · ln N + 0.296 · ln D

Here N is the parameters without the embedding, D the tokens the main
phase reads, and level one number per recipe. A recipe is everything a
config sets but the model and the epochs, on one release and decoder.
We fitted the law without each recipe in turn, took the recipe's level
from its cheapest run of S size or larger, and predicted its other
cells. The predictions missed by 0.63 points of valid answers on average
(33 cells, 15 recipes, releases 0.1.0 to 0.36.0, three decoders). Staying
at the calibration run's score misses by 4.5 points. All of round 1
($6.80 of runs, §8) follows from its S run at 10 epochs within 0.6
points. The S, M and L models of datasets 0.36.0 (#601) use `vg3`, a
decoder the exponents had not seen. From their S run, the law predicts
M within 0.46 points and L within 0.50.

What it changes for the pipeline:

1. **A doubling of the model is worth a doubling of the data, and
   more than that for chat.** At L on 0.35.0 each adds about 3 points of
   valid answers, and each adds 2.5 points of probe answers (the
   combinations train never shows). On the chat bench a doubling of
   size is worth 1.6 doublings of data (§1.5). Whichever costs less GPU
   time wins. On an RTX 3090 that is size, up
   to about L. A token costs 0.9 µs of overhead whatever the size, so
   doubling S costs 1.5 times the time a token, not 2.
2. **The main model is too small for the time it trains.** The S recipe
   with skills at 30 epochs takes 148 minutes on a 3090. For the same
   minutes the law gives L at about 11.5 epochs 1.7 points more valid
   answers and 2.1 more probe answers. For the chat model, L is the
   size: XL, trained to check the law (§5), adds 1.4 points of valid
   answers at 10 epochs but nothing on the chat bench (42.46% against
   L's 42.23%), for 1.5 times the time.
3. **Repeats cost nothing we can measure, and fresh stories add
   nothing.** The law predicts as well without a repetition penalty as
   with one, up to 40 epochs. A pool of four times the stories at 40
   epochs scores the same as the release read 40 times. And 70% of the
   release's records are exhaustive kinds: every text is in it already,
   so more draws only repeat them. The corpus should grow by new
   content (new kinds, generators, words), not by more draws of the same
   generators, until a model starts to memorize: train answers above
   valid.
4. **One calibration run for each new release or decoder.** S at 10
   epochs (about 25 minutes, $0.10) gives the recipe's level. The
   planner then predicts every size and budget. `training.law` refits
   the exponents on every run as runs come in.
5. **Ask the planner before a costly run.** Run
   `python -m training.plan <run> --minutes M` or `--target X`. If the
   plan says another size or budget makes better use of the time, the
   run is not trained. A run outside the evidence is trained only to
   extend the evidence, with its prediction written down first (§5).

The project used to train the same recipe at fixed sizes for a fixed 10
epochs, and each question about size or budget cost new runs (round 1
was one such question). The law answers these questions from the runs
already trained, and every new run makes it better.

## 1. The law

### 1.1 What is fitted

`python -m training.law` reads every finished run in
[`training/runs/`](../../training/runs/), 213 of them today. It takes
one point from each run:

- **N**: the model's parameters without the embedding;
- **D**: the tokens the main phase read;
- **the answers**: exact answers of the last evaluation before the chat
  phase, on valid (held-out records of the release's own kinds) and on
  probe (the combinations train never shows, the held-out names).

A run that read less than one pass of its release is left out: such a
run is a chat phase begun from another run's weights. A run's recipe is
its config without the model, the epochs and the name, together with its
release and decoder. Seeds of one recipe, size and budget are averaged
into a cell. That gives 89 cells in 56 recipes. Fifteen recipes have
more than one size or budget, and those fit the exponents.

The tool tries three forms, each t(answers) = level + a·ln N + b·ln D,
with t the logit, ln(1 − answers) (a power law in the error) or the
answers themselves. It keeps the form whose blind check misses least.

### 1.2 The blind check

For each recipe with several cells, the law is fitted without that
recipe. The recipe's level comes from its cheapest cell with N of 4M or
more, the S size and up; smaller models fall off the law. The law then
predicts the recipe's other cells.

| | valid | probe |
|---|---:|---:|
| form kept | logit | linear |
| mean miss of the law, points | 0.63 | 1.04 |
| mean miss of staying at the calibration cell | 4.45 | 3.42 |
| cells predicted | 33 | 33 |

Round 1 on 0.35.0, predicted from S at 10 epochs (70.16), valid answers:

| cell | actual | predicted | miss |
|---|---:|---:|---:|
| S, 20 epochs | 73.71 | 74.07 | +0.36 |
| S, 40 epochs | 76.82 | 77.74 | +0.93 |
| M, 10 epochs | 74.06 | 74.17 | +0.11 |
| M, 20 epochs | 78.23 | 77.72 | −0.51 |
| L, 10 epochs | 77.84 | 78.22 | +0.38 |
| L, 20 epochs | 82.61 | 81.35 | −1.25 |

The models of datasets 0.36.0 (#601), `vg3`, from S at 10 epochs (68.83):

| cell | valid, actual | predicted | probe, actual | predicted |
|---|---:|---:|---:|---:|
| M, 10 epochs | 72.79 | 73.25 | 57.81 | 57.95 |
| L, 10 epochs | 78.08 | 77.58 | 62.38 | 61.03 |

The exponents came from other releases and mostly from another decoder
(Qwen3). So they carry over across releases, recipes and three
decoders: a recipe needs its level, not its own exponents. We checked
the forms the literature suggests, and they predict worse: the
Chinchilla sum of two power terms misses by 1.74 points, and a term for
size times data by 1.09. Muennighoff's repetition penalty for D changes
the miss by less than 0.1 points for any constant from 8 to infinity.

### 1.3 What the exponents mean

- **Valid**: at L on 0.35.0, a doubling of N adds 3.15 points and a
  doubling of D adds 3.34. Away from saturation the two are worth the
  same.
- **Probe**: each doubling adds 2.5 points, of N or of D, at any size.
- **Time**: at a fixed size, the error falls by a sixth for each
  doubling of time. Halving it takes about ten times the time. A large
  gain comes from a better recipe (a higher level), not from more
  epochs.

### 1.4 Where it is not checked

- **Sizes**: N from 4M to 60M without the embedding (XS to XL). Models
  below 4M fall off the law. XL, at 10 epochs only, came 1 point below
  the law's valid answers and 2 below its bench (§5).
- **Budgets**: D from 138M to 1.8B tokens, at least 7 tokens a
  parameter.
- **Schedule**: every run decays over its last 20% of steps. A
  different schedule is a different recipe, and it needs its own level.
- **The chat bench has a law of its own (§1.5).** It is fitted the same
  way, but only one recipe (round 1) varies the epochs.
- **Skills**: the law is in valid answers; the skills mastered, as in
  `s`, are not modelled.

### 1.5 The chat bench

`python -m training.law --metric bench` fits the same form to the chat
bench after the chat phase. It uses 41 cells of runs that asked the
bench (`training.bench <run> --chat`, or `bench: true` on the machine).
A bench version has its own checks, so each version is part of the
recipe.

    logit(bench passed) = level + 0.131 · ln N + 0.084 · ln D

- **Size steps check blind.** Eight recipes on six releases and four
  bench versions have several sizes. Predicted from their smallest size,
  the other sizes miss by 1.74 points, against 3.2 for staying.
- **Epochs rest on round 1 alone.** It is the only recipe with several
  budgets that asked the bench. Without it the epoch exponent is not
  determined, so its blind check over all cells means nothing.
- **For the chat model, size is worth more than epochs.** On valid a
  doubling of N is worth 0.94 doublings of D. On the bench it is worth
  1.6. A plan by valid answers alone overrates epochs for chat, and the
  planner prints a bench column wherever the recipe's runs asked the
  bench. At L on 0.36.0 a doubling of N adds 2.2 points of the bench, a
  doubling of the epochs 1.4.

## 2. Time and size

`training.timing` times each size on one GPU, paired. A token costs
t0 + F/P seconds, where F is the model's training FLOPs a token. The
fit on the 3090 (S, M and L, batch 32) is t0 = 0.93 µs and P = 46
TFLOP/s. On top of that, each recipe spends its own share beyond the
steps (evaluations, books, packing). The planner reads that share from
the recipe's own runs: ×1.37 for the chat recipe of round 1, ×3.3 for
the S recipe with skills. Training is only two thirds of the latter's
wall time (8,724 of 13,180 s), the rest goes to its evaluations every
250 steps.

Because of t0, a small model leaves the GPU idle. A doubling from S to M
costs 1.52 times the time a token, from M to L 1.77 times, and doubling
the epochs costs 2 times. Since a doubling of N and of D are worth the
same (§1.3), the size grows while its doubling costs less time than a
doubling of the epochs. On the 3090 that holds up to about L. Above L
the two cost about the same, and only compactness or the bench chooses.

`python -m training.plan` with the round 1 recipe, one hour (65
minutes, the time of L at 10 epochs):

| size | N | epochs | valid | probe |
|---|---:|---:|---:|---:|
| S | 6.8M | 27.7 | 75.84 | 67.40 |
| M | 14.2M | 18.2 | 77.26 | 68.54 |
| L | 32.1M | 10.2 | 78.27 | 69.46 |
| XL, untrained | 60.9M | 6.1 | 78.69 | 69.93 |

With the S recipe with skills on 0.17.0 and its 148 minutes, the plan
gives S at 31 epochs 85.21 (its runs scored 85.54), M at 20 epochs
86.17, L at 11.5 epochs 86.86, and XL, untrained, 87.14.

Another GPU needs its own `training.timing` run (about 5 minutes). On a
GPU with less overhead a token, the best size moves up.

## 3. Data

The release holds two kinds of records (datasets 0.36.0, by
`training.plan`'s supply count):

- **Exhaustive kinds**, 70–71% of the records of every language: every
  text the generator can make is in the release (`release.ONE_PASS`, the
  dictionary). More draws give the same texts.
- **Drawn kinds**: the stories (25,364 a language) and the talks
  (4,000). By the release's own draw curve there are at least 1.1M to
  1.9M distinct stories a language, 40 to 75 times the release's.

Repeating the release costs nothing measurable up to 40 epochs (§1.2),
and the fresh pool did not help:

| S at about 1.79B tokens | valid | probe |
|---|---:|---:|
| the release read 40 times | 76.82 | 68.23 |
| a pool of 4× the stories, 10 pool epochs | 76.40 | 67.30 |

So more stories bring nothing at these sizes, and most of the corpus has
no more to draw anyway. What adds ability is what raises the level: new
content, more forms of each fact (F42), longer chats (F43). Unique data
starts to matter once a model memorizes. The signal is train answers
above valid: L at 20 epochs on 0.35.0 has 84.4 on train against 82.6 on
valid, while L at 10 has 77.5 against 77.8. When that gap passes about 2
points, the planned run should draw its stories fresh (`[data] pool`)
and be checked against the release.

## 4. Each release and each decoder

1. **Calibrate.** Train the chat recipe at S for 10 epochs, one seed
   (about 25 minutes on a 3090). Its level goes into the law, and
   `training.plan` now covers the release.
2. **Compare the level.** A lower level than the last release's is a
   loss of the release. Look for it on the records the two releases
   share: `python -m training.scaling fixed <old runs> <new runs>`, by
   type and language. Raise an alarm when the shared records fall by
   more than max(0.5 points, 3 × the larger seeds' sd) overall, or by
   more than 2 points in a type with at least 1,000 answers. Keep a
   running total against the last accepted release, so that two
   releases of −0.3 each are seen too. L from 0.18.0 to 0.21.0 gives
   −1.07 overall, with seeds' sd of 0.28 and 0.09: an alarm.
3. **A new decoder** is calibrated at two sizes, S and L at 10 epochs.
   If L is within 1.5 points of what the law predicts from S, the
   exponents hold for the decoder, and its gain is its level. Otherwise
   the decoder changes how it scales: the law is refitted with its runs.
   Results at S have reversed at L four times (F45, F49, F51, F52), and
   the second size catches that. `vg3` passed on the models of 0.36.0:
   L came within 0.50 points.
4. **Plan the run** with `training.plan`, then train the size and budget
   it gives. Each finished run refits the law.

## 5. What is not known, and the XL check

- **Above L.** XL is the ladder's next step: hidden 640, 12 layers, ffn
  1,792, 60.4M parameters without the embedding as `vg3` counts them.
  The plan depends on the law holding there. The check, run on
  2026-12-31:
  - **Runs.** XL at 10 epochs, two seeds, with the bench, in the recipe
    of the 0.36.0 models (`vg3`), whose S, M and L runs already
    calibrate it.
  - **Prediction, written before the runs.** From
    `python -m training.plan 2026-12-31_qwen3-s-c-e10-families-mixed-full1-q0.5-inplace0.5-vg3_d0.36.0_s0 --epochs 10`:
    XL reaches 80.5 valid answers and 63.7 probe, against 77.5 and 61.4
    for L. On bench v7.0.0 (2,818 checks; L passed 42.23%) it reaches
    44.5%, against 42.4% for L. The run takes about 119 minutes on a
    3090. The 0.36.0 code does not ask the bench on the machine. So the
    XL weights come home, and `training.bench <run> --chat` asks it
    there, on the same version.
  - **Rule.** If XL's valid answers fall within 1.5 points of 80.5
    (about 2.5 times the blind miss), the law holds to 59M, and the chat
    model moves to the size the plan gives for its budget. If not, the
    law is refitted with XL, and the chat model stays at L until a
    second size above L is trained. The bench is read the same way,
    within 2 points of 44.5% (its size steps miss by 1.7 blind).
  - **Price.** About $0.90 (two machines for about two hours and ten
    minutes), plus an XL config.
  - **Result** (launch `2026-12-31_203258`, $0.87, from a checkout of
    the 0.36.0 models' code, 53c4327b, so that only the size differs):

    | XL at 10 epochs | seed 0 | seed 1 | mean | predicted | miss | rule |
    |---|---:|---:|---:|---:|---:|---|
    | valid answers | 80.21 | 78.78 | 79.50 | 80.48 | −0.98 | within 1.5: held |
    | probe answers | 63.98 | 62.67 | 63.33 | 63.74 | −0.41 | |
    | bench v7.0.0 | 43.05% | 41.87% | 42.46% | 44.5% | −2.04 | within 2: missed |
    | minutes training | 101 | 107 | | 119 | | |

    L on the same recipe has 78.08 valid, 62.38 probe and 42.23% of the
    bench (one seed). The law holds for valid and probe to 60M, a point
    below its prediction for valid. On the chat bench the size gain
    stops at L at 10 epochs: XL passes 6.5 checks more than L, where
    the law expected 60. XL reads 8 tokens a parameter here, fewer than
    any model before it, so it may need more epochs to show its size on
    the bench. That is not known.
  - **What follows.** The chat model stays at L. For 1 to 2 hours of a
    3090 the plan's valid column prefers XL at about 10 epochs (80.4
    against 80.0 for L at 17). But for chat, more epochs at L are the
    surer gain: L went from 932 to 965 bench checks (v6.0.0) between 10
    and 20 epochs in round 1, while XL at 10 matched L at 10. Until the
    bench law knows XL, a plan for the chat model reads its bench column
    with this in mind.
- **Above XL: 2XL and 3XL**, the owner's request of 2026-12-31. Both
  train at 10 epochs, one seed each, with the bench, on the latest
  decoder (`vg3.1`, whose tokenizer keeps the decisive words whole) and
  datasets 0.36.0.
  - **Runs.** They use [`2xl-c-e10`](../../training/configs/experiments/scaling/2xl-c-e10.toml)
    and [`3xl-c-e10`](../../training/configs/experiments/scaling/3xl-c-e10.toml).
    S of the same recipe, trained beside them, gives the law its level
    for `vg3.1`.
  - **Memory.** 3XL at batch 32 fills the 24 GB of an RTX 3090: its
    run reached the limit nine times and got through each time by
    releasing the allocator's cache. A second 3XL trains with
    `micro_batch = 16`, the same step in two passes
    ([training/README.md](../../training/README.md#micro-batches)), so
    3XL trained both ways.
  - **The calibration run.** S scored 68.13 valid and 54.26 probe at the
    end of its main phase, 506M tokens. That is 0.7 and 0.85 points
    below `vg3`'s S on 0.36.0.
  - **Prediction, written from that S run before 2XL and 3XL came
    home.** 2XL (97.5M without the embedding) reaches 82.1 valid and
    64.4 probe. 3XL (203.4M) reaches 84.9 valid and 67.1 probe. Both
    read 506M tokens, 5.2 and 2.5 tokens a parameter, fewer than any run
    in the evidence.
  - **Rule.** As for XL: within 1.5 points of valid, the law holds to
    203M.
  - **Result (F62): the law holds to 205M.** 2XL scored 82.57 valid
    (+0.4 against the prediction) and 64.76 probe. 3XL scored 83.76
    valid (−1.2, within the rule) and 66.22 probe. On the bench, 2XL
    passes 45.32%, 2.9 points above XL, and 3XL 45.03%, no more.
  - **What it means for a 3090.** At 506M tokens, 2XL is the knee.
    Doubling the model to 3XL adds 1.2 valid points where the law
    expected 2.4, nothing on the bench, and 1.65 times the time: 5.0
    hours against 3.0. The law gives 3XL more for a doubling of the
    tokens (+2.6) than for a doubling of its size, so a larger model
    pays only with more data.
- **The learning rate per size.** It is 1e-3 at every size. Porian et
  al. (2024) warn that an untuned rate bends a size curve. XL fell
  below the prediction on the bench, so its rate is the first suspect.
  An XL at 20 epochs, or at a lower rate, would tell the two apart.
- **The bench's epochs.** Only round 1 varies them. A second recipe at
  two budgets with the bench (S at 10 and 20 epochs, about $0.30) would
  check the epoch exponent of §1.5.
- **The skills.** Mastery is not in the law yet. The S recipe with skills
  spends a third of its wall time in evaluations every 250 steps. A
  production run can evaluate less often than a research run, which
  needs `steps to 90%`.

## 6. The evidence before the law

Every number in this section comes from the runs in
[`training/runs/`](../../training/runs/), printed by
`python -m training.scaling gains` and `python -m training.scaling fit`.
"Valid answers" are exact answers on the release's valid split at the
end of the main phase, before the chat phase, the mean of three seeds.

**E1. The decay adds the same 6–9 points at every budget, size and
release.** Runs of one recipe at different epochs share their constant
phase: with one seed, the 10-, 20- and 40-epoch S runs on 0.15.0 match to
within about a point until each one's decay starts. The decay over the
last 20% of the steps then adds:

| recipe | size | epochs | final | at the decay's start | the decay adds | seeds' sd |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3-s-text`, 0.15.0 | 8.9M | 10 | 81.00 | 74.95 | +6.05 | 0.29 |
| `qwen3-s-text-e20` | 8.9M | 20 | 84.24 | 77.40 | +6.84 | 0.21 |
| `qwen3-s-text-e30` | 8.9M | 30 | 85.36 | 79.01 | +6.35 | 0.22 |
| `qwen3-s-text-e40` | 8.9M | 40 | 86.04 | 80.11 | +5.93 | 0.22 |
| `qwen3-xs-text` | 4.5M | 10 | 77.12 | 70.12 | +7.00 | 0.46 |
| `qwen3-s-c-e10`, 0.18.0 | 8.9M | 10 | 77.69 | 69.46 | +8.23 | 0.11 |
| `qwen3-m-c-e10`, 0.18.0 | 17.3M | 10 | 80.88 | 72.72 | +8.16 | 0.21 |
| `qwen3-l-c-e10`, 0.18.0 | 36.3M | 10 | 83.21 | 74.98 | +8.23 | 0.37 |
| `qwen3-l-c-e10`, 0.21.0–0.24.0 | 36.3M | 10 | 80.60–81.46 | 72.41–73.22 | +8.00 to +8.57 | 0.12–0.27 |

So the final score of a budget E is the constant phase at 0.8 E plus a
gain that moves by about one point over a fourfold range of budgets. This
is what Hägele et al. (2024) found for the loss of 33M–360M models. Here
it holds for exact answers too, with seeds' sd of 0.1–0.5 points. On
probe the gain shrinks with the budget (+5.9 at 10 epochs, +4.3 at 40).
The 0.15.0 runs read four languages without books, contrast chats, access
rotation or the early boost; a recipe that plans those by its length
needs `[train] periodic` ([training/README.md](../../training/README.md#budgets-and-sizes)) for its budgets to share a constant phase.

**E2. At S, a doubling of epochs adds 3.2 points, then 1.8, then 1.0.**
The four S budgets of E1 fit score(E) = 88.3 − 50.5·E^−0.84 with an
error of 0.02 points: +3.22 from 10 to 20 epochs, +1.80 from 20 to 40,
+1.00 predicted from 40 to 80. With a threshold of 1.5 points a
doubling, the knee is at 40 epochs. Valid answers flatten near 88% at S,
on 0.15.0 and without the chat layouts.

**E3. At 10 epochs, a doubling of size adds about as much as a doubling
of epochs.** On 0.18.0, valid answers go 77.69 → 80.88 → 83.21 from S to
M to L (+3.2, then +2.3). The bench in the chat template goes 215 → 231 →
254 of 495 (F33). On 0.33.0 with `vg2` the chat checks go 382 → 406 → 435
of 977, one seed (F53). A doubling of steps at S (+3.2) buys as much
valid as a doubling of size at 10 epochs, at about the same GPU time.

**E4. Time per step is not proportional to size.** On one RTX 3090 with
the compiled `vg2` decoder, 10 epochs of 0.33.0 (29,784 steps) take 23,
41 and 54 minutes of training at S, M and L (L on a 3090 Ti; hosts of one
GPU type differ by up to 40%): 1 : 1.8 : 2.4 for 1 : 1.9 : 4.1 times the
parameters. On one host (`training.timing`), S trains 26.7 steps a second
and L 10.0 at batch 32, and a four times larger batch adds only 9–14% to
the tokens a second, so the batch is not where the time goes.

**E5. Fresh stories match the release at the same step up to 10
epochs at S.** `qwen3-s-c-fresh` on 0.13.0 read five times the stories
and talks: 58.1% against 58.3% at step 2,588, 73.4% against 73.6% at
10,350 ([training/README](../../training/README.md#layouts-and-the-chat-phase)).
Whether fresh records pay at 20–40 epochs is not measured.

**E6. A release can cost what did not change, unseen for three
releases.** At a fixed recipe, L passed 254.0 of 495 on 0.18.0 and 229.7
on 0.21.0 (F36). `python -m training.scaling fixed` scores both releases'
three seeds on the valid records whose text the two releases share
(26,239 answers). Exact answers fall from 86.27 to 85.20, −1.07 points,
with seeds' standard deviations of 0.28 and 0.09. In every language they
fall by 0.6–1.4 points; arithmetic falls 2.5, symbolic records 2.8 and
`people` 3.5. A check on that set would have flagged the loss at the
first release instead of three later.

What the runs do not show: whether the **bench** follows valid answers
along the budget axis (no run has a bench at several budgets of one
recipe), how M and L behave beyond 10 epochs, and whether the learning
rate, weight decay and batch that suit 10 epochs at L suit 40 epochs at S.

## 7. What the literature says, and what carries over

The verified notes, with numbers and links for each paper, are in the
session's [literature notes](#appendix-literature); the parts that bear
on us:

- **Size against data.** Kaplan et al. (2020) and Hoffmann et al. (2022)
  disagree on the split of compute (N ∝ C^0.73 against C^0.5). Porian et
  al. (2024) trace most of it to small-scale details: counting the last
  layer's compute, warm-up length, and learning rate, batch and β2 left
  untuned at small sizes. Pearce and Song (2024) add the embedding
  parameters, 24% of S and 12% of L here. A size ladder must tune the
  learning rate per size or its slope is an artefact.
- **Repeated data.** Muennighoff et al. (2023) fit the value of the k-th
  repetition as e^(−k/15.4) of a fresh token: about 0.85 at the 4th epoch,
  0.58 at the 10th and 0.08 at the 40th, for web text. Our 10 epochs are
  worth about 7.8 fresh ones. Templated text may wear out sooner.
- **Small models trained long.** Sardana and Frankle (2023) and Gadre et
  al. (2024) find that loss keeps improving far past Chinchilla's ratio,
  up to 640–10,000 tokens a parameter, and that over-trained small models
  scale predictably. With inference cost counted, a small model trained
  longer is the efficient choice, which is research priority 1.
- **Knowledge per parameter.** Allen-Zhu and Li (2024) measure about 2
  bits of knowledge a parameter after 1,000 exposures and at least 1
  after 100, less with gated MLPs at low exposure. A record read once an
  epoch gets 10 exposures in 10 epochs, an order of magnitude below
  anything they measured. Their part 3.1 also found that a fact is
  extracted from new wordings only when it was written in several forms,
  which is what F42 found here.
- **Schedules.** Hu et al. (2024) and Hägele et al. (2024): a constant
  rate with a decay of 10–20% of the steps matches cosine, and decays
  from a constant run's checkpoints give every budget for about half the
  compute of separate runs. Bergsma et al. (2025): decaying linearly to
  zero, as we do, is best, more so the more tokens a parameter. Tissue
  et al. (2024) and Luo et al. (2025) predict the loss of any schedule
  from two or three runs, but for loss within one size, not for answers.
- **Weight decay, β2, batch.** Wang and Aitchison (2024) and Bergsma et
  al. (2025, "Power Lines") set weight decay by the AdamW averaging
  window 1/(η·λ): ours is 10,000 steps, 0.43 of a 10-epoch run, where
  their optimum suggests 0.15–0.31 (λ ≈ 0.28 at S, 0.14 at L). Kim et al.
  (2025) find weight decay 8–30 times the usual 0.1 best under heavy
  repetition. Porian et al. call β2 = 0.95 suboptimal at small batches.
  The critical batch (McCandlish et al. 2018; Zhang et al. 2024) is likely
  ten times our 32 sequences, so a larger batch would mostly buy wall
  time. All of these come from models of 85M and more, mostly single
  epoch: hypotheses to check, not settings to copy.
- **Mixtures.** RegMix, DoReMi and data-mixing laws fit mixtures on small
  proxies; Aioli (Chen et al. 2024) finds none reliably beats a stratified
  baseline. At 9–36M parameters a mixture can be tested at the target size
  itself; the method keeps the current mix and changes only the supply.
- **Accuracy from small models.** Bhagia et al. (2024) predict task
  accuracy from a ladder of small models in two steps, compute to task
  loss, task loss to accuracy. Schaeffer et al. (2023): continuous metrics
  predict where exact match jumps. Our valid answers are low-noise and the
  answer bits continuous; the bench is the target.

## 8. Round 1: the runs of 2026-12-31

An independent review attacked the first plan (one trunk per size with
cooldowns from its checkpoints) before any run. It found four faults:

- In this trainer a cooldown from epoch 8 of a long trunk is not the
  10-epoch recipe. The early boost exists only in 10-epoch runs. The
  contrast chats (14M tokens a run) and the full book pass are spread
  over the planned length, so a 32-epoch trunk reads them at a third to
  a quarter of the density by epoch 8. Nothing keeps a checkpoint per
  epoch.
- One seed decides nothing: S's bench varies by about 1.5% of the checks
  between seeds (15 of 977), the size of the gains in question.
- The fresh pool read its access questions four times instead of
  advancing their rotation.
- Without L the size choice rests on sizes whose results often flip at L
  (F45, F49, F51, F52).

So round 1 uses **separate runs at each budget, in one launch on parallel
machines.** That is about 1.5 times the compute of cooldowns, but no
cooldown code, a shorter wall time and no doubt about what each run is.
The code adds only what a fair comparison needs:

- **`[train] periodic`** plans every ten epochs of the release as the
  10-epoch run plans them: the early boost at any length, a 10-epoch
  run's contrast chats for every ten epochs, and a 10-epoch run's chat
  phase. At 10 epochs the plan is the recipe's own, which the tests
  check. On a fresh pool its access questions advance K epochs of their
  rotation in each pool epoch.
- **`--bench`** (`bench: true` on a cloud row) asks the 2,098 checks on
  the machine before the run is done.
- **`training.timing`** times every size and batch on one machine.

| arm | config | epochs | seeds | decides |
|---|---|---:|---:|---|
| S | [`s-c-scale`](../../training/configs/experiments/scaling/s-c-scale.toml) | 10, 20, 40 | 3, 3, 2 | R1 at S; the seeds' spread |
| M | [`m-c-scale`](../../training/configs/experiments/scaling/m-c-scale.toml) | 10, 20 | 2, 2 | R1 at M; R2 |
| L | [`l-c-scale`](../../training/configs/experiments/scaling/l-c-scale.toml) | 10, 20 | 2, 2 | R1 at L; R2 |
| S, fresh stories | [`s-c-scale-pool4`](../../training/configs/experiments/scaling/s-c-scale-pool4.toml) | 10 pool epochs ≈ 40 | 2 | R3 |
| S, weight decay 0.3 | [`s-c-scale-wd3`](../../training/configs/experiments/scaling/s-c-scale-wd3.toml) | 40 | 2 | R4 |
| the recipe itself | [`s-c-e10`](../../training/configs/s-c-e10.toml) | 10 | 1 | its data hashes equal S at 10, seed 0 |
| timing | `training.timing` | S, M, L × batch 32, 64, 128 | one machine | minutes for R2; whether a larger batch is worth a test |

[`training/cloud-scaling.yml`](../../training/cloud-scaling.yml) holds
20 runs on 14 RTX 3090s and the timing. The two fresh-pool runs are in
[`cloud-scaling-pool.yml`](../../training/cloud-scaling-pool.yml) on two
more machines, so the pool's 0.8 GB goes only to them. Together they come
to about 28 machine-hours, **$7–9** (capped at $12 + $2), and **about 2.5
hours** from start to the last result, mostly L at 20 epochs. That is
about 6% of the $126 spent on all cloud training so far.

Before them, [`cloud-scaling-smoke.yml`](../../training/cloud-scaling-smoke.yml)
ran the new parts on a sliver of the data on three machines, since the
laptop, with 0.5–3 GB of memory free beside other sessions' jobs, could
not. It found three faults:

- the launch files named no packages, as the launcher's defaults do not
  inherit `training/cloud.yml`'s;
- a periodic run shorter than the boost's taper (a one-epoch smoke run)
  divided by zero;
- the pool shipped to every machine.

All three are fixed. The timing command's first numbers (20 steps, one
host) already answer the batch question. With the compiled decoder, S
trains 437k tokens a second at batch 32 and 499k at 128 (+14%); L trains
164k and 179k (+9%). So on a 3090 a larger batch buys little speed, and
no batch arm is planned.

**Rules, fixed before the runs.** σ is the pooled standard deviation of
the bench between seeds of one arm, measured in this launch (at least 8
degrees of freedom), and never below 1.0% of the checks. SE(Δ) =
σ·√(1/n₁ + 1/n₂) for two arms of n₁ and n₂ seeds. A gain is real when it
is at least 2·SE(Δ).

- **R1, the budget of a size.** From 10 to 20 epochs, and at S from 20
  to 40, a doubling is worth its time when the mean bench gains at least
  g = 1.5% of the checks (31 of 2,098) and the gain is real. A size's
  default is the longest budget reached through doublings that each
  passed. Valid answers are reported beside it, and the rule does not
  read them.
- **R2, the size for a time.** No adoption. A table gives the bench of
  every arm against its minutes, from `training.timing`'s steps a second
  on one machine and the runs' own steps. For each time it names the best
  size, and the smallest size within 1.5% of the checks of it. The owner
  chooses.
- **R3, fresh stories.** The pool adds 70.7k new stories and 11.4k talks
  a language (German) and reads the other types four times, so a pool
  epoch holds 4.01 epochs of the release's characters, and its 10 epochs
  about as many steps as S at 40. The pool arm is compared with S on the
  release at its own steps, interpolated linearly in log steps between
  the 20- and 40-epoch means where they differ. Draw fresh stories and
  talks for runs of that length or more when the pool arm beats that value
  by a real gain, and its valid answers are not more than 0.5 points
  lower. Otherwise the release is read again.
- **R4, weight decay.** Use 0.3 in runs of 40 epochs when it beats 0.1 at
  40 epochs by a real gain. A win here is followed by a check at 10 and 20
  epochs before it touches the default.
- **The method check.** `qwen3-s-c-e10` seed 0 and the S 10-epoch seed 0
  must report the same contrast windows, access rotation and book
  schedule in run.json. If they differ, the periodic plan is wrong and
  the launch says nothing about the recipe.

### Results

Every number here comes from `python -m experiments.scaling.analyze`
([experiments/scaling/results.md](../../experiments/scaling/results.md)).
All runs are `vg2` on 0.35.0 with the bench v6.0.0 (2,098 checks), asked
in the chat template after the chat phase. σ is the floor, 21 checks
(1.0%): the measured pooled sd was 17.7 over 11 degrees of freedom.

| size | epochs | seeds | bench | valid before chat | minutes on one 3090 |
|---|---:|---:|---:|---:|---:|
| S | 10 | 3 | 855.7 | 70.16 | 21 |
| S | 20 | 3 | 876.7 | 73.71 | 40 |
| S | 40 | 2 | 895.0 | 76.82 | 77 |
| M | 10 | 2 | 869.0 | 74.06 | 33 |
| M | 20 | 2 | 896.5 | 78.23 | 62 |
| L | 10 | 2 | 932.0 | 77.84 | 58 |
| L | 20 | 2 | 965.0 | 82.61 | 109 |
| S, fresh pool | ≈40 | 2 | 885.0 | 76.40 | 77 |
| S, weight decay 0.3 | 40 | 2 | 907.5 | 75.46 | 77 |

- **R1: no doubling of epochs is worth its time.** The gains are S +21.0
  and +18.3, M +27.5 and L +33.0, against the 34–42 each needed. On
  average a doubling adds 25 checks (1.2%): real across the four, but
  below the price. Valid answers rise 3.1–4.8 points with each doubling,
  so a longer run learns the corpus's own questions much more than the
  bench's wordings, its chats and the stories it never saw.
- **R2: at equal time, the bigger model wins.** L at 10 epochs (58
  minutes, 932) beats M at 20 (62 minutes, 896.5) and S at 40 (77 minutes,
  895.0). The frontier runs S10 → M10 → S20 → L10 → L20. A doubling of size
  adds 38–44 checks for 1.6–1.75 times the time, a doubling of epochs 25
  for twice the time.
- **R3: read the release again.** At its 126,345 steps, the pool arm's
  885.0 is 10.1 below the release interpolated to those steps (SE 21.0).
  Its valid answers are 0.4 lower.
- **R4: keep weight decay 0.1.** 0.3 gains 12.5 at 40 epochs (SE 21.0),
  with 1.4 points fewer valid answers. The literature's case for it is
  for larger, single-epoch models.
- **The method check passes.** The recipe and its periodic copy at 10
  epochs, seed 0 each, read the same data: rotation, books, contrast
  windows, records, steps and chat steps.
- **E1 holds again:** the decay adds 8.6–10.6 points of valid answers at
  every size and budget (12.5 with weight decay 0.3).
- **Timing:** S, M and L train 27.5, 17.7 and 10.1 steps a second at
  batch 32. Four times the batch adds 9–14% to the tokens a second.

What it will not decide: whether a cooldown from a trunk can replace
separate runs here (Hägele et al. 2024; a hypothesis for this trainer), the peak
LR per size, β2, warm-up and batch. Those come next only if the timing
or R1 makes them worth it. If R1 gives 20 epochs at L, the next round
tries L at 40 and M at 40.

## Appendix: literature

Each paper of §7 was read for its numbers before it was cited here; where
a common summary of it was wrong, §7 follows the paper.

- Kaplan et al. 2020, *Scaling Laws for Neural Language Models*, [2001.08361](https://arxiv.org/abs/2001.08361)
- Hoffmann et al. 2022, *Training Compute-Optimal Large Language Models*, [2203.15556](https://arxiv.org/abs/2203.15556)
- Besiroglu et al. 2024, *Chinchilla Scaling: A replication attempt*, [2404.10102](https://arxiv.org/abs/2404.10102)
- Porian et al. 2024, *Resolving Discrepancies in Compute-Optimal Scaling of Language Models*, [2406.19146](https://arxiv.org/abs/2406.19146)
- Pearce and Song 2024, *Reconciling Kaplan and Chinchilla Scaling Laws*, [2406.12907](https://arxiv.org/abs/2406.12907)
- Muennighoff et al. 2023, *Scaling Data-Constrained Language Models*, [2305.16264](https://arxiv.org/abs/2305.16264)
- Sardana and Frankle 2023, *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*, [2401.00448](https://arxiv.org/abs/2401.00448)
- Gadre et al. 2024, *Language models scale reliably with over-training and on downstream tasks*, [2403.08540](https://arxiv.org/abs/2403.08540)
- Allen-Zhu and Li 2024, *Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws*, [2404.05405](https://arxiv.org/abs/2404.05405); *Part 3.1, Knowledge Storage and Extraction*, [2309.14316](https://arxiv.org/abs/2309.14316)
- Morris et al. 2025, *How much do language models memorize?*, [2505.24832](https://arxiv.org/abs/2505.24832)
- Eldan and Li 2023, *TinyStories*, [2305.07759](https://arxiv.org/abs/2305.07759)
- Yang et al. 2022, *Tensor Programs V* (μTransfer), [2203.03466](https://arxiv.org/abs/2203.03466); Everett et al. 2024, *Scaling Exponents Across Parameterizations and Optimizers*, [2407.05872](https://arxiv.org/abs/2407.05872); Bjorck et al. 2024, *Scaling Optimal LR Across Token Horizons*, [2409.19913](https://arxiv.org/abs/2409.19913)
- Hu et al. 2024, *MiniCPM*, [2404.06395](https://arxiv.org/abs/2404.06395); Hägele et al. 2024, *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, [2405.18392](https://arxiv.org/abs/2405.18392); Bergsma et al. 2025, *Straight to Zero*, [2502.15938](https://arxiv.org/abs/2502.15938)
- Tissue et al. 2024, *Scaling Law with Learning Rate Annealing*, [2408.11029](https://arxiv.org/abs/2408.11029); Luo et al. 2025, *A Multi-Power Law for Loss Curve Prediction Across Learning Rate Schedules*, [2503.12811](https://arxiv.org/abs/2503.12811)
- Wang and Aitchison 2024, *How to set AdamW's weight decay as you scale model and dataset size*, [2405.13698](https://arxiv.org/abs/2405.13698); Bergsma et al. 2025, *Power Lines*, [2505.13738](https://arxiv.org/abs/2505.13738); Kim et al. 2025, *Pre-training under infinite compute*, [2509.14786](https://arxiv.org/abs/2509.14786)
- McCandlish et al. 2018, *An Empirical Model of Large-Batch Training*, [1812.06162](https://arxiv.org/abs/1812.06162); Zhang et al. 2024, *How Does Critical Batch Size Scale in Pre-training?*, [2410.21676](https://arxiv.org/abs/2410.21676)
- Ye et al. 2024, *Data Mixing Laws*, [2403.16952](https://arxiv.org/abs/2403.16952); Liu et al. 2024, *RegMix*, [2407.01492](https://arxiv.org/abs/2407.01492); Xie et al. 2023, *DoReMi*, [2305.10429](https://arxiv.org/abs/2305.10429); Chen et al. 2024, *Aioli*, [2411.05735](https://arxiv.org/abs/2411.05735)
- Bhagia et al. 2024, *Establishing Task Scaling Laws via Compute-Efficient Model Ladders*, [2412.04403](https://arxiv.org/abs/2412.04403); Schaeffer et al. 2023, *Are Emergent Abilities of Large Language Models a Mirage?*, [2304.15004](https://arxiv.org/abs/2304.15004)
- Liu et al. 2024, *MobileLLM*, [2402.14905](https://arxiv.org/abs/2402.14905); Levine et al. 2020, *The Depth-to-Width Interplay in Self-Attention*, [2006.12467](https://arxiv.org/abs/2006.12467)
- Kang et al. 2025, *Demystifying Synthetic Data in LLM Pre-training*, [2510.01631](https://arxiv.org/abs/2510.01631): text that is all synthetic does worse than a mix with about 30% natural text, which argues for keeping the books.
