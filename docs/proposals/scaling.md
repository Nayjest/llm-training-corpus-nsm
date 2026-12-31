# Proposal: how big, how long and on what data to train

Status: **draft, round 1 done** (2026-12-31), for the owner's approval.
Nothing here is the default yet. Round 1 (§5, $6.80) found:

- for the chat bench, a size step beats longer training;
- a doubling of epochs adds about 1% of the checks, and a doubling of
  size about 2%;
- fresh stories and a stronger weight decay do not pay at 40 epochs.

So the recipe keeps 10 epochs, and more ability comes from size and from
the data (§6).

The project trains the same recipe at fixed sizes for a fixed 10 epochs,
and each question about budget, size or data has cost new runs. This
proposal replaces that with a method that keeps working as the corpus,
its languages and the decoder change:

- **Measure a size's curve, not one point.** Train each size at a few
  budgets (10, 20, 40 epochs) in one launch on parallel machines, with
  every ten epochs planned alike (`[train] periodic`), so that the runs
  differ only in how long they read. In the runs we already have, the
  decay at the end adds a nearly constant 6–9 points of valid answers at
  every budget, size and release, and runs of one recipe share their
  constant phase. So the curve has a simple shape that a few points pin,
  and the constant phase of the longest run shows the rest.
- **Fit the curve, then choose.** Fit score(E) = top − b·E^−β to the
  budgets of each size. A size's budget is its *knee*, the point from
  which one more doubling of steps is predicted to add less than a fixed
  gain. The size for a time budget is the one whose curve is highest at
  that many GPU minutes.
- **Fresh records where the generator can draw them, repeats where it
  cannot.** Exposures are counted for the bounded part.
- **A cheap check on every release**, so a loss like L's 254 → 230 over
  datasets 0.18.0–0.21.0 cannot pass three releases unseen.

Sections 2–3 give the evidence, from our runs and the literature.
Section 4 is the method. Section 5 lists the few runs that decide what
the evidence leaves open, with their price and the rule fixed before
them. Section 6 says what to train until they are done.

## 1. What is decided

For a given decoder, each choice below sets a part of the training:

| choice | today | what decides it here |
|---|---|---|
| size N (width, depth) | S 8.9M, M 17.3M, L 36.3M; L for the chat models | §4.3: the score each size reaches in a given time; compactness first (research priority 1) |
| steps | 10 epochs at every size | §4.3: the knee of each size's curve |
| data supply | the release, read 10 times; a fresh pool only in `-fast` configs | §4.4: fresh against repeated at equal steps |
| learning-rate schedule | warm-up 200, +20% early boost to epoch 6, constant, linear to 0 over the last 20% | §4.2: kept, the same at every budget (`periodic`) |
| peak LR, weight decay, β2, batch | 1e-3, 0.1, 0.95, 32 × 512 tokens at every size | §4.5: a rule per size and length, checked at S |

## 2. What our runs already show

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
needs `periodic` (§4.2) for its budgets to share a constant phase.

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

## 3. What the literature says, and what carries over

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

## 4. The method

### 4.1 Metrics

1. **Decision: the chat bench** after the chat phase (`training.bench
   <run> --chat`, v6.0.0, 2,098 checks), with its seed noise measured
   (§5).
2. **Companion: valid answers** at the end of the main phase (seeds'
   sd 0.1–0.5) and their answer bits. Cheap, logged at every evaluation,
   but they flatten near 88% where the bench does not (E2, E3).
3. **Release check: the shared records**, the valid records whose text
   is the same in the two releases compared (E6), exact answers by type.
   Valid answers in the record layout fall after the chat phase (S: 60–64,
   sd about 1.7), so the companion is read before the chat phase or in the
   chat template.

A curve is fitted on the decision metric; the companion says early
whether a run is on track.

### 4.2 Budgets in one launch, planned alike

A size's curve is a few runs of its recipe at doubling budgets (10, 20,
40 epochs), launched together on parallel machines. Their wall time is
that of the longest. Each run has `[train] periodic`, so every ten epochs
are planned as the 10-epoch run plans them: the same early boost, a
10-epoch run's contrast chats, a 10-epoch run's chat phase. The runs then
differ only in how long they read, and the 10-epoch run is the recipe
itself. Without this, a longer run would also read the contrast chats at
a fraction of their density and get a longer chat phase.

The cheaper form, which needs code and a check not yet made, is one
constant-rate run per size (a *trunk*) with short decays branched from its
checkpoints. Hägele et al. (2024) find it costs about half of separate
runs, and E1 says the decay's gain is nearly constant here. It needs a
checkpoint kept per budget and a branch that continues the trunk's data
plan, which `periodic` makes possible. It is worth building when the
curves are run often enough for the saved compute to matter more than
the wall time. Until then separate runs are simpler, and they are safe.

### 4.3 Curves, the knee and the size

For each size, fit score(E) = top − b·E^−β to its budgets, or with two
or three budgets read the gain of each doubling directly; the constant
phase of the longest run, plus the decay's gain (E1), fills in between.
Then:

- **The knee of a size**: the smallest budget from which one more
  doubling of steps is predicted to add less than g. A doubling costs as
  much as all the training before it, so g is a price: proposed g = 1.5%
  of the bench checks (31 of 2,098), about half of what one size step
  gives at 10 epochs (E3).
- **The size for a time budget T**: convert each size's budgets to GPU
  minutes (E4) and pick the size whose curve is highest at T. For a
  compact model, take the smallest size within δ of that best (proposed
  δ = 1.5% of the checks too).
- **Extrapolation**: fit top(N) and the curve's scale across sizes, and
  predict the next size before training it. Train a size only when the
  prediction is uncertain or near a decision.

### 4.4 Data supply

Two parts of the corpus scale differently:

- **Drawn parts** (stories and talks; `training/pool.py` draws K times
  the release's) can be fresh at every epoch. Fresh records cost nothing
  in steps; their price is drawing time and disk.
- **Bounded parts** (the types `pool.FIXED` names, the dictionary and
  definitions, the access questions, the books) can only repeat. For
  them the unit is exposures: how many times each fact is read.

The rule: read the release while repetition is free (E5: at least to 10
epochs at S); beyond the budget where §5's fresh-pool run beats the run on
the release, draw the drawn parts fresh and keep the bounded parts at the
exposures the release run gives them. The mix of types stays the
release's.

### 4.5 Hyperparameters that move with size and length

- **Peak LR**: to be checked at S at two values (not in round 1, §5). If the
  higher wins beyond the seeds' spread, the LR is set per width by the
  1/width rule of μP-style transfer, anchored at the size where it was
  measured, before any size is compared.
- **Weight decay**: keep the averaging window 1/(η·λ) in epochs (Wang and
  Aitchison 2024) when the epochs change; whether 0.1 is too low is
  checked at S (§5).
- **Batch**: not a lever on a 3090: four times the batch adds 9–14% to
  the tokens a second (E4). Measure it again with `training.timing` on
  another GPU or decoder before testing it.

### 4.6 A new release

1. Train each release at L with the reference recipe, at two seeds at
   least, as most December releases were. Where no such runs exist, the
   check trains them: about $0.72.
2. `python -m training.scaling fixed <last release's runs> <new runs>`
   scores both on the valid records whose text they share, by type and
   language. The bench is compared at the same bench version.
3. **Alarm** when the shared records fall by more than max(0.5 points,
   3 × the larger seeds' sd) overall, or by more than 2 points in a type
   with at least 1,000 answers. Keep a running total against the last
   accepted release, so that two releases of −0.3 each are seen too.
   0.18.0 → 0.21.0 gives −1.07 overall with sds of 0.28 and 0.09: an alarm.
4. An alarm names the types. Before the next release, find which
   records cost them: bisect, or train the release without them. The
   cure the method offers is room: more steps or more size for what was
   added, chosen by §4.3, not a smaller release.

Whether S at $0.50 would catch the same losses as L is not known: no S
run exists on 0.19.0–0.22.0 with the 0.18.0 recipe. Calibrating it costs
two S runs on 0.21.0 against the 0.18.0 seeds.

### 4.7 A new decoder or size

Screen it at S at 10 and 20 epochs, two seeds each, against the current
decoder at the same points. A candidate that loses at S is dropped. One
that wins is confirmed at L at 10 epochs, two seeds, before it becomes the
default: results at S have reversed at L four times (F45, F49, F51,
F52). A new size is placed by the extrapolation of §4.3 and trained only
when it would change the choice.

## 5. The runs that decide it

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
separate runs here (§4.2 stays a hypothesis for this trainer), the peak
LR per size, β2, warm-up and batch. Those come next only if the timing
or R1 makes them worth it. If R1 gives 20 epochs at L, the next round
tries L at 40 and M at 40.

## 6. The recipe now, and what comes next

For `vg2` on 0.35.0, by the rules:

- **Steps: 10 epochs at every size.** A doubling adds about 1.2% of the
  checks for twice the time, below the price at S, M and L.
- **Size: the largest the time allows.** For chat, L at 10 epochs is
  the best use of an hour of a 3090. A compact model gains more from a
  size step than from training longer.
- **Data: the release, read again.** Fresh stories did not pay at 40
  epochs. The gains that moved the bench before came from the data's
  variety: each fact in many forms (F42), longer chats (F43). Longer
  training did not bring them.
- **Weight decay 0.1, β2 0.95, batch 32.** None of the alternatives
  tested or timed pays.
- **Each release** gets the shared-record check of §4.6, at L.

What comes next, each with its decision rule and price before it runs:

1. **The same on `vg3`**, the decoder main trains since F55: S at 10 and
   20 epochs, two seeds each, about $0.50. Its late weight averaging may
   change the decay's gain and the value of longer runs.
2. **A size above L** (about 70M parameters) at 10 epochs, two seeds,
   about $1.50, to see whether the size gain of 38–44 checks a doubling
   holds.
3. **The learning rate per size.** It is 1e-3 at every size; Porian et al.
   warn that an untuned rate bends a size curve.

## Appendix: literature

Each paper of §3 was read for its numbers before it was cited here; where
a common summary of it was wrong, §3 follows the paper.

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
