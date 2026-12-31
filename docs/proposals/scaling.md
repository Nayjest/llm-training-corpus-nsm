# Proposal: how big, how long and on what data to train

Status: **draft** (2026-12-31), for the owner's approval. Nothing here is
the default yet.

The project trains the same recipe at fixed sizes for a fixed 10 epochs,
and each question about budget, size or data has cost new runs. This
proposal replaces that with a method that keeps working as the corpus,
its languages and the decoder change:

- **Train once per size, decide every budget.** Train each size at a
  constant learning rate (a *trunk*). From its saved checkpoints, run a
  short decay (a *cooldown*) and the chat phase. One trunk with four
  cooldowns gives the final score at 5, 10, 20 and 40 epochs for about
  1.5 times the cost of its longest point. In the runs we already have,
  the decay adds a nearly constant 6–9 points of valid answers at every
  budget, size and release, so a few cooldowns pin the whole curve.
- **Fit the curve, then choose.** Fit score(E) = top − b·E^−β to the
  cooldowns of each size. A size's budget is its *knee*, the point from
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
| learning-rate schedule | warm-up 200, +20% early boost to epoch 6, constant, linear to 0 over the last 20% | §4.2: kept; the trunk is its constant part |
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
within half a point until each one's decay starts. The decay over the
last 20% of the steps then adds:

| recipe | size | epochs | final | at the decay's start | the decay adds | seeds' sd |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3-s-text`, 0.15.0 | 8.9M | 10 | 81.00 | 74.95 | +6.05 | 0.24 |
| `qwen3-s-text-e20` | 8.9M | 20 | 84.24 | 77.40 | +6.84 | 0.17 |
| `qwen3-s-text-e30` | 8.9M | 30 | 85.36 | 79.01 | +6.35 | 0.18 |
| `qwen3-s-text-e40` | 8.9M | 40 | 86.04 | 80.11 | +5.93 | 0.18 |
| `qwen3-xs-text` | 4.5M | 10 | 77.12 | 70.12 | +7.00 | 0.37 |
| `qwen3-s-c-e10`, 0.18.0 | 8.9M | 10 | 77.69 | 69.46 | +8.23 | 0.09 |
| `qwen3-m-c-e10`, 0.18.0 | 17.3M | 10 | 80.88 | 72.72 | +8.16 | 0.17 |
| `qwen3-l-c-e10`, 0.18.0 | 36.3M | 10 | 83.21 | 74.98 | +8.23 | 0.30 |
| `qwen3-l-c-e10`, 0.21.0–0.24.0 | 36.3M | 10 | 80.60–81.46 | 72.41–73.22 | +8.00 to +8.57 | 0.10–0.22 |

So the final score of a budget E is the constant phase at 0.8 E plus a
gain that moves by about one point over a fourfold range of budgets. This
is what Hägele et al. (2024) found for the loss of 33M–360M models. Here
it holds for exact answers too, with seeds within 0.1–0.4 points. On
probe the gain shrinks with the budget (+5.9 at 10 epochs, +4.3 at 40).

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
41 and 54 minutes of training at S, M and L: 1 : 1.8 : 2.4 for 1 : 1.9 :
4.1 times the parameters. A small model leaves most of the GPU idle at
32 sequences a step.

**E5. Fresh stories match the release at the same step up to 10
epochs at S.** `qwen3-s-c-fresh` on 0.13.0 read five times the stories
and talks: 58.1% against 58.3% at step 2,588, 73.4% against 73.6% at
10,350 ([training/README](../../training/README.md#layouts-and-the-chat-phase)).
Whether fresh records pay at 20–40 epochs is not measured.

**E6. A release can cost what did not change.** At a fixed recipe, L
passed 254.0 of 495 on 0.18.0 and 229.7 on 0.21.0. On the valid records
whose text is the same in 0.18.0–0.22.0, exact answers fell 72.7 →
71.4; counting stories asked in their own language 90.3 → 86.5, all
seven later seeds below every 0.18.0 seed (the session notes of #564,
F55 on branch `results/l-between-releases`). No single release caused
it; it went unseen for three releases.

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
   sd 0.1–0.4) and their answer bits. Cheap, logged at every evaluation,
   but they flatten near 88% where the bench does not (E2, E3).
3. **Release check: the fixed set** of valid records whose text is the
   same in the two releases compared (E6), exact answers by type.

A curve is fitted on the decision metric; the companion says early
whether a run is on track.

### 4.2 Trunks and cooldowns

A *trunk* is the recipe with a constant learning rate after its warm-up
and early boost, run to the longest budget's decay start, saving its
full state at chosen epochs (4, 8, 16, 32). A *cooldown* starts from one
of those states and reads on the trunk's data: the learning rate falls
linearly to 0 over a quarter of the epochs read so far (the recipe's
last 20%), then the chat phase (5% of the steps), the final evaluation
and the bench. The 8 + 2 cooldown is the current 10-epoch recipe.

What depends on the planned length must be planned for the trunk, so
that each 10 epochs of it look like a 10-epoch run: the access rotation
already cycles every 10 epochs; the book share is the same in every
epoch; the contrast chats are 14M tokens a run today and become 14M a
10 epochs. §5 checks the 8 + 2 cooldown against a standard run.

### 4.3 Curves, the knee and the size

For each size, fit score(E) = top − b·E^−β to its cooldowns (four
points, three parameters), or, with two cooldowns, the trunk's curve
plus the decay gain interpolated between them (E1). Then:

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
epochs at S); beyond the point where §5's fresh trunk beats the release
trunk, draw the drawn parts fresh and keep the bounded parts at the
exposures the release run gives them. The mix of types stays the
release's.

### 4.5 Hyperparameters that move with size and length

- **Peak LR**: checked at S at two values on a short trunk (§5). If the
  higher wins beyond the seeds' spread, the LR is set per width by the
  1/width rule of μP-style transfer, anchored at the size where it was
  measured, before any size is compared.
- **Weight decay**: keep the averaging window 1/(η·λ) in epochs (Wang and
  Aitchison 2024) when the epochs change; whether 0.1 is too low is
  checked at S (§5).
- **Batch**: raise it where the time per step is overhead-bound (E4), if
  the cooldowns at equal tokens stay within the seeds' spread.

### 4.6 A new release

1. Train the reference recipe (the current default at S, 10 epochs) on
   the new release at two seeds, about $0.50.
2. Compare with the same recipe on the last accepted release: valid
   answers, the bench, and the fixed set by type.
3. Alarm when the fixed set falls more than twice the seeds' spread
   overall, or more than 2 points in a type with at least 300 answers,
   or the bench falls more than twice its seeds' spread. The alarm names
   the types; the release is then bisected before the next one.
4. Keep a cumulative line per release, so a drift of 0.5 points a
   release is seen after two releases.

### 4.7 A new decoder or size

Train its trunk at S with cooldowns at 8 and 16 epochs and compare it with
the current decoder's trunk at the same points. Take it if it wins at
both; check M or L only if the two curves cross or the gain is within the
seeds' spread at S. A new size is placed by the extrapolation of §4.3 and
trained only when it would change the choice.

## 5. The runs that decide it

(After the plan's review.)

## 6. Until then

The defaults stay as they are: 10 epochs at every size, the release read
again, `vg2`.

## Appendix: literature

The full notes, one section per paper with its numbers and corrections,
are kept with the session's notes; the citations are those of §3.
