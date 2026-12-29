# What the generator knows, as targets: the pilot

The pilot of [the proposal](../../docs/proposals/generator-targets.md), on the main
model's knee recipe: does training on what the generator knows give a small chat model
more abilities for the same steps and time?

The FAGI line found two cheap, strong gains on toy worlds:

- **Soft targets at the generator's free draws.** Train on its distribution of what
  could have been drawn there, not on the drawn token.
- **A decision weight.** Weight the token where a contrast answer parts from what a
  shortcut would answer.

Here they are built on the generator's marks (`nsm.core.corpus.Mark`) and trained by
`[targets]` ([training/README](../../training/README.md#what-the-generator-knows)).

## Result

**Neither arm is proposed.** At λ = 1000, D lost 53.0 of the 977 checks and SD 52.7,
every seed of three down. Exact valid answers fell 7.7–8.0 points and 11–12 skills fewer
passed, at 1.00× and 1.06× T0's time. The tables are in [RESULTS.md](RESULTS.md).

- **Why: the clip.** A decision token comes once in about nine rows. Weighted to carry
  14% of the loss, it makes the gradient about four times the rest of the text's
  (median norm 1.6 and 1.9 against T0's 0.36). The clip at 1.0, reached at 55% of the
  steps, then shrinks every other token's update, and facts at 3,000 steps fell from 10–16% to 3–5%.
- **The «unknown» prior.** Over half the decision marks are «unknown» answers. Both
  arms said «unknown» to answerable questions twice as often (3.1% against 1.6%), and
  answered the unanswerable ones a little more often too.
- **What it moved.** Belief rose (D +3.7, SD +5.3, three seeds of three for SD).
  Grounding did not (−0.7, +0.3).
- **Determinism.** T0 seed 0, trained on two machines, gave bit-identical final
  weights, so the pilot's T0 runs serve any later arm on these seeds.
- **The fix.** What should be matched is the decision term's share of the gradient,
  not of the loss: [§6 of the proposal](../../docs/proposals/generator-targets.md#6-a-decision-weight-without-the-spikes)
  weighs three fixes. The owner chose the third, run below as the fix arm.
- **Spend: $2.70** ($1.92, $0.55 for seed 2 again, $0.23 for the repeat), and $0.26 of
  smoke runs before.

## The fix arm: λ set by the gradient

Fixed before its runs; the owner chose it from §6 of the proposal.

**λ = 96**, the largest of 48, 64, 80, 96, 112, 128, 160, 192 and 256 that keeps the
gradient's 90th percentile under the clip, as predicted from the pilot. At a given state
of the model the decision term's gradient scales with λ, and the pilot measured it
over whole runs at 1000. So the 90th percentile at λ is predicted, in each window of
steps (1–3k, 3–10k, 10–20k, 20–35k, 35–44k) and each seed, as
√(T0² + (λ/1000)²·(D² − T0²)), and the worst one is kept:

| λ | 64 | 80 | 96 | 112 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D, worst 90th percentile | 0.69 | 0.79 | 0.91 | 1.04 | 1.17 | 1.70 | 2.24 |
| SD, worst 90th percentile | 0.66 | 0.77 | 0.89 | 1.01 | 1.13 | 1.64 | 2.16 |

At 96 the decision tokens carry about 1.5% of the main phase's loss, under FAGI's
6.6%. The weight is weaker, but it no longer slows the rest of the text.

There is no calibration launch, which §6 had planned. The pilot's 90th percentile grows
over the run, from about 5.5 at steps 1–3k to 8.6 at 20–35k, so 3,000 steps would choose
too large a λ. A lower weight learns the decision tokens slower, which may keep their
gradient larger for longer than predicted. The runs log the gradient, and the report
gives the share of steps clipped, which was 55% at λ = 1000 and is near 0% in T0.

- **Arms.** D96 and SD96 (`training/configs/qwen3-s-c-fast-x3-det-dw96.toml`,
  `-soft-dw96.toml`), seeds 0–2, one RTX 3090 a seed. The order rotates: D96 then SD96
  at seeds 0 and 2, SD96 then D96 at seed 1.
- **Control.** The pilot's T0 at the same seeds, not trained again:
  - it is deterministic across machines, as its repeat showed;
  - nothing that trains has changed since the pilot: `git diff c69be118 -- nsm training
    datasets` touches only the code archive's file list;
  - the image, the packages and the GPU are the same.
- **The decision rule** is the pilot's, unchanged. Each arm is read against T0.
- **Time.** Amended once the runs had begun, before any result came in. T0 trains on
  machines the fix arms do not, and a machine's speed varies by up to 3× (one GPU was
  power-capped at 160 W). So a fix arm's clock is not set against T0's. λ changes no
  computation, so each costs what its pilot arm cost against T0 on the same machine
  (D 0.998×, SD 1.059×). It is read at equal time at the step that time buys: T0's last
  check's step divided by that ratio.
- **Also read:**
  - the gradient norms and the share of steps clipped, by window;
  - belief, grounding and logic;
  - «unknown» both ways;
  - facts over the run.
- **Expected:**
  - valid and probe within about a point of T0, and the 977 within the seeds' noise
    (±17);
  - the «unknown» rates near T0's;
  - belief, the one check the pilot moved, up by a few if the weight teaches it.
  - Nothing moving means the weight, at a dose that does not spike, does not teach
    these checks at S.
- **Price.** About 2.2 h on three RTX 3090s at about $0.21 an hour, $1.40, capped at
  $2.00 (`pilot-l96.yml`).

### What the fix arm found

**Neither is proposed.** At λ = 96 the clip is gone, and the cost to the rest of the
text is smaller but still there. The tables are in [RESULTS.md](RESULTS.md).

| against T0 | Δ 977 checks | seeds up | Δ valid | Δ probe | Δ skills | Δ grounding | Δ belief | Δ text bpc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D96 | −6.0 (+15, −13, −20) | 1/3 | −1.56 | −1.34 | −1.3 | +2.7 | +2.7 | −0.0005 |
| SD96 | −15.3 (+7, 0, −53) | 1/3 | −1.64 | −1.31 | −1.0 | +2.3 | +3.7 | −0.0137 |

- **The gradient held to the prediction.**
  - Median 0.43 and 0.41 against T0's 0.36; 90th percentile 0.81 and 0.77, near the
    0.89–0.91 predicted.
  - Steps clipped fell from 55% to 4.2% and 3.6%.
  - The decision tokens carried 1.8% of the loss.
- **The «unknown» prior is gone.** «Unknown» to answerable questions is back at T0's
  rate (1.6–2.1%).
- **The targeted answers gained, a little.** Over three seeds, valid's «unknown»
  answers were right 27 (D96) and 52 (SD96) times more, and pretend's 25. The other
  answers, about 49,700 a seed, lost 1.55 and 1.78 points, most in follow-ups,
  arithmetic and conversation. Facts at 3,000 steps still came at about half T0's
  rate (6–9% against 10–16%) and nearly caught up by the end.
  - So the weight still slows the rest without the clip. One guess: its gradient
    still varies twice as much as T0's, which raises Adam's second moments. Not
    tested.
- **Soft targets lowered the text's loss at every seed** (−0.012, −0.024, −0.005 bpc):
  FAGI's soft-target result, in the main model. No check rose with it, and it costs
  1.06× the time.
- **Spend:** $1.57.

So a weight on the deciding token does not pay at S on this corpus, at either dose.
§6's candidate 2, the decision term clipped apart, would remove only the clip, which
λ = 96 already removed, so it is not worth a run. What is left is soft targets alone,
for the text's loss: a question of its own, not run.

## The plan, fixed before the runs

- **Recipe:** `qwen3-s-c-fast-x3`: S, 8.9M parameters, the six languages of datasets
  0.30.0, the fresh pool ×4 read three times, the 79 skills under the strict gate, the
  books and the chat phase. Every arm runs with deterministic kernels.
- **Arms**, seeds 0, 1 and 2 paired (same initial weights, same batches):

  | arm | config | what changes |
  |---|---|---|
  | T0 | `qwen3-s-c-fast-x3-det` | nothing |
  | D | `qwen3-s-c-fast-x3-det-dw1000` | the decision token of a contrast answer ×1,000 |
  | SD | `qwen3-s-c-fast-x3-det-soft-dw1000` | D, and soft targets at the free draws |

- **Contrast answers:**
  - pretend, both ways: the text against the world (en, es, pl, uk);
  - mind: where one will look and what one thinks another believes, where the belief
    is not where the thing is; «no» to whether one knows;
  - episode counterfactuals;
  - «unknown» answers of `logic` and `unknown`.

  About 2,000 answers a language, each read 12 times a run.
- **Free draws:** each person's first name and surname where the text first names
  them, about 250,000 spans a language, and the values and places pretend draws.

### The decision weight is set by the share of the loss it carries

In FAGI the decision weight lifted the decision tokens to about 10–30% of the
gradient, against about 6.6% for weighting whole records. Here a contrast answer's
decision token comes once in about nine rows. So ×64, FAGI's value, would give the
decision tokens only about 1% of the loss.

The share Σ w on decision tokens ÷ Σ w, measured on the packed rows of the 0.30.0 pool:

- every batch of 32 rows, the epoch's first order;
- the main phase with 30% skill rows, which carry no codes;
- the chat phase on answers alone.

| λ | main phase: mean (median, p90) | chat phase: mean (median, p90) |
|---:|---|---|
| 64 | 1.0% (0.9%, 2.1%) | 2.6% (2.1%, 6.3%) |
| 128 | 2.0% (1.7%, 4.2%) | 4.9% (4.1%, 11.8%) |
| 256 | 3.9% (3.4%, 8.0%) | 8.8% (7.8%, 21.1%) |
| 512 | 7.4% (6.6%, 14.9%) | 15.1% (14.5%, 34.9%) |
| **1000** (from the two rows above) | **≈ 13.5%** | **≈ 26%** |

**λ = 1000** puts both phases inside FAGI's 10–30%. FAGI's own token-weight study
tried 1001.

Every train row of a run logs the share of its window (`decision_share` in
`metrics.jsonl`), and `run.json` keeps the run's share by phase
(`dataset.targets.decision_share`). A realised main-phase share outside 8–30% is
reported, not corrected.

### What is measured

All on the final model, in the chat template, unless said otherwise:

- **The 977 greedy checks** of `bench` (`training.bench --chat`), in total and by
  skill. Grounding (66), belief (28), logic (12) and `para_new` (240) are named in
  advance as the checks the targets aim at.
- **Exact valid and probe answers.**
- **Skills passing**, of 104 kinds.
- **Held-out text bits a character, and the train − valid gap** (what was learnt by
  heart). These are the soft targets' reliable effects in the FAGI line.
- **Unknown, both ways:**
  - the rate of «unknown» answers to answerable questions;
  - the rate of confident answers to unanswerable ones.

  Both come from the valid and probe answers, greedy at each token. Weighting
  «unknown» can teach a model to say it where it should answer.
- **Facts at several steps.** The valid answers of the fact-holding types (`known`,
  `about`, `geography`, `pretend`) at the 1,000-step checks, not only at the end.
  In FAGI the soft targets' gain on facts was faster extraction that T0 caught up
  with (39.8 points at 3,000 steps, 6.5 at 20,000).
- **Train wall time** and steps a second, on one GPU a seed.

### The decision rule

An arm is proposed as the default if:

- **at equal steps** it passes at least 5 more of the 977 checks on the mean of the
  three seeds, gains in at least two seeds, loses no more than 1 point of exact valid
  or probe answers, and no more than 2 skills;
- **and at equal wall time it does not lose:**
  - where an arm's wall time is within 1.02× T0's, equal time is equal steps;
  - otherwise the arm is read at T0's wall time, at the matching step of its
    1,000-step checks;
  - there, its valid and probe answers (corpus layout) must be no more than 0.5 points
    below T0's at the end, on the mean of the seeds.

  Read at an earlier step, the arm has not finished its learning-rate decay, so this
  reading is against it.

There is no time cap. The time cost of each arm is stated beside its gains. If both
arms qualify, the cheaper one in time is proposed, unless SD passes 5 more checks
than D. Otherwise `[targets]` stays default-off, and the per-skill numbers say why.

### Expectations

The FAGI review sets three:

- the transfer gain should be nearer W2's (+14 for the decision weight) than W1's,
  whose verbs carried a spelling cue;
- a final-step facts gain from soft targets is not expected;
- the decision weight's margin over a tuned group DRO was marginal, while its gain
  over plain training stood.

### Seeds: what three can tell

From the existing 977-check runs of S, M and L (`experiments/confirm_sat`, three
seeds each):

- **the total:** a seed's sd is 9.5 (S), 21.7 (M) and 14.6 (L). The paired
  difference between two arms of one seed has an sd of 11–33, median 15;
- **the targeted checks** vary less: grounding 29, 29, 27 of 66 at S, exact valid
  answers by 0.1–0.7 points.

With a paired sd of 15, the mean of n seeds has a standard error of 15/√n:

| seeds | 2 SE on the 977 | price for T0, D and SD |
|---:|---:|---:|
| 3 | ±17 | ≈ $2.7 |
| 9 | ±10 | ≈ $7.5 |
| 16 | ±7.5 | ≈ $13 |
| 36 | ±5 | ≈ $30 |

So the rule's +5 of 977 is inside the noise of three seeds: by chance alone, an arm
with no effect would pass that line about one time in four. Three seeds can show a
gain of about 17 or more on the total, and smaller ones on grounding, belief or exact
answers. The owner decides how many seeds to buy. The plan below is three, the
cheapest that pairs every arm.

## Machines

One RTX 3090 a seed trains the three arms in turn, in rotating order:

| seed | order |
|---|---|
| 0 | T0, D, SD |
| 1 | D, SD, T0 |
| 2 | SD, T0, D |

So the time cost is measured on one GPU. A fourth machine trains T0 seed 0 again
(tag `repeat`): the same final weights there are the determinism check.

The price at three seeds: about 4 hours on three RTX 3090s and 1.3 on a fourth, at
$0.18–0.25 an hour, about $2.7. The budget is capped at $3. It is launched only once
the owner says so.

## What happened in the runs

The plan held. Three things went wrong, and these were mended:

- **A run killed from outside.** Seed 2's first machine (in the UAE) stopped its SD run
  with SIGTERM right after the epoch-1 save. The signal came from outside the run, and
  its cause was not found; that host is marked bad. The harness of then could not
  resume, so its retries met the run's own folder and failed. Seed 2 trained again from
  the start on another machine (`pilot-s2.yml`). `run.py` now passes `--resume
  --save-minutes 10`, skips the arms it has records of, and only benches a run that
  finished.
- **No bench cases in the code sent.** `bench/run.py` and `bench/cases/` were not in
  the code archive, so the first arm to finish could not be benched. That was the
  repeat, and its run was lost with its machine. The archive holds them now
  (`training/cloud/ship.py`, with a test). The three machines still training got them,
  and the new `run.py`, over ssh before their first arm ended. The repeat trained again
  (`pilot-repeat.yml`).
- **Hosts that never started.** Seed 0's first two machines, both in California,
  never ran in 8 minutes or had not taken the code in 23. Both hosts are marked bad.

Every arm is timed by its run's own clock (run.json `seconds`), which goes on across
resumptions and leaves out loading the data. The first records also kept the wall time
of `training.train`, and the analysis reads neither that nor the harness's clock. The
equal-time readings use the training rows' clock, as planned. No arm was resumed.

## Running it

```bash
python -m training.pool 4 --lang de,en,es,fr,pl,uk --marks   # the pool and its marks, here
python -m training.cloud up experiments/generator_targets/smoke.yml   # tests and a sliver of each arm
python -m training.cloud up experiments/generator_targets/pilot.yml
python -m experiments.generator_targets.analyze --write
```

- `run.py` trains a seed's arms in turn and benches each.
- `training.cloud` makes the target codes at home and ships them with the pool.
- A launch file must list its `pip` packages: the launcher installs none by default.
