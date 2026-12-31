sha256 of every line after this one: c907bbb058f6421c35e666a37f3aaa1cd9011ea9b32dc8f0f99b266678718b49 · written 2026-12-31 05:33+01:00, before any run of this launch
# The decisive-words pilot: whole carriers, more one-word contrasts, the full-run weight

Fixed before any run of this launch. It runs only once the owner has approved it,
and the launch's report quotes that approval.

**The question.** Two data-level findings of the FAGI line, tried on the main model:
- **Whole carriers.** BPE that splits the deciding token cut the decision weight's
  gain from 88.6% to 63% (F2b).
- **Contrast density.** With a ninth of the contrast records, the gain was lost
  (rare64, R2-carrier).

On the real corpus, does either data change raise the share of held-out pairs
answered by the rule (the composition probe, `training/README.md#the-composition-probe`),
without a cost elsewhere?
- **TOK** keeps the decisive words whole: one token each.
- **MORE** gives pretend's one-word contrasts four times their distinct pairs.

Neither has a decision weight or soft targets.

A third arm asks the question the FAGI paper's review rates as its largest gap:
- **DW**, the decision weight on for the whole run.

On the real corpus it has been tried on three seeds (#523: D96, and D at ×1000) and early
only on twelve (A7b: grounding + belief +0.42, p 0.42). DW asks whether the full-run weight
gives a targeted gain over T0, on enough seeds to see one, without the general cost D96
showed.

## The rule

Two families of keys, each against the same T0 at the same seeds.

### Family A: the data arms

**Primary keys**, one per arm (TOK, MORE): the arm − T0 on the composition probe's
rule share in the chat layout (`summary.json` `composition.chat.mean.rule`, ×100),
paired by seed over seeds 0–11.
- Each is tested by the exact one-sided sign-flip test over all 4,096 sign patterns
  (`experiments.prereg.flip_p`).
- Holm's step-down over the two keys holds the family's α at 0.05.

**Guards**, each the mean paired difference against T0 over the same seeds. All three
must hold for an arm:
- valid ≥ −1.0 point (chat layout, exact answers);
- probe ≥ −1.0 point (chat layout, exact answers);
- `para_new` ≥ −4.0 checks (the bench in the chat template).

**Pass** is an arm's key rejected by Holm, with all three of its guards holding.
**Fail** is anything else. The report says which part failed: the gain not shown,
or which guard. The verdict is `experiments/decisive/analyze.py`, written before the
runs.

### Family B: the full-run weight

**Primary key:** DW − T0 on grounding + belief, the bench's checks in the chat template
(`bench_chat.by_skill`), A7b's key, paired by seed over seeds 0–23.
- It is tested by the exact one-sided sign-flip test over all 2^24 sign patterns. The
  differences are whole numbers, so the patterns are counted through the distribution
  of their sum (`analyze.exact_flip_p`).
- It is the only key of its family, at α = 0.05.

**Guards:** the same three as family A, on the mean paired differences over seeds 0–23.

**Pass** is the key below 0.05 with all three guards holding.
**Fail** is anything else, in one of two kinds:
- "the gain is not shown";
- "the gain is shown, with a cost" in the named guards.

**Why a family of its own.** DW asks another question, on another key: the paper's
real-corpus claim for the weight. Family A asks whether a data change composes. Holm
over all three keys would make each family's power hang on the other's arms.

**The margins, and why.** They are those of the FAGI line's registration A7b, so the
two read alike.
- **valid and probe, 1 point:** what the integration pilot accepted.
- **`para_new`, 4 checks:** T0's own spread from seed to seed (sd 4.2 on 0.30.0).

**Reported, deciding nothing:**
- the rule share in the corpus layout, and the `world` and `seen` shares;
- grounding + belief (for TOK and MORE), the 977 checks and the «unknown» rates;
- DW's composition rule share, its decision share of the loss, and its gradient norms
  with the share of steps the clip cuts;
- the tokens a record (TOK) and the time × T0.

## Power, from simulation

The probe is new, so its paired sd is taken from its nearest measured kin: pretend's
exact-answer accuracy in the generator-targets pilot, paired arm − T0 at seeds 0–2.
The pooled sd of D96 and SD96 about their arm means (4 degrees of freedom) is 1.8 in
valid and 6.4 in probe. The probe is drawn as valid is, from pairs as unseen as
probe's names, and it has 450 records a language where valid has a few dozen of
pretend. The design assumes 4.0 and is checked at 6.4.

`python -m experiments.prereg power`, with α = 0.025 for the first step of Holm over
two keys:

| paired sd | seeds | MDE at 80% power | power for +5 | power for +8 |
|---:|---:|---:|---:|---:|
| 4.0 | 10 | 4.0 | 0.93 | 1.00 |
| **4.0** | **12** | **3.6** | **0.97** | **1.00** |
| 6.4 | 10 | 6.4 | 0.60 | 0.93 |
| 6.4 | 12 | 5.7 | 0.70 | 0.97 |

- **n = 12 is chosen.** At the assumed sd it finds +5 points of rule share 97% of the
  time. At the pessimistic sd it finds +8 points 97% of the time.
- An arm with no gain passes at most 2.5% of the time, Holm's first step.
- **Risk, stated now:** T0's rule share is not known before the runs. If its mean is
  above 95%, a +5 gain is out of reach and the key's power falls. The rule does not
  change for that.

**Family B.** The spread is A7b's: its twelve paired differences on grounding + belief
(D96-early − T0: −5, −7, −5, −3, +6, +7, +4, 0, +10, +1, +2, −5) have an sd of 5.53. The
power is computed with `python -m experiments.prereg power --diffs <those> --seeds n`, at
α = 0.05.

| seeds | MDE at 80% power | power for +5.3 (D96 on 0.30.0) | power for +4 | power for +2.65 (half) | no gain passes |
|---:|---:|---:|---:|---:|---:|
| 20 | 3.26 | 1.00 | 0.92 | 0.67 | 0.055 |
| **24** | **2.82** | **1.00** | **0.97** | **0.75** | **0.049** |
| 28 | 2.72 | 1.00 | 0.98 | 0.79 | 0.051 |

- **n = 24 is chosen.** It finds D96's three-seed gain at any spread like A7b's, and
  half of it three times in four. 28 seeds would buy four points of power at half the
  gain for 8 more runs.
- **The guards' noise** at 24 seeds is small (valid's paired sd was 0.89, so a standard
  error of 0.18). An arm with D96's cost on 0.30.0 (valid −1.56, probe −1.34,
  `para_new` −6.3) fails them.

## Arms, seeds and runs

| arm | config | seeds | new runs |
|---|---|---|---:|
| T0 | `qwen3-s-c-fast-x3-det` | 0–23 | 24 |
| TOK | `qwen3-s-c-fast-x3-det-whole` | 0–11 | 12 |
| MORE | `qwen3-s-c-fast-x3-det-more8` | 0–11 | 12 |
| DW | `qwen3-s-c-fast-x3-det-dw64` | 0–23 | 24 |

- **TOK.** The BPE learns its merges from train together with each decisive word
  repeated (`[data] whole = true`), at the same 8,192 vocabulary, so the parameters
  are the same. The decisive words are the ones the generator's marks point at: each
  contrast answer's deciding word, and pretend's turned values. Before the run, the
  tokenizer is checked to give each of them one token.
  - On T0's tokenizer (`bpe8k-de-en-es-fr-pl-uk-d0.34.0-chat-digits`), 370 of the 469 deciding
    words and 294 of the 383 values are split inside a piece the pre-tokenizer keeps
    together: 46% of their occurrences each. As one list over the six languages, 389
    of the 521 decisive words are split. TOK's tokenizer splits none, at the same
    8,192 tokens.
  - The names are left out: 51,550 of 52,046 name words are split, and a vocabulary
    of 8,192 cannot hold them.
  - The counts are in `splitcount.json`.
- **MORE.** `[data] pretend_per = 8`: each capital's and language's fact told with
  eight false values in all rather than two, read like the release's pretend records.
  - None of the new pairs is `made`'s or the probe's, so the probe stays unseen in
    every arm.
  - A continent has six values, three of them the probe's, so it gains at most one.
- **DW, and why 64.** It is a density-normalised D96: λ = 64 on the decision token of
  every contrast answer, for the whole run, main and chat phases alike. It is sized by
  the decision term's share of the gradient, as F50 taught, not by its share of the loss.
  - On 0.30.0, D96 kept the clip's 90th percentile under 1.0 in every window, and the
    clip cut 4% of steps. Its decision tokens carried 1.8% of the loss.
  - 0.34.0's pool holds 1.47 times the decision marks a character: 49.3 against 33.6 a
    million.
  - At 96 those tokens would carry about 1.47 times D96's gradient. The prediction then
    puts the 90th percentile over the clip.
  - So the weight is 96 / 1.47 = 65, rounded to 64. It carries D96's share: about 1.8%
    of the main phase's loss.
  - It is not a per-batch normalisation. §6's candidate 1 left the gradient's spikes
    as they were, and candidate 2 needs a second backward pass.
  - The runs log the clip and the share, which decide nothing.
- **Seeds and order.** Each seed's arms train in turn on one machine, the order
  rotating by seed:
  - **Seeds 0–11, all four arms:** T0, TOK, MORE, DW at seeds 0, 4 and 8; TOK, MORE, DW,
    T0 at 1, 5 and 9; MORE, DW, T0, TOK at 2, 6 and 10; DW, T0, TOK, MORE at 3, 7 and 11.
  - **Seeds 12–23, T0 and DW:** T0 first at the even seeds, DW first at the odd, two
    seeds a machine.

  All are deterministic (`training/README.md#deterministic-runs`), so T0 serves every
  arm at its seeds.

## Code

The base is commit `7b7a7bcc3a4f` of `claude/decisive-pilot`. It stacks #511 (the marks),
#558 (deterministic runs), #559 (the composition probe), #561 (this pre-registration's tool)
and, for DW, #512's targets trainer, ported onto 0.34.0's training code. The sha256 prefixes:
- `nsm/core/pretend.py` 6001eed1ad97
- `nsm/core/corpus.py` 0745f5df2d4e
- `nsm/core/names.py` ff13831037ab
- `training/train.py` 8f2024014db8
- `training/tokenizer.py` f480fb293b77
- `training/composition.py` bd812db5ae28
- `training/data.py` 29d188b317e1
- `training/targets.py` 5136a399d956
- `training/pool.py` 42738573645e
- `training/common.py` 246ea0abbee3
- `training/cloud/ship.py` 858d154490f9
- `training/cloud/config.py` e9b3b7660d12
- `training/cloud/__main__.py` 72c33766caeb
- `training/configs/qwen3-s-c-fast-x3-det.toml` 6cbf5c2ff089
- `training/configs/qwen3-s-c-fast-x3-det-whole.toml` f9885cd5a85b
- `training/configs/qwen3-s-c-fast-x3-det-more8.toml` 6dae7337dae7
- `training/configs/qwen3-s-c-fast-x3-det-dw64.toml` 2d84fc5ad84c
- `experiments/prereg.py` c87780e9b344
- `experiments/decisive/run.py` 80379c357c65
- `experiments/decisive/analyze.py` 4985b900661e
- `experiments/decisive/launch.yml` 866878a5f4e2
- tokenizer `bpe8k-de-en-es-fr-pl-uk-d0.34.0-chat-digits`: tokenizer.json dbf85adc0fc9
- tokenizer `bpe8k-de-en-es-fr-pl-uk-whole-d0.34.0-chat-digits`: tokenizer.json c7f7534f5cd6

## Before the runs

- **A cloud smoke of the four arms** (`smoke.yml`: `smoke: true`, one machine,
  about $0.15) must go end to end first: training, the chat phase, the composition
  probe's report and the bench. It decides nothing, and its runs are not the pilot's.
- **What has passed here**, on CPU:
  - the three data arms read their data, tokenizer and pool;
  - DW's marks and target codes are made for 0.34.0's pool, which leaves its `train.txt`
    as it was;
  - the probe is scored in every evaluation;
  - MORE reads its extra records and TOK reads its own tokenizer.

## Cost and caps

- 72 runs on 18 RTX 3090 machines at up to $0.25 an hour, four runs a machine:
  - twelve machines take one seed's four arms (seeds 0–11);
  - six take two seeds' T0 and DW (seeds 12–23).
- A run takes about 1.1 hours, including data loading and the bench. DW costs what
  D96 did, 1.00× T0.
- The estimate is about $19: 80 run-hours plus about 11 machine-hours of start and
  linger, at about $0.21 an hour. Wall time is about 5 hours.
- The cap is **$24** (`budget: 24`), with `max_hours` 6 and a linger of 20 minutes.

**What it can change:**
- **Family A:** whether either data-level change of the FAGI line belongs in the main
  recipe.
- **Family B:** whether the paper can claim that a full-run decision weight gives a
  targeted gain on a real corpus, and at what cost.

On a pass, the arm goes to the owner as a default candidate. On a fail, it is reported
as tried at S, with which part failed.

## Deviations

Any change after line 1 is hashed goes into a numbered list, with its time and
reason, in `DEVIATIONS.md` next to this file.
