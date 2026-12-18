# Skills over text: the symbolic skills in the main model's training

The main model should learn the 79 symbolic skills of the catalogue and
keep the text quality it has without them. This design adds the skills
on top of the text: the model reads the corpus for the same epochs as
before, and the skill records come in addition, so the run gets longer
as the skills need more data. Skill data is counted in records per
skill, never as a share of a fixed run.

Two stages, three seeds each, at size S (8.9M parameters) and, for the
first, also XS (4.5M):

1. **How much** (Q1): 8,000, 32,000 and 128,000 records a skill against
   text alone, at two sizes, and twice the text at S.
2. **When** (Q2–Q4): 32,000 records a skill spread evenly, rising
   towards the end, as a final phase, in blocks, and with easier skills
   first.

Both stages fit one launch: 42 runs, about 28 GPU-hours on RTX 3090s,
$6–7 at vast.ai's prices. Nothing has been run. The expected winner is
the even spread at the dose stage 1 picks; section 6 says why.

## 1. What this rests on

From [experiments/README.md](../experiments/README.md) and the
catalogue ([experiments/catalogue](../experiments/catalogue/README.md)):

- **Fresh records, decidable prompts, written steps** (F1, F12, F16).
  With them a 0.8M model learns 80 of the 81 skills alone. Alone, a
  median skill needs 500 steps of 256 records (128,000 records), 56
  skills need at most 1,000 steps (256,000), and the slowest up to
  9,750 (2.5M). Four languages and six headers cost up to 2× (F5).
- **In one model, the limit is data per skill** (F17). On all 81 skills
  for 40,000 steps, a uniform mix passes 50 (52.7 at 3.2M): each skill
  gets about 126,000 records, and every skill it passes in all seeds
  needs at most 256,000 alone. Schedules that take data off mastered
  skills forget a third of them; none ends above the uniform mix.
- **At a fixed budget, skills cost text** (F10). In `qwen3-s` runs of
  12,300 steps, symbolic records at 0.87% of the tokens cost nothing
  measurable, at 5% about twice their share, and read first until
  learned they were the worst arm and were forgotten within 15–200
  steps of text. Part of that cost is text they pushed out of a fixed
  budget. Here no text is pushed out.
- **Size buys speed; a BPE that glues digits costs arithmetic** (F18,
  F19). On a 26-skill panel, four layers of width 64 learn every skill
  alone, and larger models learn them in fewer steps (median 1,500 at
  4 × 64, 1,000 at 4 × 128, 750–875 at width 256). The main model's BPE
  loses four arithmetic skills that the same BPE with each digit apart
  learns.
- **S has room for more text.** On fresh stories and talks, S trained
  twice as long nearly matched M on the template bench (the unmerged
  `train/fresh-records` branch). Ten epochs of the release do not yet
  wear it out, so the text dose is a question too.

The owner's priorities: first the best abilities for a model of limited
size, with data and steps free to grow; then training speed.

## 2. The unit: records per skill, on top of the text

A config says how many records of each skill the run trains on
(`[skills] records`) and how many epochs of the corpus it reads
(`[train] epochs`). The run's steps follow:

    steps = (epochs × corpus rows an epoch + records × skills ÷ records a row) ÷ batch

On datasets 0.14.0 with the 8k BPE tokenizer (measured):

| | |
|---|---:|
| corpus rows an epoch (natural records; the release's `symbolic` left out) | 42,958 (1,343 steps of 32) |
| skills | 79 |
| skill records a 512-token row | 11.43 (42 tokens a record) |
| steps a 1,000 records per skill add | 216 |

The run measures records a row itself at its start (`data.SkillStream.records_per_row`),
so the same config trains the same records per skill on another
tokenizer or dataset, with as many more steps as that takes.

| records a skill | skill steps added | at 10 epochs: steps, skill share of rows | at 20 epochs |
|---:|---:|---|---|
| 0 | 0 | 13,425 | 26,849 |
| 8,000 | 1,728 | 15,153, 11.4% | 28,577, 6.0% |
| 32,000 | 6,912 | 20,336, 34.0% | 33,761, 20.5% |
| 128,000 | 27,647 | 41,071, 67.3% | 54,496, 50.7% |
| 512,000 | 110,587 | 124,011, 89.2% | |

128,000 is what a median skill took alone at 0.8M; 8,000 and 32,000
are a sixteenth and a quarter of it, in case a model ten times larger,
on BPE tokens, learns from fewer.

Every run keeps what it trained: metrics.jsonl has, at each evaluation,
the skill rows and each skill's records trained so far; summary.json
has the records each skill had when it first passed 90%
(`passed_records`); run.json has the records each skill had in all.
So one run gives every skill's records-to-pass in the mix, the number
Q1 asks for, and no run needs a fixed budget.

### What the code adds

All of it in the skill stream (`training/data.py`, `training/train.py`);
a config without the new keys trains as before.

- `[skills] records` instead of `share`: records per skill over the
  run. A `Plan` lays the skill rows out over the run's rows by a
  profile, and each epoch is its corpus rows plus the skill rows that
  fall between its first corpus row and the next epoch's.
- `[skills] profile`: where the skill rows come (`data.before`), each
  averaging the run's share. `even`; `rising` (`rise_from`, 0.25: from
  a quarter of the average share to 1.75 of it); `late` (`phase_share`,
  0.8: none, then a last phase at 80% skill rows, as long as the
  records need); `blocks` (`blocks`, 10: blocks of skill rows alone,
  one in the middle of each tenth of the run).
- `[skills] schedule = "ordered"` (`warmup` 0.3, `floor` 0.1): a skill
  comes in at full weight once the run is `warmup × depth ÷ deepest`
  of the way through, its depth the longest chain of prerequisites in
  the pilot's graph (`Kind.needs`); before that it has `floor` of it.
  Weights are normalised, so no skill ever falls below its uniform
  share once it is in (F17), and after the warm-up all are uniform.
- With a plan, each epoch draws its skill records in 8 parts (more
  where a part would pass 8,192 rows, to keep memory low), each by
  the schedule's weights where it comes in the run, in batches of 256
  seeded by the run, the part and the batch. A large part is drawn by
  worker processes (`NSM_SKILL_WORKERS`, up to 8): the same records
  as one process would draw, 7× faster. One process draws a record
  in about 0.17 ms, which at 128,000 records a skill would add half a
  run's time.
- `training/cloud`: a config row of a launch file may give a `weight`,
  the run's steps over its corpus epochs' steps, so the runs share out
  evenly over the machines.

## 3. Questions and arms

All arms: `qwen3-s` (or `qwen3-xs`) as trained so far, the corpus's
natural records (`[data] weights = { symbolic = 0 }`), the 79 skills
from `nsm.core.symbolic` in the four languages, held out by key, 512
held-out records a skill. One optimiser and one learning-rate schedule
a run (warm-up 200 steps, constant, linear decay over the last fifth),
evaluation every 250 steps, three seeds; a seed starts from the same
weights in every arm.

### Q1. Budget: how much text, how many skill records, how many steps

**Stage 1**, every skill arm `even` and `uniform`:

| size | text | 0 (control) | 8,000 a skill | 32,000 | 128,000 |
|---|---|---|---|---|---|
| S | 10 epochs | [qwen3-s-text](configs/qwen3-s-text.toml) | [qwen3-s-r8k](configs/qwen3-s-r8k.toml) | [qwen3-s-r32k](configs/qwen3-s-r32k.toml) | [qwen3-s-r128k](configs/qwen3-s-r128k.toml) |
| S | 20 epochs | [qwen3-s-text-e20](configs/qwen3-s-text-e20.toml) | | [qwen3-s-r32k-e20](configs/qwen3-s-r32k-e20.toml) | |
| XS | 10 epochs | [qwen3-xs-text](configs/qwen3-xs-text.toml) | [qwen3-xs-r8k](configs/qwen3-xs-r8k.toml) | [qwen3-xs-r32k](configs/qwen3-xs-r32k.toml) | [qwen3-xs-r128k](configs/qwen3-xs-r128k.toml) |

What it measures:

- skills passing at the end against records a skill, at two sizes: the
  dose-response curve, and how it moves with model size;
- each skill's records at its first pass (`passed_records`), from the
  128,000 runs: the records each skill needs in the mix at this size,
  to set beside C1's records alone at 0.8M;
- what the skills cost the text, against the control of the same size
  and text epochs, and whether 20 epochs of text change that cost or
  the text itself.

**Stage 1b**, only if stage 1 says so (section 4):
[qwen3-s-r512k](configs/qwen3-s-r512k.toml), 512,000 records a skill,
for the slow skills that need 1,000–9,750 steps alone.

### Q2. Timing: spread, blocks, or a final phase

**Stage 2**, at S, 10 epochs of text, 32,000 records a skill (stage 2
uses stage 1's even arm). Each arm has the same records of each skill,
the same corpus rows and the same steps; only where the skill rows
come differs. The share of skill rows in each tenth of the run:

| arm | config | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th | 9th | 10th |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| even | [qwen3-s-r32k](configs/qwen3-s-r32k.toml) | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 |
| rising (Q3) | [qwen3-s-r32k-rising](configs/qwen3-s-r32k-rising.toml) | .11 | .16 | .21 | .26 | .31 | .37 | .42 | .47 | .52 | .57 |
| late | [qwen3-s-r32k-late](configs/qwen3-s-r32k-late.toml) | 0 | 0 | 0 | 0 | 0 | .20 | .80 | .80 | .80 | .80 |
| blocks | [qwen3-s-r32k-blocks](configs/qwen3-s-r32k-blocks.toml) | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 |
| ordered (Q4) | [qwen3-s-r32k-ordered](configs/qwen3-s-r32k-ordered.toml) | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 | .34 |

- **late** is the final phase large models use for math and code: a
  share kept low (here none) through most of training and raised for
  the end, the learning rate's decay inside it. At 32,000 records a
  skill it starts at 57.5% of the run, so it takes in the decay (the
  last 20% of the steps), and keeps text at a fifth of its rows. It
  never cuts a mastered skill: nothing is mastered before it.
- **blocks** puts each tenth's skill rows in one unbroken block in the
  middle of the tenth: 691 steps of skills alone, 1,343 steps of text
  between blocks, 671 before the first and after the last, so the run
  ends on text. It is the one arm that cuts mastered
  skills to nothing between blocks, against F17: it tests whether
  F10's forgetting holds in the main model.
- "Skills first until learned" is left out: it was the worst arm of
  F10, and the corpus forgot it.

### Q3. Share over time: constant or rising

**rising** grows the share in a straight line from 0.085 to 0.595.
No arm lowers the share once it has risen, so no mastered skill is
cut below its uniform share (F17), blocks aside. A rising share gives
the text more of the model early and the skills more of the decay.
At higher doses the slope must be gentler: with 128,000 records a skill
(an average share of 0.67) a rise from 0.25 would need more than all
the rows at the end, and the plan refuses it (`Plan` checks every
profile's peak).

### Q4. Variety and order

Every arm keeps the stream's variety: fresh records from the
generators, each skill drawn at random by its weight, in random
languages, packed in random order, held-out problems never trained.

**ordered** keeps the benefit of order without the cut that cost C3 a
third of its skills. The 79 skills have prerequisite depths 0 to 11.
At the start the 5 skills with none get 6.4 times their uniform share
and the deepest 0.64 of it. Each skill comes in at its depth's point
of the first 30% of the run and is never lowered below uniform after;
from 30% on all are uniform. Over the run, the skills without
prerequisites get 1.34 times the records of `even` and the deepest
0.76: order costs the hardest skills a quarter of their data, which
F17 says is what decides. The arm asks whether order is worth that.

## 4. What is measured, and the decision rule

**Text**, natural records only (every record type but `symbolic`,
pooled over the four languages from each evaluation's `types` sums,
as `training/foundations/analyze.py` pools them):

- natural valid bits per character, final model;
- natural valid answers right and natural probe answers right, final
  model;
- the bench (`python -m training.bench <run>`): its natural cases (all
  but the 40 `symbolic_*`), and the 40 symbolic ones on their own;
- effective natural data along the run (Hernandez et al. 2021, as in
  foundations): the natural tokens the control needed to reach the
  arm's natural valid bpc, over the natural tokens the arm read, in the
  constant-rate part of the run. With text held fixed, 1 means the
  skills cost the text nothing.

**Skills**, each skill on its 512 held-out records, greedy and exact:

- skills passing 90% at the end (`summary.json` `skills.passed`, of 79),
  and passing in all three seeds;
- mean share right (`skills.mean`) and by language (`skills.by_lang`);
- each skill's records at its first pass (`skills.passed_records`) and
  its step (`skills.passed_at`);
- forgetting: skills at 90% at some evaluation and below at the end
  (from metrics.jsonl `skills.accuracy`).

**Steps and time**: steps, and GPU seconds of training
(`run.json` `train_seconds`).

**Decision rule.** Each arm is compared with the text-only control of
its size and text epochs, seed by seed (the same seed starts from the
same weights).

1. *Text kept*: the mean difference in natural valid bpc is at most
   +1.0 thousandths of a bit, and natural valid answers and natural
   probe answers each lose at most 0.5 points. (At 0.87% of a fixed
   budget, foundations measured +0.48 ± 0.95 thousandths and 0.2
   points: neutral; at 5%, +2.39 and 0.6: a cost.) The bench is
   reported, not gated: its 343 natural questions, many of them one
   story in four languages, are weaker evidence than about 24,000
   valid answers.
2. Among arms that keep the text, the most skills passing at the end,
   mean over seeds.
3. Arms within 2 skills of the best are tied; of those, the fewest
   steps wins (priority 2), then the lower natural valid bpc.
4. A stage-2 arm replaces `even` only if it passes at least 2 skills
   more on average, and more in at least 2 of the 3 paired seeds.

How the stages use it:

- **Records a skill (R\*)**: the smallest dose of stage 1 that keeps the
  text and passes within 2 skills of the best dose, at each size.
- **Stage 1b** runs if 128,000 passes at least 5 skills more than
  32,000 at S, with the text kept: the curve has not flattened.
- **Text epochs (E\*)**: 20 if `qwen3-s-text-e20` beats `qwen3-s-text`
  by at least 0.5 points of natural valid answers; the skill cost is
  then read from `qwen3-s-r32k-e20` against `qwen3-s-text-e20`.
- **Timing**: stage 2 is run at 32,000 records a skill to fit in the
  same launch. If R\* differs, the stage-2 winner and `even` are run
  again at R\* (6 runs) before the recipe is fixed.

The answer to Q1 is then a recipe a size: E\* epochs of text, R\*
records a skill, and the steps they take by the formula in section 2.

## 5. Cost

Times measured on RTX 3090s: S trains a step in 0.075 s (a
foundations run: 919 s for 12,300 steps), XS in about 0.046 s (0.62 of
S in the local runs of datasets 0.1.0); an evaluation with the skills
takes about 9 s at S and 6 s at XS, every 250 steps; 2 minutes a run
for the rest. vast.ai's 3090s cost about $0.20 an hour, $0.23 with the
machines' setup in the foundations launch.

| stage | runs | steps a run | GPU-hours | dollars |
|---|---:|---|---:|---:|
| 1: S, 10 epochs | 12 | 13,425–41,071 | 8.7 | 1.7–2.2 |
| 1: S, 20 epochs | 6 | 26,849–33,761 | 5.8 | 1.2–1.5 |
| 1: XS, 10 epochs | 12 | 13,425–41,071 | 5.7 | 1.1–1.4 |
| 2: S, timing and order | 12 | 20,336 | 7.9 | 1.6–2.0 |
| **one launch, stages 1 and 2** | **42** | | **28.1** | **5.6–7.0** |
| 1b: S, 512,000 a skill, if needed | 3 | 124,011 | 11.5 | 2.3–2.9 |

[cloud-skills-over-text.yml](cloud-skills-over-text.yml) has stages 1
and 2 on 14 machines, about 2 GPU-hours each, about 2.5 hours from
start to end, budget $9.
[cloud-skills-over-text-r512k.yml](cloud-skills-over-text-r512k.yml)
has stage 1b, budget $4. Before the launch, run one config's smoke
locally (rule 11 of experiments/README.md):

```
python -m training.train training/configs/qwen3-s-r32k-late.toml --smoke --force --cpu
python -m training.cloud up training/cloud-skills-over-text.yml
```

## 6. What I expect, and why

These are guesses, to be checked against the runs.

- **Dose.** At S, 8,000 a skill passes the copying, counting and
  table skills that C1 learned in 250–500 steps alone; 32,000 most of
  the one-pass skills; 128,000 most of the 79 but the slowest dozen.
  The larger model and the BPE tokens pull against each other: more
  parameters learn from fewer records (F18), while BPE splits numbers
  into irregular pieces and costs the arithmetic skills (F19), which the
  digit tokenizer fixes. XS passes
  fewer at every dose, by a little at 8,000 and more at 128,000.
- **Text.** With no text pushed out, 8,000 a skill should cost nothing
  measurable. 32,000 (a third of the rows) may cost a little, and
  128,000 (two thirds) probably fails the text test at S and surely at
  XS: the cost is capacity, which grows with the skills' share at a
  fixed size. Twice the text should help the text by more than the
  skills cost it.
- **Timing.** `even` wins. Each arm gives each skill the same records,
  and F17 found that this, not the order, decides what passes; the
  uniform mix forgot only 4.7 of 54.7 skills in C3, so moving data to
  the end has little to recover. `rising` should tie within 2 skills:
  it gives the decay more skills and the early text more room, and the
  two roughly cancel. `late` probably passes the most skills at the end
  (they are learned at a high share and never left), but its decay is
  four fifths skills and so probably fails the text test. `blocks`
  should pass the fewest: F10 saw skills read alone forgotten within
  15–200 steps of text, and the run ends on 671 steps of it. `ordered`
  should pass the easy skills earlier and end with fewer of the deep
  ones, which lose a quarter of their records.

So the likely recipe is the even spread at the dose stage 1 finds, the
simplest stream there is. The runs earn their cost if `rising` or
`late` beats it by the rule, or if the dose curve says how far the
records must go at each size.

## 7. Crossing with the digit tokenizer

The digit tokenizer (#372) makes every digit a token of its own; a
config picks it with `digits = true` in `[data]`. Every config here sets
its skills in records a skill, not in rows or tokens, so a `-digits`
twin differs in that one key and trains the same records of each skill.
Its records are longer (29% more tokens for a skill record in English,
12.5 to 9.7 a row), so the run measures fewer records a row and takes
more steps for the same records: about 2,000 more at 32,000 a skill.
F19 makes it the cross most likely to add skills: on the 26-skill
panel, the digits apart learned the four arithmetic skills the BPE
lost. The cross that answers most for least: the controls,
`qwen3-s-r32k` and the stage-2 winner at S, three seeds each, with
`digits = true`, about 6 GPU-hours. Numbers in words, which another session is adding to the
corpus, change the text and so the controls: compare arms only within
one dataset version.

## 8. Limits

- One dataset version and tokenizer: the numbers of section 2 move
  with either, and the runs measure their own.
- Two sizes. "Model size is key" needs at least a third point; M
  (17.3M) at the chosen recipe is the next one.
- The corpus layout only. The chat runs (`qwen3-s-c`) read layouts and
  a chat phase; skills in the chat layout follow the same plan once
  the recipe is fixed.
- Three seeds, Student's t with two degrees of freedom: thresholds of
  section 4 are set near the spread foundations measured, so a small
  real cost can pass as none.
- Stage 2 at one dose. The timing effects may change with the dose;
  the rerun at R\* checks the winner only.

## 9. Reproduce

```
python -m unittest training.test_skills training.test_mix training.cloud.test_cloud
NSM_TRAIN_SMOKE=1 python -m unittest training.test_skills.Smoke     # two tiny runs on the CPU
python -m training.cloud up training/cloud-skills-over-text.yml      # stages 1 and 2
python -m training.cloud up training/cloud-skills-over-text-r512k.yml   # stage 1b, if needed
python -m training.bench <run>                                       # each final model's bench
```
