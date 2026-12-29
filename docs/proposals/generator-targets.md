# Proposal: what the generator knows, as training targets

Status: **postponed** (2026-12-29). The owner put the integration into the main pipeline
aside. #511 (the generator's marks), #512 (the trainer) and #523 (the results) stay
unmerged drafts. The code is default-off.

## Hand-over

**What was tried.**
- The generator marks what it draws freely: names at their first mention, pretend's
  turned values. It also marks the token where a contrast answer parts from its
  shortcut.
- The trainer can take soft targets at the free draws (`[targets] soft`) and weight
  the deciding token (`decision_weight`), in deterministic runs.
- Two one-pass tests ran on S (qwen3-s-c-fast-x3, datasets 0.30.0), three paired seeds
  each, against the same T0. They cost $4.27, with $0.26 of smoke runs.

**The verdicts.** None is proposed.

| arm | Δ 977 checks | Δ valid | Δ text bpc | steps clipped |
|---|---|---:|---:|---:|
| D, ×1000 | −53.0 | −7.7 | +0.033 | 55% |
| SD, ×1000 + soft | −52.7 | −8.0 | +0.017 | 55% |
| D96, ×96 | −6.0 | −1.6 | −0.0005 | 4% |
| SD96, ×96 + soft | −15.3 | −1.6 | −0.014 | 4% |

**What was learned.**
- A weight on rare tokens must be sized by its share of the gradient, not of the loss.
  At ×1000 they carried 14% of the loss and most of the gradient, and the clip slowed
  the rest of the text.
- At ×96 the clip and the «unknown» prior are gone. The targeted answers gain a
  little, and the other answers still lose about 1.6 points.
- Soft name targets lower the text's loss at every seed and move no check.
- T0 is bit-identical across machines, so these T0 runs can serve later arms, as long
  as the code and datasets are 0.30.0's.
- The cloud fixes are in #512: the bench cases sent with the code, and a harness that
  resumes.

**The open options**, none run:
- **Soft targets alone**, for the text's loss: about $0.70 for three seeds, at 1.06×
  time.
- **The data-level candidates of §5:** probe pairs as records, and the class written
  before the answer. They carried FAGI's largest gains.
- **The weight at a larger size.** Its cost here came from rare tokens and the clip,
  and a larger model may weigh it differently.

**Before picking it up again:**
- The branches are on 0.30.0, and main has moved on, to 0.31.1 at last look.
- #523's finding is numbered F50: check that number against main's findings at merge.
- After a rebase, train T0 again rather than reuse the pilot's runs.

The FAGI research line compared 25 ways to train small GPTs on toy worlds with what
their generator knows. It moves to its own repository; its paper reports the numbers
used here. Its practical result is short:

- Cheap changes at the target and data level win.
- Gradient-level methods (FAGI's projection, gradient filters) lost every comparison.

This page maps each finding onto this project. It names where each one applies in
`nsm/` and `training/` and what it should buy here. It then proposes the smallest
interface that carries what the generator knows to the trainer, and a one-pass pilot
that decides.

## 1. The findings and where they apply

FAGI's setting: char-level and BPE GPTs of 0.41M–10M parameters, two toy worlds (W1,
W2). Its 10M BPE grid (Bb) is closest to our S, 8.9M parameters with an 8k BPE. Each
result is the paired difference from plain training (T0) over seeds.

| finding | FAGI result | where it applies here | expected gain here | time cost | decision |
|---|---|---|---|---|---|
| **Soft targets at free draws.** Train on the generator's distribution of what could have been drawn, not the drawn token. | Held-out loss −0.048 nats a character. Random suffixes are no longer memorised (0% exact copies). Facts in an unseen wording +3.7 against T0 final at 0.41M. At 10M BPE: +1.0 (W1, not significant) and +2.2 (W2), with no gain in compositional transfer. Shuffled or uniform targets wreck the loss. | **Person names**, at their first mention in a record. Every record's names pass through one function, `names.told`, which knows each name's slot, case and first mention. **Pretend's turned-around values** (`pretend.py`: uniform over the other values). Not yet: story objects, colours and numbers (their spans are lost in `realize._fill`), or ages, prices and years in the one-pass modules. | Lower text bits, and fewer records learnt by heart. The one-pass records (pretend, mind, people, …) are read 10–12 times a run. Small gains on facts in new wordings (`para_new`) and on held-out names in `probe`. | ~1.0×: a softmax at a few positions a row | build |
| **Decision-token weight ×64 on contrast records.** Contrast records are those where one factor alone does not decide the answer. | Compositional transfer +32 / +14 points over the stronger T0 at 0.41M, and +31.6 / +73.1 at 10M BPE. Beats tuned group DRO and JTT. Weighting random records instead gives nothing (+3.2, not significant). | Answers where a known shortcut is wrong, and the generator knows both: **pretend** (the text against the world, F39's "learnt fact by fact"), **mind** (belief against reality), **episode** counterfactuals («Якби…»), and **«Невідомо»** answers (unknown, logic). Later: story false belief and followups. | The grounding (66), belief (28) and logic (12) checks of the 977, and the probe's records. The project's open failure F39 is exactly this case: a rule the model learns record by record instead of as a rule. | 1.01–1.17× in FAGI; here one decision token in about nine rows, so λ is set by the loss share (§3) | build |
| **Soft targets + decision weight.** | They combine at no cost. It is the strongest arm at 10M BPE (89% and 83% transfer) and keeps the soft loss. It stores no more facts than T0 final. | The two above together. In pretend, the turned value becomes unpredictable from memory, so the answer must be copied from the text, and its decision token is weighted. | the sum of both | ~1.0× | build: **the pilot's main arm** |
| **Probe pairs as text.** Write the missing minimal pairs into the corpus. | +45 / +21 at 0.41M, at 1.6–2× time. At 10M BPE +17.9 (not significant) and +81.9, at 1.9×. | A datasets change. Pretend (`SAME`), mind and episode already balance their pairs, so the missing pairs are those the probes hold out. | Overlaps the decision weight, which gets most of it at 1.0× | 1.6–2× | not now; a datasets PR if the pilot leaves a gap |
| **Writing the latent class before the answer.** | +60 / +18. It supervises an intermediate step rather than teaching the rule. | The corpus already writes steps for sums (`arithmetic`, `symbolic`, `estimate`) and reasons («Бо …»). A step before a grounding answer («У грі — Рим.») would change what readers see. | Uncertain: at 10M BPE +9.2 (not significant) and +54.6 | 1.04–1.21× | not now: owner's call on the format |
| **k = 4 fixed renders.** | Lower loss; the gain in facts fades by 20,000 steps. | The fresh pool (`training/pool.py`, `pool = 4`) already gives stories and talks anew. | already in | — | nothing to add |
| **Gradient-level methods** (FAGI, gradient filters, group DRO, JTT) | Dominated by the cheap arms at every cost. | — | — | 1.3–4× | do not port |
| **The determinism protocol.** | `CUBLAS_WORKSPACE_CONFIG=:4096:8` and deterministic algorithms make runs bit-identical across hosts at 1.12×. Without them, identical runs differ by about 7 points. | `training.train` sets neither. On this torch (2.13) SDPA's backward gave bit-identical gradients under deterministic algorithms, with no slowdown on the local GPU. | Paired comparisons that differ only in the treatment | ~1.0–1.1× | build as `--deterministic`; on for the pilot |

## 2. The interface

The generator gains a field on its records, `Item.marks`: what it knows of a span of
the text that the text does not say. No text changes, and `datasets/` keeps its format.
`nsm.diff` stays "the output is the same", because the marks are never written to the
release.

```python
@dataclass(frozen=True, slots=True)
class Mark:
    role: str        # "free": drawn here, not read from anything before it
                     # "answer": a contrast answer, which a known shortcut gets wrong
    line: int        # free: the line of the record's text the span is in
    at: int          # free: its first character within that line
    text: str        # free: the span's characters, checked when read
    alts: tuple      # free: ((form, weight), …), what could have been drawn there
    answer: int      # answer: which answer line of the record, counted from 0
    shortcut: str    # answer: what the shortcut answers instead ("" if not said)
    family: str      # "name", "pretend", "mind", …: for counts only
```

- **Names** are marked inside `names.told`, after the line's euphony and quotes, at the
  first mention of each person. Only the first name and the surname are marked, and
  each only where its own form stands in the text as declined. Their alternatives are
  the record's pool: first names of the slot's gender, mixed with the rare ones at the
  grammar's `rare` rate; surnames of the family list. Each is weighted by its share of
  the hash ring and taken in the case the text uses. A tuple is made once per
  language, part, gender and case, so the marks share it.
- **Pretend** marks the turned value in the text line as free. Its alternatives are the
  line rendered with each other value, so each form is exactly what the text would say.
  Both answers are marked as contrast: the text's answer (shortcut: the world's) and
  the turn to the world (shortcut: the text's). A record told as the world says it
  (`SAME`) has no contrast mark.
- **Mind** marks `look` and `thinks` answers where the belief differs from where the
  thing is (shortcut: the real place). It also marks `knows` answers of «Ні»
  (shortcut: «Так»).
- **Episode** marks the answer to a counterfactual where it differs from what happened.
- **Unknown and logic** mark «Невідомо» answers, with no shortcut said.

A module adds marks by an optional `marks(lang, record, text)` beside its `records`.
`__main__.build` calls it, and `told_of` renames a shortcut's names along with the
text. Positions that renaming moves are given by line and text, not by offset, and
are found again in the told line.

**The sidecar.** `python -m training.pool K --marks` draws every record of a pool
again with its marks: the stories and talks as the pool draws them, and the one-pass
records. It writes `marks.json.gz` next to `train.txt` in
`training/pools/d<version>-x<K>/<lang>/`: the alternatives once each in a table, and
each record's marks by its text. On datasets 0.28.0 at K = 4, about 103,000 of a
language's 161,000 records carry marks. They take about 3 MB a language and 3 minutes
to draw on 24 cores. `pool = 1` is the release's train split itself, so a ten-epoch
recipe reads marks the same way. A pool is drawn locally and shipped to the cloud
with the code, as now.

**The trainer** (`training/targets.py`, `[targets]` in a config):

```toml
[targets]
soft = true               # soft targets at the free draws the marks give
decision_weight = 1000.0  # the decision token of a contrast answer counts 1,000 times
```

- **Soft targets.** A free span's tokens are found in each layout (corpus, chat, plain)
  through the record's line map, since layouts re-tokenize the text. The alternatives
  are tokenized as the span is, with or without the space before it. The ByteLevel
  pre-tokenizer splits words on their own, so a name's tokens do not depend on what
  stands before it. The k-th token's target is the alternatives' distribution over
  the next token, given the span's own first k − 1 tokens: a trie, as in FAGI's
  `soft_rows`. A target that misses its own token skips the span.
- **The decision token** of a contrast answer is the one that covers the first
  character where the answer and its shortcut differ (FAGI: the answer's first token).
  «У шухляді.» against «У сумці.» is ` шухляді`. Its loss counts `decision_weight`
  times, in the main phase and in the chat phase.
- The loss is FAGI's: the sum of weight × loss over the targets, divided by the
  number of targets. The soft loss is −Σ p log q at the marked positions.
  Without `[targets]`, the loss is `F.cross_entropy`, unchanged.
- Each position gets a code: 0 plain, 1 decision, 2 + n the n-th distribution. The
  codes ride in the high bits of the packed ids, so the skill, book and instruction
  rows that are mixed in keep them as they are. Skill and book rows carry none. The
  trainer splits them off before the model reads the ids.
- Working the codes out takes about two minutes a language. So they are written once
  beside the marks, per tokenizer (`codes-v1-*.npz`, about 5 MB a language). The
  files hold every code, and a run keeps those its config asks for. On 0.28.0 the six
  languages need 47,000 distributions, and the ids have room for 262,000.
  `training.cloud` makes the files at home and ships them.
- A config with targets has a name of its own (`…-soft-dw1000`), so its runs' ids never
  meet T0's; a test holds every config to it.
- `--deterministic` (`[train] deterministic = true`) sets
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA starts and turns on deterministic
  algorithms. It does not change the run's id, and `run.json` records it.

## 3. The pilot

The plan is in [experiments/generator_targets](../../experiments/generator_targets/README.md),
fixed before the runs:

- **Recipe:** `qwen3-s-c-fast-x3`, the knee of the time curve and the candidate default
  (S, 8.9M, about an hour on an RTX 3090). Datasets 0.30.0, `--deterministic`.
- **Arms**, seeds 0–2 paired: T0, D (the decision weight alone), SD (soft targets and
  the decision weight).
- **λ = 1000, set by the loss share.** A contrast answer's decision token comes once in
  about nine rows here. At FAGI's ×64 it would carry about 1% of the loss. At 1000 it
  carries an estimated 13.5% in the main phase and 26% in the chat phase, inside the
  10–30% at which the decision weight worked in FAGI. Each run logs the share it saw.
- **Measured:**
  - the 977 checks (grounding, belief, logic and `para_new` named in advance);
  - exact valid and probe answers, skills;
  - held-out bits and the train − valid gap;
  - «unknown» said to answerable questions, and answers given to unanswerable ones;
  - the facts at several steps;
  - wall time.
- **Rule:** an arm wins at equal steps (+5 of 977 on the mean and in two of three
  seeds; no more than a point lost on valid or probe answers, nor two skills), and does
  not lose at equal wall time. The time cost is stated, not capped.
- **Seeds:** the paired sd of the 977 between two arms is about 15. So three seeds see
  a gain of about 17 or more on the total, and +5 needs about 36 seeds ($30). The
  owner decides how many to buy.
- **Price at three seeds:** about $2.7, capped at $3.

## 4. What is left out, and why

- **Story objects, colours and numbers as free draws.** Their spans are lost in
  `realize._fill`. Marking them would need markers like the names', through the
  realizer. That should wait until the names show soft targets pay here.
- **State-change contrast in stories** ("where is it now", when it was moved). It is
  the largest contrast family. The question would have to be asked of the opening's
  world as well as the final one. That is a follow-up, once the one-pass families show
  the weight teaches the rule here.

## 5. Phase 2, for the owner to decide after the pilot

FAGI's two largest transfer gains change the datasets or what readers see. So they
are not built. What each would change:

### Probe pairs as records

In FAGI, writing the missing minimal pairs into the corpus gave +45 (W1) and +21 (W2)
points of compositional transfer at 0.41M. At 10M BPE it gave +17.9 (not significant)
and +81.9. In the toy worlds it cost 1.6–2× time, because the pairs were a large part
of the corpus there.

Here a pair is a record that differs from a contrast record in the one fact that
decides, and has the other answer:

- **Grounding.**
  - The pretend records turn every geography fact. Their pair says the fact as the
    world does, in the same frame («У грі … столиця Польщі — Варшава»), so the text
    decides both ways. Science already keeps one such record in four (`SAME`).
  - The bench's physical-world cases (41 of the 66 grounding checks) have no records
    at all: a glass that falls on a bed and does not break, a key that floats in a
    tale. Their pairs are a new family of stories, where a thing behaves against the
    world and the questions are asked of the text, with its twin where it behaves as
    the world says.
- **Mind.** The same events with the one who looks staying in the room, so belief and
  reality agree and the answer moves with them.
- **Unknown and logic.** The same facts with the missing one said, so «unknown»
  becomes an answer.

What it changes:

- the datasets: new records of `pretend`, `mind`, `logic` and `unknown`, and a pack of
  physical-world stories;
- about 2,000–10,000 records a language, 1–6% of train tokens, and a minor version;
- time grows with the tokens, so about 1.01–1.06× in the knee recipe, far below FAGI's
  1.6–2×.

The decision weight already gets most of FAGI's pair gain at no data cost. So this is
worth it where the pilot shows the weight moving a check, and a gap left where no
record shows the move (the physical-world grounding).

### The class written before the answer

In FAGI, writing the deciding latent before the answer gave +60 (W1) and +18 (W2) at
0.41M. At 10M BPE it gave +9.2 (not significant) and +54.6, at 1.04–1.21× time. The
review reads it as supervising an intermediate step rather than teaching the rule:
without the step written at test time (`RA_unstated`), it falls below chance.

Here it is a step at the start of a contrast answer:

- «< У грі — Рим.» against the world's «Варшава»;
- «< Він не бачив, як м'яч переклали, тож шукатиме в шухляді.»;
- «< У тексті не сказано, де живе Назар: невідомо.».

The corpus already writes such steps for sums, estimates and the symbolic skills, and
the reasons of «Бо …».

What it changes:

- what readers see: the answers of those families get a written step;
- their exact-match answers in valid and probe, which the bench reads by keyword, so
  the bench keeps working;
- the datasets get a minor version;
- the tokens grow by 5–15 a contrast answer, well under 1% of a run;
- a model trained so writes the step when it answers, at a little more length.

It is the owner's call on the answer format. It is also worth the pilot first: if the
weight alone teaches a family, the written step adds length for nothing.

## 6. A decision weight without the spikes

**Run as candidate 3, λ = 96; neither arm is proposed.** The clip went from 55% of the
steps to 4%, but the other answers still lost about 1.6 points and the 977 did not rise
([the pilot's README](../../experiments/generator_targets/README.md#what-the-fix-arm-found)).
What follows is the proposal as it was written before that run.

The pilot's weighted arms reach the clip at 55% of their steps, T0 at almost none:

| arm | median gradient norm | 90th percentile | decision share of the loss |
|---|---:|---:|---:|
| T0 | 0.36 | 0.41 | – |
| D, λ = 1000 | 1.6 | 7.4 | 12.6–17.6% |
| SD, λ = 1000 | 1.9 | 7.3 | 10.5–16.2% |

The clip is 1.0. A decision token comes once in about nine rows, so a batch holds
about three, and ×1000 on them makes a gradient about four times the rest of the text's
(√(1.6² − 0.36²) ≈ 1.56 against 0.36). Clipping then shrinks the text's update to a
fraction, and the spikes also raise Adam's second moments, so the text learns slower
even between them. In FAGI the same share came from a decision token in every contrast
record, where many tokens average out.

So what should be matched is the decision term's share of the **gradient**, not of the
loss: at 13% of the loss it is about 80% of the gradient here.

The pilot's T0 runs serve every fix arm: they are deterministic (the repeat's final
weights are bit-identical to seed 0's), so a fix arm trains only itself at seeds 0–2.
That holds while a fix leaves T0's code path as it is, which a short T0 smoke checks by
its weights' hash (about $0.02). An arm-seed takes about 1 h on an RTX 3090 at about
$0.21/h.

| candidate | removes the spikes? | code | time × T0 | price, 3 seeds of D (and SD) |
|---|---|---|---:|---:|
| 1. λ per batch, a fixed share | no | ~20 lines | 1.0 | $0.65 ($1.30) |
| 2. the decision term clipped apart | yes | ~80 lines and tests | ~1.15 | $0.75 ($1.50) |
| 3. a lower λ, set by the gradient | mostly | none (configs) | 1.0 | $0.70 ($1.35) with calibration |

1. **A fixed share per batch.** The loss is (1 − s)·(text mean) + s·(decision mean),
   s = 0.13. It removes the change from batch to batch (a batch holds 0–8 decision
   tokens), not the size: the decision gradient stays about four times the text's, so
   it should clip as λ = 1000 does. Not worth a run.
2. **The decision term clipped apart.** The rows holding a decision token (about 3 of
   32) go through the model a second time for the decision loss alone. That gradient
   is clipped to r times the text gradient's norm and added. It costs one small extra
   forward and backward, about +15% time, rather than a second full backward (+60%).
   r sets the gradient share exactly, say r = 0.3. FAGI found its gradient-level
   methods dominated by the data-level ones, which is a prior against this; it is
   the exact control if candidate 3 still spikes.
3. **A lower λ, set by the gradient.** The decision part of the norm grows with λ: about
   1.56 at 1000, so about 0.36 (T0's whole norm) at λ ≈ 230. Its 90th percentile, about
   7.3 at 1000, stays under the clip below λ ≈ 135.
   - Calibration: one machine, 3,000 steps at λ = 128, 192 and 256 (about 15 min,
     $0.06). Take the largest λ whose 90th percentile stays at or under the clip over
     steps 1,000–3,000.
   - That λ gives a loss share of about 2–4% in the main phase and 5–9% in the chat
     phase, under FAGI's 6.6%. The dose is weaker, without the cost.

The weight also moved a prior. «Unknown» answers are the largest family of decision
marks: 12,134 of 22,860, with logic's. With ×1000 on their first token, D says «unknown»
to answerable questions twice as often as T0 (3.0–3.5% against 1.5–1.7%). It does not
answer the unanswerable ones less: 26–29% against 25–27%. So it learned to say the word
more, not when to say it. A lower λ shrinks this as well, and every fix arm reports both
rates.

**Which first: 3.** It needs no code, keeps T0's time, reuses the pilot's T0, and asks
the question the pilot left open: does the weight move the checks it aims at once it
stops slowing the rest? Under the clipping, paired by seed, belief rose (D +3.7, SD +5.3,
three seeds of three for SD) and grounding did not (D −0.7, SD +0.3). The rest is in
[the pilot's results](../../experiments/generator_targets/RESULTS.md). If D(λ*) moves
them without the general loss, it is the simple form to adopt. If it moves nothing,
candidate 2 tests whether a larger gradient share helps, at +15% time.

Launch: three machines, one a seed, with D(λ*) and SD(λ*) on each. About 2.3 h of wall
time and $1.40 with the calibration; D alone, $0.75.
