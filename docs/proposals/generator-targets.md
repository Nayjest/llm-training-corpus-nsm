# Proposal: what the generator knows, as training targets

Status: **proposed** (2026-12-29). The code is default-off, so no run changes until the
owner switches it on. A pilot on the main model decides whether it becomes the
default.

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
| **Decision-token weight ×64 on contrast records.** Contrast records are those where one factor alone does not decide the answer. | Compositional transfer +32 / +14 points over the stronger T0 at 0.41M, and +31.6 / +73.1 at 10M BPE. Beats tuned group DRO and JTT. Weighting random records instead gives nothing (+3.2, not significant). | Answers where a known shortcut is wrong, and the generator knows both: **pretend** (the text against the world, F39's "learnt fact by fact"), **mind** (belief against reality), **episode** counterfactuals («Якби…»), and **«Невідомо»** answers (unknown, logic). Later: story false belief and followups. | The grounding (66), belief (28) and logic (12) checks of the 977, and the probe's records. The project's open failure F39 is exactly this case: a rule the model learns record by record instead of as a rule. | 1.01–1.17× in FAGI; here the weighted tokens are an estimated 1–2% of a run's tokens | build |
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
decision_weight = 64.0    # the decision token of a contrast answer counts 64 times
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
- A config with targets has a name of its own (`…-soft-dw64`), so its runs' ids never
  meet T0's; a test holds every config to it.
- `--deterministic` (`[train] deterministic = true`) sets
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA starts and turns on deterministic
  algorithms. It does not change the run's id, and `run.json` records it.

## 3. The pilot

**One pass, rule fixed before the runs.**

- **Recipe:** `qwen3-s-c-fast-x3`, the knee of the time curve and the candidate default
  (S, 8.9M, about an hour on an RTX 3090). It has the skills under the strict gate,
  the chat phase and the six languages of datasets 0.28.0, with `--deterministic`.
- **Arms**, with seeds 0, 1 and 2 paired (same initial weights, same batches):
  - T0: the recipe as it is.
  - D: the decision weight alone.
  - SD: soft targets and the decision weight together.

  D tells whether the soft targets add anything to the decision weight.
- **Machines:** each seed runs its three arms in turn on one machine, in rotating
  order. The time cost is then measured on one GPU, as `experiments/confirm_sat` did.
  The determinism check repeats T0 seed 0 on a second machine and compares weight
  hashes.
- **Measured:**
  - the 977 greedy checks of `bench` in the chat template, in total and by skill
    (grounding, belief, logic and `para_new` named in advance);
  - exact valid and probe answers in the template;
  - skills passing, of 104 kinds;
  - text bits a character;
  - wall time and steps a second.

  Equal steps come from the runs as they are. Equal time compares each arm's checks
  (valid and probe every 1,000 steps) at T0's wall time.
- **Decision rule.** SD (or D, if it does as well) is proposed as the default if all
  of these hold:
  - its mean over the three seeds passes at least 5 more of the 977 checks, and at
    least two of three seeds gain;
  - it loses no more than 1 point of exact valid or probe answers;
  - it loses no more than 2 skills;
  - it costs at most 1.05× T0's wall time.

  Otherwise the code stays default-off, and the per-skill numbers say why.
- **Price:** about 3.5 hours on three RTX 3090s at $0.20–0.29 an hour, about $2.5–3.0
  with the repeat. The owner gets the measured price before a launch over $3.

## 4. What is left out, and why

- **Story objects, colours and numbers as free draws.** Their spans are lost in
  `realize._fill`. Marking them would need markers like the names', through the
  realizer. That should wait until the names show soft targets pay here.
- **State-change contrast in stories** ("where is it now", when it was moved). It is
  the largest contrast family. The question would have to be asked of the opening's
  world as well as the final one. That is a follow-up, once the one-pass families show
  the weight teaches the rule here.
- **Probe pairs as text and a written class step.** Both change the datasets or what
  readers see, so they are the owner's choice. The pilot says whether they are still
  needed.
