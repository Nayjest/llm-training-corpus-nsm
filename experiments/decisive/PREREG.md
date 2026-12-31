sha256 of every line after this one: 63a8648aca4a8293b89b29e16f74de1e17894eb54fe52d612191d2c058d44304 · written 2026-12-31 04:06+01:00, before any run of this launch
# The decisive-words pilot: whole carriers and more one-word contrasts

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

Neither arm has a decision weight or soft targets.

## The rule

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

**The margins, and why.** They are those of the FAGI line's registration A7b, so the
two read alike.
- **valid and probe, 1 point:** what the integration pilot accepted.
- **`para_new`, 4 checks:** T0's own spread from seed to seed (sd 4.2 on 0.30.0).

**Reported, deciding nothing:**
- the rule share in the corpus layout, and the `world` and `seen` shares;
- grounding + belief, the 977 checks and the «unknown» rates;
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

## Arms, seeds and runs

| arm | config | seeds | new runs |
|---|---|---|---:|
| T0 | `qwen3-s-c-fast-x3-det` | 0–11 | 12 |
| TOK | `qwen3-s-c-fast-x3-det-whole` | 0–11 | 12 |
| MORE | `qwen3-s-c-fast-x3-det-more8` | 0–11 | 12 |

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
- **Seeds and order.** One machine a seed, the three arms in turn, the order rotating
  by seed: T0, TOK, MORE at seeds 0, 3, 6 and 9; TOK, MORE, T0 at 1, 4, 7 and 10;
  MORE, T0, TOK at 2, 5, 8 and 11. All are deterministic
  (`training/README.md#deterministic-runs`).

## Code

The base is commit `c08e0a0e0e40` of `claude/decisive-pilot`. It stacks #511 (the marks),
#558 (deterministic runs), #559 (the composition probe) and #561 (this
pre-registration's tool). The sha256 prefixes:
- `nsm/core/pretend.py` 6001eed1ad97
- `nsm/core/corpus.py` 0745f5df2d4e
- `nsm/core/names.py` ff13831037ab
- `training/train.py` fd3d0111d606
- `training/tokenizer.py` f480fb293b77
- `training/composition.py` bd812db5ae28
- `training/data.py` c7a42d87e1bc
- `training/cloud/ship.py` 98956919611a
- `training/cloud/config.py` e9b3b7660d12
- `training/cloud/__main__.py` 72c33766caeb
- `training/configs/qwen3-s-c-fast-x3-det.toml` 6cbf5c2ff089
- `training/configs/qwen3-s-c-fast-x3-det-whole.toml` f9885cd5a85b
- `training/configs/qwen3-s-c-fast-x3-det-more8.toml` 6dae7337dae7
- `experiments/prereg.py` c87780e9b344
- `experiments/decisive/run.py` c4da97db4729
- `experiments/decisive/analyze.py` f88a64c98edb
- `experiments/decisive/launch.yml` 3b558c3454ae
- tokenizer `bpe8k-de-en-es-fr-pl-uk-d0.34.0-chat-digits`: tokenizer.json dbf85adc0fc9
- tokenizer `bpe8k-de-en-es-fr-pl-uk-whole-d0.34.0-chat-digits`: tokenizer.json c7f7534f5cd6

## Before the runs

- **A cloud smoke of the three arms** (`smoke.yml`: `smoke: true`, one machine,
  about $0.10) must go end to end first: training, the chat phase, the composition
  probe's report and the bench. It decides nothing, and its runs are not the pilot's.
- **What has passed here**, on CPU:
  - all three arms read their data, tokenizer and pool;
  - the probe is scored in every evaluation;
  - MORE reads its extra records and TOK reads its own tokenizer.

## Cost and caps

- 36 runs on 12 RTX 3090 machines at up to $0.25 an hour, three runs a machine.
- A run takes about 1.1 hours, including data loading and the bench.
- The estimate is about $10: 40 run-hours plus about 8 machine-hours of start and
  linger, at about $0.21 an hour. Wall time is about 3.5–4 hours.
- The cap is **$13** (`budget: 13`), with `max_hours` 5 and a linger of 20 minutes.

**What it can change:** whether either data-level change of the FAGI line belongs in
the main recipe. On a pass the arm goes to the owner as a default candidate. On a
fail it is reported as tried at S, with which part failed.

## Deviations

Any change after line 1 is hashed goes into a numbered list, with its time and
reason, in `DEVIATIONS.md` next to this file.
