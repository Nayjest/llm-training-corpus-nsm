# What the generator knows, as targets: the pilot

The pilot of [the proposal](../../docs/proposals/generator-targets.md), on the main
model's knee recipe: does training on what the generator knows give a small chat model
more abilities for the same steps and time?

The FAGI line found two cheap, strong gains on toy worlds:

- **Soft targets at the generator's free draws.** Train on its distribution of what
  could have been drawn there, not on the drawn token.
- **A decision weight.** Weight ×64 the token where a contrast answer parts from what
  a shortcut would answer.

Here they are built on the generator's marks (`nsm.core.corpus.Mark`) and trained by
`[targets]` ([training/README](../../training/README.md#what-the-generator-knows)).

## The plan, fixed before the runs

- **Recipe:** `qwen3-s-c-fast-x3`: S, 8.9M parameters, the six languages of datasets
  0.30.0, the fresh pool ×4 read three times, the 79 skills under the strict gate, the
  books and the chat phase. Every arm runs with deterministic kernels.
- **Arms**, seeds 0, 1 and 2 paired (same initial weights, same batches):

  | arm | config | what changes |
  |---|---|---|
  | T0 | `qwen3-s-c-fast-x3-det` | nothing |
  | D | `qwen3-s-c-fast-x3-det-dw64` | the decision token of a contrast answer ×64 |
  | SD | `qwen3-s-c-fast-x3-det-soft-dw64` | D, and soft targets at the free draws |

- **Contrast answers:**
  - pretend, both ways: the text against the world (en, es, pl, uk);
  - mind: where one will look and what one thinks another believes, where the belief
    is not where the thing is; «no» to whether one knows;
  - episode counterfactuals;
  - «unknown» answers of `logic` and `unknown`.

  About 2,000 answers a language, each read 12 times a run.
- **Free draws:** each person's first name and surname where the text first names
  them, about 250,000 spans a language, and the values and places pretend draws.
- **Machines:** one RTX 3090 a seed, the three arms in turn, in rotating order:

  | seed | order |
  |---|---|
  | 0 | T0, D, SD |
  | 1 | D, SD, T0 |
  | 2 | SD, T0, D |

  So the time cost is measured on one GPU. A fourth machine trains T0 seed 0 again
  (tag `repeat`): the same final weights there are the determinism check.
- **Measured, final model, in the chat template:**
  - the 977 greedy checks of `bench` (`training.bench --chat`), in total and by skill;
  - exact valid and probe answers;
  - skills passing, of 104 kinds;
  - text bits a character;
  - train wall time.

  Named in advance as the checks the targets aim at: grounding (66), belief (28),
  logic (12) and `para_new` (240).
- **Decision rule.** An arm is proposed as the default if all of these hold:
  - it passes at least 5 more of the 977 checks on the mean of the three seeds, and
    gains in at least two seeds;
  - it loses no more than 1 point of exact valid or probe answers;
  - it loses no more than 2 skills;
  - its wall time is at most 1.05× T0's.

  If both arms qualify, the cheaper one is proposed, unless SD passes 5 more checks
  than D. Otherwise `[targets]` stays default-off, and the per-skill numbers say why.
- **Equal time.** If an arm costs more than 2% more time than T0, its checks are also
  compared at T0's wall time, through the valid and probe answers of the checks every
  1,000 steps.
- **Price:** about 3.8 hours on three RTX 3090s and 1.3 on a fourth, at $0.18–0.25 an
  hour: about $2.7, with the budget capped at $3.

## Running it

```bash
python -m training.pool 4 --lang de,en,es,fr,pl,uk --marks   # the pool and its marks, here
python -m training.cloud up experiments/generator_targets/smoke.yml   # tests and a sliver of each arm
python -m training.cloud up experiments/generator_targets/pilot.yml
```

`run.py` trains a seed's arms in turn and benches each; `training.cloud` makes the
target codes at home and ships them with the pool.
