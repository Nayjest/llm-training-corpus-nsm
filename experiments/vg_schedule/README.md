# Does a strong start help vg1 after chat?

**Advance early LR alone to review.** It gained 25, 8 and 11 checks at S, M
and L with seed 0. Ukrainian scores moved by +13, −14 and −16 respectively.
The cap lost ground on average with either learning rate. See the
[replayed results](RESULTS.md) and [provider charges](results/cost.json).
This comparison used the common S, M and L recipe on release 0.28.0 at
[#503](https://github.com/Nayjest/llm-training-corpus-nsm/pull/503).
The training schedules leave the model, number of weights, checkpoint layout
and forward pass unchanged. No new decoder version or production options.

## Why these schedules

On 0.26.0 a 20% higher AdamW peak improved exact validation answers early,
then lost that lead. The same run also raised the chat learning rate from
0.0001 to 0.00012. Its final benchmark lost one check out of 977 on average.
The new comparison fixes the chat rate at 0.0001 for every arm.

| Stage on 0.26.0 | S delta (pp) | M delta (pp) | L delta (pp) | Mean delta (pp) | Wins / 9 |
|---|---:|---:|---:|---:|---:|
| Epoch 1 | +0.31 | +0.66 | +0.22 | +0.40 | 7 |
| Epoch 2 | +0.40 | +0.26 | +0.46 | +0.37 | 9 |
| Epoch 5 | +0.00 | -0.37 | -0.15 | -0.17 | 3 |
| Epoch 8 | -0.29 | -0.33 | +0.08 | -0.18 | 3 |
| Epoch 10 | +0.36 | +0.07 | -0.04 | +0.13 | 6 |
| Chat | +0.32 | +0.06 | -0.36 | +0.00 | 5 |

Each delta is higher LR minus stock LR in percentage points of exact
validation accuracy. Each size averages three paired seeds. Run
`python -m experiments.vg_schedule.retrospective` with the
[archive](https://github.com/Nayjest/llm-training-corpus-nsm/tree/951f369ec0c990f29c41a388acbf55d97c54b52e/experiments/confirm_sat/results)
in local git history to verify all 18 runs and display every epoch.

[The older Value trial](../fast_study/value_trials.md) halved the multiplier,
but learned weights largely compensated. That trial used a different decoder.
Here we constrain the actual scalar mixing weights of vg1 during training.

## Paired design on 0.28.0

| Arm | LR during epochs 1–5 | Value limit after epoch 5 |
|---|---|---|
| base | Stock | None |
| rate | Early boost | None |
| decay | Stock | Gradual cap |
| both | Early boost | Gradual cap |

- Keep the 200-step warm-up. The early schedule scales the stock rate by 1.2
  through epoch one. It reduces this multiplier linearly by update to 1.0 at
  the start of epoch six. All arms follow the original final decay.
- After epoch five each LR pair shares an exact snapshot of the decoder,
  AdamW state and PyTorch random state. Each pair trains 15 text epochs
  instead of 20. Both continuations receive the full chat phase separately.
- After each AdamW step in the capped continuation, project every mix weight
  down to a common upper bound if it exceeds it. This bound falls linearly
  from the larger of 0.5 and the largest weight at the fork to 0.5 by the
  last update of epoch eight. It stays there through chat. Smaller values
  are unchanged. The two endpoints and the time of the intervention are
  hypotheses, not optimized settings.
- Both jobs per size and seed use the six-language C recipe, 10 text epochs,
  the same book mix, a 5% chat phase, scheduled instructions and the same
  digit-splitting BPE. Record exact validation and probe accuracy each epoch.
  Compare batch hashes, chat input and assistant mask hashes, and replay
  the 977 greedy checks from saved answers. The benchmark after chat is primary.
- Compare each variant to its own matched control. Average the three sizes
  equally. Report seed-level wins, losses, changes by size and skill, and
  late text throughput for capped vs uncapped continuations on the same GPU.
  A one-seed screen alone cannot establish a new default. Seek a repeatable
  overall gain without a systematic regression on any size.

## Preflight results

The CPU smoke test passed all 12 combinations at seed 0. Packed batches,
chat inputs and assistant masks matched across the four arms and three
sizes. The largest final mixing weight was 0.5 in all six capped models and
above 0.5 in every uncapped model. A longer S smoke test also exercised
the insertion of chat instructions. These checks cover implementation
only. Re-scoring the nine archived 0.28.0 baseline outputs reproduced
their totals and skill breakdowns across 8,793 answers.

## Reproduction

Run `python -m experiments.vg_schedule.analyze --check` at this revision to
audit the archived metrics, replay all saved answers and verify the tables.
The later book cognition v2 evaluation is outside this benchmark.

From the repository root, run `python -m unittest experiments.vg_schedule.test_schedule`.
A CPU smoke test uses 10 one-update epochs on shortened batches and one chat
update. It exercises the fork and optimizer without estimating accuracy.
Use a fresh output directory for each run.

```sh
python -m experiments.vg_schedule.run s 0 stock training/checkpoints/trial/0/s/stock --cpu
python -m experiments.vg_schedule.run s 0 early training/checkpoints/trial/0/s/early --cpu
python -m experiments.vg_schedule.check training/checkpoints/trial --sizes s --cpu
```

For cloud training, `jobs` only prints YAML. The separate `up` command
rents GPUs using the project's [cloud controller](../../training/cloud/README.md).
Choose a budget below the approved ceiling to leave room for shutdown.
Each seed creates six jobs, two per size. Each job yields two trained variants.
The full comparison uses seeds 0, 1 and 2. A smaller screen uses seed 0.

```sh
python -m experiments.vg_schedule.jobs --seeds 0 --budget "$BUDGET" > training/checkpoints/schedules.yml
python -m experiments.vg_schedule.cloud up training/checkpoints/schedules.yml --no-dashboard
python -m experiments.vg_schedule.check training/checkpoints/vg_schedule --seeds 0
```
