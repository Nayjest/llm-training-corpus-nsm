# Which operation should follow the recurrent layers?

On 0.39.0 compare three independent changes with the production vg8.1
decoder at `de4204c4`. Every variant starts with the same tensors and
parameter budget at the same size. No new learned weights are available.

| Arm | Change | Question |
| --- | --- | --- |
| vg81 | Existing Binding after the last block and hard Refine after the second recurrent layer | Control |
| early | Move Binding just after Refine | Can later blocks use the retrieved value better than the output head alone? |
| smooth | Replace the hard cutoff and straight-through gradient with sigmoid weighting on every token | Does training with the same smooth gate used at inference help? |
| twice | Reuse the same Refine scorer after both recurrent layers with each layer's own GEGLU | Is a second opportunity for token-specific work worthwhile? |

[Regraded scores](scores.md) and [raw answers](results) are available.
Run `python -m experiments.readout039.analyze --partial` to regrade the
available cells. Omit `--partial` to verify all twelve before selection.

## Decision

**Choose Refine at both recurrent layers.** It gained 10 correct replies
on S, 39 on M and 5 on L over vg8.1. The mean gain is 18 out of 2,818
(+0.64 percentage points) at unchanged parameter counts. A smooth gate
improved the mean by 3 but lost 22 at M. Moving Binding earlier lost
on all three sizes. See the [complete comparison](comparison.json) and
[conditional pass counts](#how-much-work-does-the-extra-gate-do).

Across 8,454 paired answers, vg9 gained 975 and lost 921. Net changes
include +32 in Polish, +12 in Ukrainian and −2 in English. By skill,
`belief` gained 7 and `logic` gained 5, while `count` lost 1 and
`plan` lost 13. On the separate rule and event transfer test, source
ranking stayed near chance (49.73% to 49.84%) and exact answers fell
from 0.20% to 0.02%. The chat gain does not establish better general
reasoning.

Vast.ai cost about $0.75 including two interrupted starts on S.
One machine stopped during the first compilation stages. A second
was too slow to finish within its time limit. Both unfinished jobs
restarted on replacement hosts. Each cell has one completed run.

## Observed timings

| Size | vg8.1 text ms/step | vg9 text ms/step | vg8.1 generation ms | vg9 generation ms |
| --- | ---: | ---: | ---: | ---: |
| S | 69.9 | 72.3 | 579 | 405 |
| M | 117.9 | 88.0 | 792 | 586 |
| L | 164.0 | 159.9 | 465 | 470 |

Text times are medians over nine 250-step intervals after step 250.
Generation times are medians of three warm cached runs with 32 prompts
of 96 tokens and 48 new tokens each. Hosts differed across cells.
These timings cannot isolate the speed cost of the new pass.
Training evaluates it densely. On a separate frozen chat sample the
new gate selected 60.8%, 40.2% and 33.8% of input positions at the
first recurrent layer on S, M and L respectively.

## Selection rule

Pick the highest unweighted mean number of correct whole replies over S,
M and L on chat benchmark 7.0.0. Keep the control on a tie. Regrade saved
replies and verify identical inputs, parameters, initial weights, target
counts, benchmark prompts and generation settings. Report paired gains
and losses, transfer and speed separately. A short single-seed run
measures early learning. It cannot establish a lasting improvement or
an effect after full training.

## Protocol

Use the [frozen inputs](https://github.com/Nayjest/llm-training-corpus-nsm/tree/ab2c7ae8c19cbdabc7297269e47a2b92339b682a/experiments/refine039)
with the existing tokenizer. The one-epoch screen selects evenly spaced
batches, 2,500 text and 125 chat updates. This includes 9,245 book passages
with 2,048 tokens. Seed 0, C recipe, chat EMA and deterministic algorithms
for all arms. The trainer turns off its custom fused kernels in this mode.
Use the fresh deterministic control for comparisons. Earlier runs used
different kernel settings.

Run `python -m experiments.readout039.cpu` to check seed identity,
causality, mixed training gradients, generation cache and router calls.
The 4XS fixture has no blocks after its second recurrent layer. There
the early and control paths coincide. S, M and L have one, two and two
later blocks respectively.

For the cloud jobs, create the source study's `_refine039_sample` directory
and verify the packaged inputs with
`python -m experiments.readout039.run twice local`. The launcher takes
`pack`, `offers` and `up` subcommands. The last rents GPUs and requires a
separate spending allocation. The raw tensors and checkpoints stay out of git.

## Frozen-checkpoint diagnostic

Before looking at the new controls, run the same intervention on the
previous [Binding + Refine checkpoints](https://github.com/Nayjest/llm-training-corpus-nsm/tree/ab2c7ae8c19cbdabc7297269e47a2b92339b682a/experiments/refine039).
For both series remove Binding or Refine at evaluation only. Give the
model the correct preceding tokens and count correct next tokens at the
assistant targets. Choose 128 evenly spaced, unique packed chat rows from
the one-epoch source after excluding any input row in the training subset.
Individual facts and conversations may recur elsewhere. This is a
sensitivity check on frozen weights, separate from the generation score.

| Series | Size | Full / 13,612 | Change without Binding | Change without Refine | Change without either |
| --- | --- | ---: | ---: | ---: | ---: |
| [Previous](previous) | S | 10,725 | −6 | −67 | −65 |
| Previous | M | 10,991 | 0 | −37 | −35 |
| Previous | L | 11,251 | −1 | −35 | −25 |
| [Current controls](ablation) | S | 10,730 | 0 | −39 | −46 |
| Current controls | M | 10,970 | −3 | −32 | −31 |
| Current controls | L | 11,222 | −3 | −49 | −44 |

Both sets lose more correct tokens without Refine. This suggests the
trained models depend more on the repeated GEGLU than on the final read.
It does not tell us how an independently trained model without Binding
would spend its parameter budget. Use `python -m experiments.readout039.ablate s m l`
with the local control weights and both saved packs to reproduce.

## How much work does the extra gate do?

On the [same rows](#frozen-checkpoint-diagnostic), replay all 65,536 input
positions per model and count how often the frozen gate selects each
layer. Positions can be selected at both layers. The last column compares
only multiply-accumulates in the extra GEGLU projections with vg8.1.
It excludes the main blocks, routing, cache and vocabulary head.

| Size | vg8.1 last | Twice first | Twice last | Twice both | Change in extra GEGLU work |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 83.0% | 60.8% | 79.4% | 57.9% | 68.8% |
| M | 72.0% | 40.2% | 65.5% | 38.3% | 46.7% |
| L | 69.6% | 33.8% | 62.7% | 28.6% | 38.2% |

These are inference counts on the chat sample. Training computes each
extra pass densely. Reproduce the [counts](routing) from the six local
checkpoints and the original packs with
`python -m experiments.readout039.routing s-vg81 s-twice m-vg81 m-twice l-vg81 l-twice`.
