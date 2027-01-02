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

See the [current regraded scores](scores.md). Recompute them from the saved
answers with `python -m experiments.readout039.analyze --partial`.
For a completed run omit `--partial` to validate all twelve and select the winner.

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
