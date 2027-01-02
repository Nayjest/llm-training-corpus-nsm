# What should vg9 do with the parameters in Binding?

Use production vg9 at `ccb9b98f` and the [frozen controls](https://github.com/Nayjest/llm-training-corpus-nsm/tree/c405ee62861556c542a6982d1ff0a5bf8d50be59/experiments/readout039/results) named
`s-twice`, `m-twice`, `l-twice`. The control and the integrated decoder
gave identical logits, gradient hashes and cached outputs in the CPU
check on the three trained checkpoints.

| Arm | Change |
| --- | --- |
| vg9 | One late cross-layer lookup plus two Refine applications |
| wide | Return the 192 weights per hidden channel of Binding to GEGLU. Keep both Refine applications. |
| reread | Form a second query using the first read, average the reads and reuse all projections and cached keys and values. |

Choose the highest mean number of correct whole replies over S, M and L
on [chat benchmark 7.0.0](../../bench). Keep the control on a tie.
Include a separate diagnostic for applying an unfamiliar rule. Report
throughput separately. A short run with one seed tests early learning.

## Matched inputs

Use the [previous screen's frozen input pack](https://github.com/Nayjest/llm-training-corpus-nsm/tree/c405ee62861556c542a6982d1ff0a5bf8d50be59/experiments/readout039)
in `training/checkpoints/_refine039_sample`. Use the same 0.39.0 tokenizer,
seed 0, C recipe, 2,500 text and 125 chat updates including EMA, 37,381,884
text targets and 417,122 chat targets, with deterministic PyTorch kernels.
Verify each candidate against a freshly initialized vg9 on its own host.
For the wider FFNs compare the shared rows in both halves of gate/up and the
shared input columns of the output projections. The number of parameters
must match at each size.

Run `python -m experiments.binding039.cpu` to check causality,
cache correctness, initialization, mixed-length backpropagation and
the number of Refine calls. On a machine with the frozen packs and tokenizer,
`python -m experiments.binding039.run reread local` also verifies the
input hashes. The launcher supports `pack`, `offers` and `up`.
Only `up` rents GPUs. Raw checkpoints stay out of git.

For the frozen control, put the original `input.json`, `done.json`,
`answers.json.gz`, `transfer.json` and local `weights.pt` under
`control/{s,m,l}/` here. `python -m experiments.binding039.diagnostic s m l`
checks all six languages on four source sites. The full composition
diagnostic uses 128 sites, both rules and both events. Each question
uses the original story without any intermediate model answers.

## Speed check and transfer diagnostics

On one RTX 3090 use the frozen vg9 checkpoints at all three sizes.
The text comparison switches the first Refine gate off and on with the
same tensors. Measure forward and backward in eager mode on the first
32 short rows of the pack, with no optimizer updates. Four passes per
timing, six paired timings with alternating order after one warm-up pair.
The control follows the vg8.1 computation with vg9 weights. These timings
measure the cost of the gate outside the compiled training pipeline.

On generation compare vg9 with the same model computing both branches
at sequence length one and masking the skipped results. This avoids
dynamic selection of rows and its GPU synchronization. Keep prompts
sparse. Measure six paired batches of 48 new tokens from 96 input tokens
at batch sizes 1 and 32. Compare whole replies and stop flags on all
2,818 prompts with each implementation at batch size 96. Check the
original archived replies independently. No weights are fitted here.

Run `python -m experiments.binding039.launch pack --speed` with the
three control folders. `up --speed` rents one machine. Regrade results
with `python -m experiments.binding039.analyze`. Add `--partial` while
runs are pending. The [live score table](scores.md) counts only
completed models.
