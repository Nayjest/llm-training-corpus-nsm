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

## Decision

**Keep [vg9](../../training/README.md#vg9) at every size.** Removing
Binding returns 64 intermediate channels to the GEGLU blocks. The other
candidate makes a second query using the first retrieval, then averages
both reads. They keep the same parameter budget. Both reduce mean chat
accuracy. The small effects of masking Binding on frozen weights did
not predict the result of reallocating its parameters during training.

See the [scores](scores.md), [complete regrading](comparison.json)
and [paired counts](pairs.json). To reproduce the paired counts from
the saved rows, run `python -m experiments.binding039.pairs`.

Relative to the 8,454 control answers, the wider GEGLUs gained 883
and lost 988. The second query gained 831 and lost 928. Neither
candidate improved a single size. On the separate transfer benchmark
the mean source ranking accuracy was 49.84% for vg9, 49.75% for the
wider GEGLUs and 50.25% for the second query. None showed reliable
rule application.

### Matched timing on one RTX 3090

| Size | Two vs one Refine, training throughput | Dense decode, batch 1 | Dense decode, batch 32 | Changed replies or stops | Correct reply change |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | −2.71% | +0.62% | +4.52% | 6 | −1 |
| M | −2.81% | +3.34% | +4.33% | 25 | −3 |
| L | −2.70% | +1.45% | +3.83% | 14 | 0 |

Use the same frozen vg9 weights with the first Refine gate off and on.
The training column measures eager forward and backward on 32 short
rows of length 512. It excludes compilation, optimizer updates and long
passages. The extra pass cost 2.74% of throughput on average in this test.

Dense decode avoids dynamic row selection at single-token steps. It
runs GEGLU on all rows, then masks skipped updates. Measure generation
of 48 tokens after a 96-token prompt and alternate the order over six
timed pairs. Repeating the original path reproduced all 8,454 archived
replies and stop flags. Dense decode changed 45 and lost four correct
replies. **Reject it** under the same mean-quality rule.

### Why the transfer result matters

For each of 128 depots in six languages, vary the rule and the parcel
mass independently. Ask three questions about the same story. With
vg9 the calibrated two-choice scores out of 3,072 were as follows.

| Size | Read the rule | Compare mass to cutoff | Apply the rule | Both mass comparisons correct / 1,536 pairs |
| --- | ---: | ---: | ---: | ---: |
| S | 1,549 | 1,536 | 1,540 | 0 |
| M | 1,536 | 1,534 | 1,543 | 1 |
| L | 1,543 | 1,539 | 1,535 | 4 |

In each pair only the mass changes, crossing the cutoff. The correct
choice reverses. Across the three sizes vg9 kept the same choice for
4,599 of 4,608 pairs. It got both sides right in five and reversed
them in four. These scores rank the two candidate answers after
subtracting their empty-prompt scores. They do not measure free
generation. The exact answers also show formatting problems.

The wider GEGLUs got both comparisons right in 14 of 4,608 pairs.
The second query raised this to 41 but reversed 35 pairs in the
wrong direction. It still kept the same choice on 4,532 pairs.

A useful next test would teach comparisons on paired examples where
changing a single number must change the answer. Keep the assessment
stories out of training. Measure pair accuracy on new templates,
numbers and units alongside the general benchmark.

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
