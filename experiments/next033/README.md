# Next decoder comparison on 0.33.0

**Keep vg2.** It led on mean chat score in both benchmark versions.
[Full result tables](RESULTS.md) cover the four candidates, the controls,
paired speed measurements and the bill. The data release is 0.33.0
throughout, including the second evaluation.

This branch holds the experiment only. Use the existing [GEGLU controls](../decoder033/RESULTS.md)
from 0.33.0. Train one new model on each of S, M and L per candidate,
seed 0, ten text epochs followed by chat. Use the same parameter counts,
book coverage, text targets and learning rate schedule. Look at final
checkpoints only. Pick the highest mean of the three chat counts on
977 questions in benchmark 1.0.0 if it exceeds the vg2 mean, retaining the control on a tie.
Keep concepts (882), book cognition, per-skill differences and elapsed
training time separate. No per-size switches or additional seeds.

- `rope50` and `rope75` keep GEGLU and apply rotary embeddings to 32 or 48
  of the 64 head channels. Frequencies cover the original range.
- `mtp` spends eight channels of the last gated FFN on a two-matrix
  rank-12 residual adapter attached to the tied vocabulary head. Text
  loss weights the usual next token at 0.85 and the token after that at
  0.15. Both targets must be supervised and within the same record.
  Chat and generation use the standard single token.
- `repeat` executes the central pair of blocks twice. Both executions
  share weights and use separate KV cache slots. There are two extra
  block evaluations per token.

All arms are tagged experiments based on vg2. Research exports record
`study_arm` and require this branch or their bundled implementation.
Do not use the stock loader for these experimental weights.

[Why L lost 14 answers on concepts](CONCEPTS.md) examines both actual
completions and teacher-forced scores on the original final weights.
The new comparison tracks those categories for L separately.

See [the jobs](full.yml) and [the paired FFN measurements](SPEED.md).
The speed check runs on the S MTP rental after evaluation, outside
the training timer. Run the tests on CPU with

```sh
python -m unittest experiments.next033.test_run experiments.next033.test_speed
```

## Inspect the results

The [control](../decoder033/results) stays fixed. The following commands
rescore the model outputs and render an offline side-by-side comparison
with filters for size, language, operation and wins or losses. The partial
view leaves a candidate's mean blank until all three sizes are present.

```sh
python -m experiments.next033.report --check
python -m experiments.next033.explore training/checkpoints/next033.html
```

## Check on benchmark 2.0.0

Benchmark 2.0.0 was released after the jobs began. The [pinned release](https://github.com/Nayjest/llm-training-corpus-nsm/tree/3b18ff04c6b1a0c9b820a8f496057fd6a462a9b4/bench)
contains 977 checks with changes to both prompts and grading.
We regenerated every answer from the final weights in FP32 on CPU,
including all three controls. We used the same tokenizer and chat
template, greedy decoding, batch size 32, at most 200 new tokens,
and the same first-line stop as the local chat benchmark. This
additional comparison keeps both versions separate. It cannot
isolate the effect of grading changes from precision and prompt changes.

With the release commit available in local Git, run the first command
to re-score saved replies. The second regenerates missing replies with
candidate checkpoints in this worktree and the separate vg2 controls
in the named worktree.

```sh
python -m experiments.next033.fresh
python -m experiments.next033.fresh --controls VG2_ROOT
```

## Collection

The [training revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/ddc7d3d65348ef2e154eed569971084f5289270a)
contains the launch file, loss function, trainer integration and export code.
The controller stalled while copying the L 50% RoPE run. We copied its
archive through another machine from this same launch and verified the
archive hash, final weight hash and run identity before releasing it.
All eight rentals were released. No candidate was trained twice.

With the original checkpoints, run `python -m experiments.next033.report --collect .`
from this worktree to verify their hashes and rebuild the summaries.
