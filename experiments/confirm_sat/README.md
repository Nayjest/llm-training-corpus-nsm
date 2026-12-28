# Full Value + Gated confirmation on 0.26.0

[Raw runs](results/) · [Short screen](https://github.com/Nayjest/llm-training-corpus-nsm/pull/488)

**Keep the scalar Value + Gated recipe at all sizes.** Against the original
recipe, selective values (SAT) plus a 20% higher learning rate improved
exact validation answers by 0.54 percentage
points and probe answers by 1.32 points. Yet greedy benchmark scores fell from
393.56 to 375.22 of 977. The average fell at each size, by 21 checks at S,
4.67 at M and 29.33 at L. Individual seeds moved in both directions. Three
seeds per size cannot resolve small differences reliably.

The benchmark covers different prompts from the validation sets. The largest
losses were on grounding (5 of 66 fewer), unseen question wordings (4.78 of
240 fewer) and familiar wordings (2.89 of 80 fewer). These are descriptive
breakdowns. The experiment cannot establish the cause of the losses.

All nine base/SAT pairs are included. The remaining rate-only L control
(seed 1) is being repeated after a device failure and is excluded here.
The eight completed rate-only pairs differ from base by −0.125 checks on
average. The production change depends only on the separate speed comparison.

## What ships

Long eligible runs automatically compile the fixed-size training decoder.
The [paired compiler study](https://github.com/Nayjest/llm-training-corpus-nsm/pull/488)
measured 34.2% higher throughput after warm-up with a 0.01 point change in
validation accuracy. Including compilation, 600 updates took 29.3% longer.
The production cutoff of 2,500 remaining steps exceeds the measured S, M and L
median break-even estimates of 1,872, 1,497 and 651. All arms here compiled
the decoder. Their timings do not estimate the advantage over eager training.

The [SAT transformation](selective.py) stays in this study. Its parameter
order, initial weights, logits and gradients matched the launch implementation
exactly on a CPU fixture at all seven widths. It follows the selective first
value rule described in [SATFormer](https://arxiv.org/html/2605.03953v3).
Both variants keep the original parameter ceiling by narrowing the final
feed-forward layer. Rounding the width to a multiple of eight leaves a small
difference in parameter count, at most 0.04% at the tested sizes.

## Comparison

The trial labels exist only in this study.

| Arm | First-layer values | AdamW peak LR | Main output gate |
| --- | --- | ---: | --- |
| base | One scalar interpolation per layer | 0.001 | Per head |
| rate | One scalar interpolation per layer | 0.0012 | Per head |
| sat | Add the first value scaled by a learned nonnegative coefficient per token and head | 0.0012 | Per head |

We used the S, M and L C recipes on the six-language release, seeds 0–2,
ten full text epochs with validation after each, then the original 5% chat
tail. Chat uses one tenth of the text rate. L also uses its configured 96-step
instruction refinement with the same LR schedule in every arm. All arms compile
the fixed-size text decoder, using eager mode for validation, partial batches
and chat. The final benchmark uses all 977 checks from the launch revision.
Comparing **sat** to **rate** isolates the mixing rule and the corresponding
change in final feed-forward width. Comparing **sat** to **base** assesses the
combined change, including the higher text and chat learning rates. SAT at
the original rate was outside the design.

The [manifest](launch.yml) launched at `49df8f83` from `673e75eb`. The book mix
in #469, scheduled instruction rows in #475, 0.27.0 in #490 and the
30-epoch skills curriculum are outside this comparison.
Each result records release and tokenizer hashes, packed inputs, masks used for
the chat loss, actual target counts and per-epoch timings. Runs on different
machines can differ in speed even with the same GPU model.

A host failed to boot and another GPU stopped making progress during the
chat phase of L, seed 1 at the higher rate. That trial restarted from scratch
on a replacement with the same archived source. The interrupted run contributes
to cost only. Only completed trials enter the quality and timing tables.

## Reproduction

For reproduction, use a fresh checkout of
[the launch revision](https://github.com/Nayjest/llm-training-corpus-nsm/commit/49df8f8300780c62d17484001897789a4c6c1f8c)
with no prior result directories. The local CPU check builds and verifies the
six-language tokenizer before packaging. The cloud wrapper adds the benchmark
runner and cases to the standard training archive. The last command rents GPUs.

```sh
python -m experiments.confirm_sat.run 4xs 0 sat training/checkpoints/trial-sat-cpu --cpu
python -m experiments.confirm_sat.cloud up experiments/confirm_sat/launch.yml
```

The full audit requires all 27 completed result folders. Once the last control
is available, run
`python -m experiments.confirm_sat.analyze --check` from the repository root.
Omit `--check` to regenerate the tables. The analysis checks the original
source, release, TOML recipes, tokenizer and [frozen checks](cases.json).
For each size and seed it compares actual text and chat pack hashes,
target counts and assistant masks, then re-scores the individual answers.
The chat tail uses the text optimizer, followed
at L by a fresh optimizer for instruction refinement.
