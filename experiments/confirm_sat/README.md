# Full Value + Gated confirmation on 0.26.0

This study follows [the short screen](https://github.com/Nayjest/llm-training-corpus-nsm/pull/488).
It tests a single cross-size decision. The trial labels exist only in this study.

| Arm | First-layer values | AdamW peak LR | Main output gate |
| --- | --- | ---: | --- |
| base | One scalar interpolation per layer | 0.001 | Per head |
| rate | One scalar interpolation per layer | 0.0012 | Per head |
| sat | Add the first value scaled by a learned nonnegative coefficient per token and head | 0.0012 | Per head |

Use the same S, M and L C recipes on the six-language release, seeds 0–2,
ten full text epochs with validation after each, then the original 5% chat
tail. Chat uses one tenth of the text rate. L also uses its configured 96-step
instruction refinement with the same LR schedule in every arm. All arms compile
the fixed-size text decoder, using eager mode for validation, partial batches
and chat. The final benchmark uses all 977 checks from the launch revision.
Measure the contribution of SAT against the **rate** control as well as against
**base**. Prefer the least complex option supported by final chat and benchmark
quality across sizes. Report losses as well as gains.

The [manifest](launch.yml) launched at `49df8f83` from `673e75eb`. The
default book mix introduced in #469 after the study was prepared is outside
this comparison. The production 30-epoch skills curriculum is also outside it.
Each result records release and tokenizer hashes, packed inputs, masks used for
the chat loss, actual target counts and per-epoch timings. Runs on different
machines can differ in speed even with the same GPU model.

For reproduction, use a fresh checkout of the launch revision with no prior
result directories. The cloud wrapper adds just the benchmark runner and
cases to the standard training archive. A new launch rents GPUs.

```sh
python -m experiments.confirm_sat.run 4xs 0 sat training/checkpoints/trial-sat-cpu --cpu
python -m experiments.confirm_sat.cloud up experiments/confirm_sat/launch.yml
```

To audit the completed run without renting GPUs, run
`python -m experiments.confirm_sat.analyze --check` from the repository root.
Omit `--check` to regenerate the tables. The analysis checks the original
source, release, TOML recipes, tokenizer and [frozen checks](cases.json).
For each size and seed it compares actual text and chat pack hashes,
target counts and assistant masks, then re-scores the individual answers.
The chat tail uses the text optimizer, followed
at L by a fresh optimizer for instruction refinement.
