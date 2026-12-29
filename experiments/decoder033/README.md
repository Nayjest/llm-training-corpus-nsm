# GEGLU on 0.33.0

One ten-epoch C run per size with seed 0. All three vg1 controls already
existed at the start of this study. Compare final chat checkpoints. Adopt
the same activation for all sizes if the equally weighted S/M/L mean on
the fixed 977-item chat benchmark increases. Keep the 882 concept questions
in a separate table. Use no other selection criteria or follow-up seeds.

The original vg1 results are 354, 395 and 426 on chat and 161, 186 and
233 on concepts. The benchmark code checks the question, prompt and
tokenizer hashes against those runs. Both activations use the same
parameters, initial weights, optimizer and learning rate schedule.
The only change in the forward pass is replacing SiLU in the SwiGLU
gate with exact GELU. The export records the activation explicitly.
Older configs without the field keep SiLU.

## Outcome

[GEGLU won on all three sizes](RESULTS.md), lifting the mean by 16 of
977 chat checks. On concepts, S and M gained 3 and 12 checks and L
lost 14. Use vg2 for all sizes. The comparisons use one training seed.

Across S/M/L the net gain of 48 came mainly from `grounding` (+18),
`thread` (+17) and `chat` (+15). The remaining skills together lost two.
Of the 14 fewer concept answers on L, eight were in German and four in
Polish. Thirteen came from the validation split. See the separate
[breakdown](RESULTS.md#concept-recall).

All comparisons use the final checkpoints. The S download stalled.
We recovered its final export, run folder and index via a backup and
verified the model SHA-256 against the evaluation. The optional best
snapshot for S was unavailable. All rentals were released.

## Reproduce the checks

Use the repository root and its training environment. The test command
needs PyTorch. The scoring commands can run without a GPU.

```sh
python -m experiments.decoder033.test_layers -v
python -m experiments.decoder033.footprint
python -m experiments.decoder033.report --check
python -m experiments.decoder033.explore training/checkpoints/geglu033.html
```

[Launch code](https://github.com/Nayjest/llm-training-corpus-nsm/tree/a0964e6512fbe7ac082bfd3643e6173305dbcd21)
and [training jobs](full.yml) pin the training setup. The training agent
runs the stock trainer and then reopens the final weights to evaluate
the two chat suites. The trainer scores book cognition separately.
Re-running the cloud launch incurs charges.

## Additional CPU tests

The experimental arms in [layers.py](layers.py) start with a vg1
model. They were tested for parameter count, causal masking, gradient
flow, left padding, graph capture and cached versus uncached generation.
These tests establish implementation behavior only. None of these
additional arms was included in the three paid GEGLU runs.

The [CPU footprint check](footprint.json) used two 512-token rows
packed from the 0.33.0 release with the production tokenizer. Each
variant at each size ran the text loss and backward pass, with no
optimizer updates. The extra prediction head saw 971 auxiliary targets
alongside 1,009 ordinary targets. The cache columns count the underlying
BF16 key and value storage after a 511-token prefill and one cached
token, with one sequence. They do not measure total memory or latency.

| Size | Parameters in each arm | Standard KV cache | Repeated middle pair |
|---|---:|---:|---:|
| S | 8,914,183 | 4 MiB | 5 MiB |
| M | 17,299,847 | 6 MiB | 7.5 MiB |
| L | 36,310,793 | 10 MiB | 12 MiB |

- **Partial RoPE at 50% and 75%** rotates 32 or 48 of the 64 head
  channels. Both retain frequencies across the original range.
  See [Khan et al.](https://arxiv.org/abs/2603.11611).
- **Combined** uses GEGLU with the 50% rotary fraction.
- **Two-token prediction** uses the tied vocabulary head with a separate
  rank-12 residual adapter to predict the second token in text training.
  The next-token loss has weight 0.85 and the auxiliary loss has weight
  0.15. Masked targets and pairs across EOS are excluded. Eight fewer
  channels in the final gated FFN pay for the adapter. Chat and decoding
  still use a single next token. This is a small adaptation of
  [multi-token prediction](https://arxiv.org/abs/2404.19737).
- **Recurrent depth** repeats the middle two layers once, sharing
  parameters and retaining separate cache slots. This fixed-depth
  experiment adds computation. It is inspired by the broader
  [depth recurrence approach](https://arxiv.org/abs/2502.05171).
