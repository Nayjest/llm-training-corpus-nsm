# Short QKV filter timing on 0.28.0

One GPU per size. Each GPU ran the same 484 batches on four compiled decoders.
The first 100 steps per decoder include compilation and warm-up. The eight measured
48-step windows place each arm twice in each slot and include the text loss,
backward pass, gradient clipping and fused AdamW. The weights and optimizer
state carry forward independently for each model.

Each decoder processed 5,465,554 non-padding targets after warm-up.
Rates divide those targets by total measured seconds. Mean changes weight sizes equally.

| Size | Scalar targets/s | Shifts targets/s | Triton targets/s | Triton vs shifts | Triton vs scalar | Native causal targets/s | Native causal vs scalar |
|---|---:|---:|---:|---:|---:|---:|---:|
| S | 251,242 | 220,625 | 232,966 | +5.6% | -7.3% | 286,658 | +14.1% |
| M | 264,984 | 236,158 | 248,699 | +5.3% | -6.1% | 294,608 | +11.2% |
| L | 112,964 | 101,037 | 105,712 | +4.6% | -6.4% | 122,498 | +8.4% |
| Mean change | | | | +5.2% | -6.6% | | +11.2% |

## Paired windows

| Size | Comparison | Wins / 8 | Minimum change | Median change | Maximum change |
|---|---|---:|---:|---:|---:|
| S | triton vs shifts | 8 | +5.3% | +5.6% | +6.0% |
| S | triton vs base | 0 | -7.6% | -7.3% | -6.8% |
| S | causal vs base | 8 | +13.2% | +14.2% | +14.6% |
| M | triton vs shifts | 8 | +5.2% | +5.3% | +5.5% |
| M | triton vs base | 0 | -6.4% | -6.2% | -5.8% |
| M | causal vs base | 8 | +10.2% | +11.1% | +11.9% |
| L | triton vs shifts | 8 | +4.5% | +4.6% | +4.7% |
| L | triton vs base | 0 | -6.8% | -6.4% | -6.2% |
| L | causal vs base | 8 | +8.0% | +8.4% | +9.2% |

## Incremental GPU allocation

Peak extra GiB over the allocation at the start of each warm window,
taking the maximum across the eight windows. This excludes resident states.

| Size | Scalar | Shifts | Triton | Native causal |
|---|---:|---:|---:|---:|
| S | 2.959 | 3.344 | 3.155 | 2.943 |
| M | 3.636 | 4.204 | 3.922 | 3.620 |
| L | 5.155 | 6.109 | 5.637 | 5.140 |

## Numerical checks

Maximum relative L2 errors for filter output and packed input and bias gradients
against FP32 PyTorch were 1.33e-07 in FP32 and 0.00174 in BF16.
The maximum first-layer output or gradient error versus BF16 shifts was 0.00408.
These are numerical checks. The use of FP32 accumulation can change the training trajectory.
No new chat, inference or accuracy scores were measured.

Total Vast.ai charges including the discarded timing launch were USD 0.159.
Source 52c58e4025f77f3ec2e911a3ba3bee58b18cef4d.
