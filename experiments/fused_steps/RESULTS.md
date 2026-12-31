# Paired GEGLU training steps on dataset 0.35.0

One NVIDIA GeForce RTX 3090, PyTorch 2.13.0+cu130, Triton 3.7.1. Seed 0.
The recipe packs 33,411 text steps and 1,671 chat steps.
Each timed cell uses 200 steps after 8 updates for warm-up.
A negative time change is faster. A positive throughput change is faster.

| Size | Phase | Standard ms/step | Fused ms/step | Paired time change | Targets/s change | Fused wins / 10 | Fused first | Fused second |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S | text | 41.58 | 41.02 | -1.21% | +1.23% | 9 | -1.36% | -0.92% |
| S | chat | 57.91 | 55.03 | -4.94% | +5.20% | 10 | -4.54% | -5.25% |
| M | text | 65.33 | 64.77 | -0.83% | +0.84% | 10 | -0.78% | -0.84% |
| M | chat | 92.02 | 87.69 | -4.73% | +4.96% | 10 | -4.64% | -4.79% |
| L | text | 117.13 | 116.21 | -0.79% | +0.79% | 10 | -0.73% | -0.82% |
| L | chat | 163.50 | 156.08 | -4.59% | +4.81% | 10 | -4.52% | -4.59% |

Times are separate medians. Paired changes use the median within-round time ratio.
The last two columns split the paired time change by execution order.

## Estimated change in time for optimizer steps

These projections weight the two phases by their planned step counts. They exclude
compilation, packing, evaluation and checkpoint I/O. They are not full-run timings.

| Size | Weighted change | Projected seconds saved |
|---|---:|---:|
| S | -1.46% | +21.7 |
| M | -1.09% | +25.4 |
| L | -1.04% | +43.4 |

## First update from identical weights

| Size | Phase | Initial loss, standard | Initial loss, fused | Relative gradient L2 error |
|---|---|---:|---:|---:|
| S | text | 9.0529709 | 9.0529709 | 0.21318% |
| S | chat | 9.0291519 | 9.0291252 | 0.41457% |
| M | text | 9.1013393 | 9.1013393 | 0.27490% |
| M | chat | 9.0960751 | 9.0962067 | 0.56828% |
| L | text | 9.1040897 | 9.1040897 | 0.39330% |
| L | chat | 9.1187201 | 9.1186609 | 0.81124% |

Packed input file SHA-256 `9de407b09abf6758fd4e83a2d0591587b807e02fb5f91ea1064c37bdabf97341`.
Source revision `691bba0399b531c6bc7c9da39b17b4907eec60e2`.

See [method](README.md) and the raw data for [S](results/s.json), [M](results/m.json) and [L](results/l.json).
