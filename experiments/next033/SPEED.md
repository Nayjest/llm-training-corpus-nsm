# Paired GEGLU timing

Run on one otherwise idle NVIDIA GPU with native BF16, Triton and the
training environment. Use a fresh process. For example, from the project root

```sh
python -m experiments.next033.speed --out training/checkpoints/ffn-speed.json
```

Every timed step includes the packed gate and up projection, the activation
times the up branch, the down projection, and backward into the input and both
weight matrices. The standard S/M/L C e10 configs supply the batch size (32),
sequence length (512) and widths (256/768, 384/1024, 512/1408).
These are the regular blocks. The last block has a slightly narrower FFN.
Weights and inputs start in FP32, with BF16 autocast on CUDA. A fixed synthetic
input, initial weights and output gradient are shared across all arms at each
size. There are no optimizer updates.

| JSON field | Activation and execution |
|---|---|
| `vg1` | SiLU, compiled gate and product |
| `vg2` | Exact GELU, compiled gate and product, timing reference |
| `tanh` | Approximate GELU using tanh, compiled gate and product |
| `fused` | Exact GELU equation, hand-written Triton forward and backward |
| `eager` | Exact GELU and product in eager PyTorch |

Inductor compiles the three gate functions with fixed shapes. The surrounding
matrix multiplications stay identical. The full training pipeline compiles
the whole decoder and can fuse operations across block boundaries. This
microbenchmark only measures the FFN. It excludes attention, normalization,
the vocabulary head, optimizer, data loading and evaluation. A timing gain here
needs verification in the full training path.

Each arm's output and gradients must stay within 2% relative L2 distance of
its own eager reference, including the hand-written kernel against exact GELU.
The fused kernel computes its intermediates in FP32, which can change BF16
rounding. The tanh variant changes the function and needs a quality comparison.
Neither check establishes bitwise equivalence or final model quality.

Compilation and validation precede five warm-up steps per arm. CUDA events
measure ten rounds of twelve forward/backward steps per arm. Rotations and
their reversals give each arm every position twice. The reported time change
is the median of paired per-round time ratios relative to vg2, minus one,
in percent. Negative means faster. The JSON file retains every round and
is replaced atomically after each completed size.

Run the contract tests with `python -m unittest experiments.next033.test_speed`.
On a CPU the kernel test is skipped. The equation, shape, ordering and summary
checks still run.
