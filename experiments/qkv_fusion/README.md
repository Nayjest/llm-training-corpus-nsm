# Can fusion close the short convolution speed gap?

This follows the [matched 0.28.0 screen](../arch028/RESULTS.md). It isolates
the cost of training with a width-four residual filter on Q, K and V.
Four compiled decoders run on the identical first 484 batches of seed 0.
The scalar baseline and the original four PyTorch shifts use the standard
attention path. Triton replaces the shifts only. A fourth control keeps
the scalar baseline but lets SDPA apply the causal triangle internally. The full
packed epoch digest must match the archived experiment before slicing.
Results and numerical checks are in [the tables](RESULTS.md).

The filter uses one dynamic coefficient per head per lag, plus static
per-channel biases. A tile covers 32 positions and one head. Forward
accumulates in FP32 before storing in the projection dtype. Backward gathers
from the current and next three outputs within each row, computes the
packed projection gradients and emits partial bias gradients for reduction.
Training uses [PyTorch's Triton integration](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html).
This is an independent implementation for the packed layout, inspired by
[Dynamic Short Convolutions Improve Transformers](https://arxiv.org/abs/2606.03825).
The harness only accepts dense training batches with no explicit padding
or cache. It leaves production code and inference unchanged.

The first timing launch at e285cc1f was discarded. During compilation a
causal mask could be materialized even without padding. A guard then
selected the old implementation in the training loop despite the isolated
kernel tests passing. The corrected launch removes this fallback and
records the filter call count from the compiled decoder graph. The audit
requires eight calls per forward on S and M and ten on L. Only the
corrected timing windows contribute to the tables. Costs include both
launches and provisioning attempts.

Numerical checks compare the filter output and gradients with FP32 PyTorch
at lengths 1, 3, 33 and 512. They also check row boundaries, causal order and
the first-layer projection, including the weight gradients, in BF16.
The two convolution implementations share their initialization. Exact
training trajectories can differ through rounding. The timing windows
measure speed only. They are repeated measurements on a single GPU per
size, with one seed. Compiled graphs may reuse cached code, so the first
100 steps per variant are excluded.

## Reproduction

Verify the archived tables without a GPU using
`python -m experiments.qkv_fusion.analyze --check`.

To rerun on the same release, check out
[the timing revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/52c58e4025f77f3ec2e911a3ba3bee58b18cef4d).
Prepare the exact training batches locally and run the CPU check.
CPU mode checks the gradient formula and the fallback. The Triton
kernels run only on a CUDA device.

```sh
python -m training.tokenizer
python -m experiments.qkv_fusion.prepare
python -m experiments.qkv_fusion.run s training/checkpoints/fusion_cpu --cpu
```

The following command rents GPUs. The archive sent to workers includes
the prepared token IDs from all six languages. Each job writes timing
windows to `training/checkpoints/qkv/<size>/metrics.json`.

```sh
python -m experiments.qkv_fusion.cloud up experiments/qkv_fusion/confirmed.yml --no-dashboard
```
