# Value + Gated training performance

The only control is the unmodified `training.value_gated.ValueGatedForCausalLM`
built by `training.model.build`. See [GPU timings and peak memory](../results.md).
Everything here is experimental and training-only.

## What changes

- `fused` concatenates the gate rows after QKV **once**, before creating AdamW.
  Each layer now issues one bias-free projection with no padding or extra
  parameters. Both matrices belong to the same decay group. The resulting
  weight layout is unsuitable for loading a control optimizer state or export.
  On S and M the added columns broke BF16 row alignment in the first CUDA
  attempt. The rerun materializes contiguous QKV and gate tensors for these
  widths before attention. The L path already has aligned rows.
- `compile` applies `torch.compile(fullgraph=True, dynamic=False)` to the
  fixed-shape decoder. Variable-length selection of valid targets, the head
  and AdamW stay eager. CPU uses the eager backend to test graph capture.
  GPU uses Inductor and requires an already working compiler environment.
- `chunked` processes up to `--chunk-size` valid targets per head projection.
  Each chunk immediately backpropagates its FP32 summed CE divided by the
  **total** valid count. The concatenated hidden gradient traverses the
  decoder once. The tied weight accumulates both head and embedding gradients.
  This bounds logits at chunk size × vocabulary, with an extra hidden-gradient
  buffer and more launches and casts. The objective and first-order gradients
  are unchanged up to rounding. This path does not support higher-order AD.

## Reproduce

Use the repository root and the existing environment from
`training/requirements.txt`. The commands below use a POSIX shell.
The benchmark uses the local release and its configured tokenizer.
For the 0.25.0 measurements we sampled records independently in en, es, pl
and uk, then called `training.data.packed` with epoch 0 and the configured
40% chat, 40% corpus, 20% plain mixture. It writes no training cache or weights.

```sh
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -B -m unittest -v experiments.gated.performance.test_performance

CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -B -m experiments.gated.performance.benchmark --device cpu --sizes xs \
  --variants fused chunked compile fused+chunked+compile --backend eager \
  --seed 7 --batch 2 --context 128 --samples-per-language 128 \
  --warmup 2 --steps 5 --repeats 2 --chunk-size 64
```

On an authorized BF16 CUDA host, use the same command for all three production
sizes. The control is included automatically. For a focused pair, pass one
name after `--variants`. Use a fresh Inductor cache for a cold-start comparison.

```sh
PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -B -m experiments.gated.performance.benchmark --device cuda --sizes s m l \
  --variants fused chunked compile fused+chunked+compile --backend inductor \
  --seed 7 --batch 32 --context 512 --samples-per-language 2048 \
  --warmup 5 --steps 30 --repeats 4 --chunk-size 1024 > gpu.jsonl
```

S/M/L use `qwen3-{s,m,l}-c-e10`. A CPU **data-only** check of the above GPU
settings produced 1,152 rows of 512, with 424,216 scored targets in the timed
window. The batch SHA-256 was
`1b47d281b9f1bdfd9a380db92fc72135a2817d63666775bf0e879b487647b60d`.
Increase `--samples-per-language` if requesting more rows than fit.

## Reading the JSON lines

Every repeat starts each variant from a private copy of the same CPU weights,
fresh AdamW state and identical device-resident batches. Each second repeat
reverses execution order. Rows include SHA-256 of the common source weights
and packed IDs, seed, device, versions, first and last loss. A first-loss
difference above 0.00002 on CPU or 0.01 on CUDA aborts the comparison.

- `cold_step_s` includes wrapper setup and one complete first update.
  `warmup_s` covers the following warmup updates. `compile_s` measures
  Dynamo callback intervals including lazy backward inside these phases.
  It overlaps them and must not be added again. Torch 2.13's internal callback
  API is version-specific. The harness resets Dynamo between runs and leaves
  the disk cache intact. Compilation during timing fails the run.
- `tokens_per_s` counts valid next-token targets, including EOS and excluding
  padding. Timed work covers masking, decoder, selected Linear + CE, backward,
  clipping, AdamW and gradient clearing at fixed config LR. Data preparation,
  host transfer, evaluation, checkpointing and the LR schedule are excluded.
- CUDA synchronizes at phase boundaries and resets peak counters after
  warmup. `peak_allocated_bytes` and `peak_reserved_bytes` are absolute PyTorch
  allocator peaks during timed steps, including the model, optimizer and
  resident batches. CPU reports null. Summary lines give per-repeat ratios
  against the matched control and their median.

## Verified CPU observations

Base `9bb3ae5e`, dataset 0.25.0, Windows, i7-12850HX, two threads, FP32,
Torch 2.13.0+cu130, Transformers 5.14.1. XS is a smoke test only.
[Raw timings](cpu.jsonl) cover 960 scored targets per timed window.

| Variant | Run 1 tokens/s | Run 2 tokens/s | Capture seconds, runs 1 / 2 |
| --- | ---: | ---: | ---: |
| Control | 1,147 | 626 | — |
| Fused | 1,223 | 503 | — |
| Chunked | 1,299 | 696 | — |
| Compile (eager) | 1,754 | 1,231 | 1.207 / 1.058 |
| Fused + chunked + compile (eager) | 1,507 | 1,058 | 0.716 / 0.799 |

First and last losses differed from the control by at most 0.000001.
Control throughput varied substantially, and fusion changed rank between
runs. These short timings only verify the benchmark workflow. Eager capture
does not measure Inductor code generation.

The FP32 tests check deterministic real packing, bounded projection sizes,
short tails, gradients of both head inputs and weights, nonzero gates, padding,
full logits and loss against the public control forward, all parameter gradients,
and parameters plus both moments after one clipped AdamW step.
The full-model gradient and post-step tolerances are 2e-6 absolute and 2e-5
relative. CUDA numerical equivalence remains unverified.

## Proposed decision rule

Keep the control through a full quality trial. Require numerical checks on the
target backend and a common outcome across S, M and L over at least four paired
repeats. Advance a candidate to a quality trial if median throughput improves
by at least 5% without increasing peak allocated memory, or peak allocated
memory falls by at least 15% with at most 2% throughput loss. Check that cold
compile cost amortizes over the planned run. Measure held-out quality separately
before adopting any change.
