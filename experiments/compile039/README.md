# Compiling mixed-length vg8 text updates on 0.39.0

**Keep the fixed-shape decoder for general training. Reuse local compiler caches
for repeated runs.** Variable row counts are useful for short, cold screens
with many batch shapes. They increased first-step latency, reduced median
throughput after warm-up at every size and lost on a cached L restart.
This evidence does not justify a new architecture revision.

## Results

The [summary](summary.json) compares one pair at each size. Times below are
seconds. Start covers all three probe steps. The first step alone has to
compile two graphs in either policy and misses later recompilations.

| Size | First static | First variable | Cold start static | Cold start variable | Cached start static | Cached start variable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 154.1 | 218.9 | 448.6 | 219.0 | 117.2 | 88.2 |
| M | 121.1 | 169.4 | 354.0 | 169.5 | 97.6 | 67.5 |
| L | 116.6 | 164.0 | 343.9 | 279.8 | 95.2 | 129.4 |

Reusing the static cache cut startup by 73.9%, 72.4% and 72.3%.
Each static restart hit the FX graph cache 12 times. Loading the cache
still costs time. A fresh worker with empty directories gets no such credit.

| Size | Graphs static → variable | Static ms/step | Variable ms/step | Variable throughput change | Projected seconds saved over 2,500 cold steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 6 → 2 | 93.017 | 93.970 | −1.01% | 227 |
| M | 6 → 2 | 81.946 | 82.141 | −0.24% | 184 |
| L | 6 → 4 | 139.831 | 141.525 | −1.20% | 60 |

The last column is an estimate on this exact distribution. S showed the
most variation between blocks. Compare policies **within each size**.
Different hosts can change both compilation and throughput. On L, a cold
saving of 64.1 seconds would be exhausted after about 37,850 steps if this
mix and the observed 1.694 ms/step difference held throughout.

### Numerical checks

The [CPU test](cpu.json) matched all hidden states and gradients exactly
with a graph-counting backend on 4XS. On GPU, all runs agreed on the
target counts. The largest absolute loss change from the cold static
reference was 0.0000248 on S and zero on M and L. Maximum relative L2
gradient differences were 0.505%, 0.397% and 0.480% for variable rows.
The independent static restart also differed by up to 0.324%, 0.392% and
0.478%. These are ordinary BF16 runs without deterministic mode. This
comparison cannot establish identical training trajectories or a change
in model quality.

## Partial batches in the ten-epoch recipe

**Adopt eager execution only for incomplete short slices of partial mixed
batches.** Counting the [actual C schedule](schedule.json) for seed 0,
39,932 of 39,942 text batches are full. Of the ten partial batches,
seven have no long rows and already use the eager tail path. The other
three each contain one book passage. Their short slices have 8, 12 and
16 rows of 512, respectively. These three input shapes each appear just
once. The 1×2,048 shape is used 21,032 times. Keep it compiled.

This distribution differs from the one-epoch screen. Even for a full
batch the ten-epoch schedule has at most two long rows. Thus the
variable-row estimates above cannot be applied to a release run.

On a separate RTX 3090, warm up one 20×512 pass per size. For each of
the three exceptional shapes, select short rows from the same frozen
0.39.0 inputs, run eagerly and then compile the shape and run it once.
Measure synchronized forward, masked loss and backward. The inputs have
the real slice sizes and content from the one-epoch pack. They are
not the literal last tokens from the ten-epoch schedule. Exclude the
unchanged long pass, optimizer, warm-up and diagnostics. See the [raw
records](tails) and [totals](tails.json).

| Size | Compile and run once (s) | Run eagerly (s) | Saved (s) | Max absolute loss change | Max relative gradient L2 change |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 32.76 | 0.37 | 32.39 | 0.000059 | 1.09% |
| M | 35.28 | 0.40 | 34.88 | 0.000123 | 1.28% |
| L | 40.23 | 0.63 | 39.60 | 0.000150 | 1.49% |

Times sum the three short passes per size. The nine pairs agree on
target counts. Gradients are compared before clipping in this test.
No full epoch was timed. Actual savings depend on host CPU, existing
cache entries and how often the data produces these shapes.

## Measurement

One on-demand RTX 3090 per size, running PyTorch 2.13.0+cu130 on Linux.
Each size runs **static cold → variable cold → variable cached → static cached**.
Each arrow starts a new Python process. The two policies have separate
Inductor, Triton and CUDA cache directories. Each pair of processes uses
the same physical GPU and the same local cache directory for its policy.
The directories disappear at the end of the job. No executable artifacts
are copied between hosts.

- Baseline is [vg8 at 972409a8](https://github.com/Nayjest/llm-training-corpus-nsm/commit/972409a821d0e3eae5cd2dad4463ff0a4a75f439).
  The candidate marks only the number of input rows as potentially dynamic
  before calling the compiled decoder. The sequence lengths stay fixed.
- Use the C recipe, seed 0, with nonzero taps and Binding output weights.
  Forward, loss, backward, clipping and AdamW all run. Set LR to zero
  to hold the weights fixed for numerical comparisons. Check loss and
  pre-clip norm, then compare the flattened clipped gradients to the
  cold static run. Copies and diagnostics run outside the timers.
- Use the same 18 batches from the [0.39.0 screen](https://github.com/Nayjest/llm-training-corpus-nsm/tree/ab2c7ae8c19cbdabc7297269e47a2b92339b682a/experiments/refine039).
  Each step reads 16,384 tokens. Six batches contain three long rows,
  eleven contain four and one contains five. The short pass reads 20,
  16 or 12 rows of 512, respectively. All sizes and paths share one
  input hash, including masks and book positions.
- Synchronize CUDA at both boundaries. Startup includes the decoder
  wrapper and the first three optimizer steps in order of **4, 3, 5**
  book rows. This covers all six input shapes. It excludes Python imports,
  model construction, data loading, host setup and cloud transfers.
  After those probes each process times four blocks of 18 steps. Report
  the median across eight blocks per policy and size. Block ordering
  reduces some drift but a single machine per size leaves host effects.
- A 2,500-step estimate uses the first three measured steps plus 2,497
  times the pooled median. It excludes chat and evaluation. It applies
  only to this mix of shapes. This is a timing study with no quality
  scores, trained checkpoints or full-length GPU runs.

## Reproduction

Run `python -m experiments.compile039.report` to check and summarize the
[raw GPU records](results). For the graph and gradient test use
`python -m experiments.compile039.cpu`. With the 0.39.0 data, books and
tokenizer installed, `python -m experiments.compile039.schedule` counts the
ordinary ten-epoch shapes on CPU and exits before model construction.

To regenerate inputs, use the linked screen's `prepare.py` with
`NSM_SCREEN=1`, then run `python -m experiments.refine039.subset 2500`. Return to this
branch and run `python -m experiments.compile039.prepare`. It checks the
frozen tensors' SHA-256 before selecting batches. On a dedicated GPU,
run `python -m experiments.compile039.runner s` with four OpenMP, MKL and
Inductor compilation threads. Repeat for m and l. Use `python -m experiments.compile039.tails` on one GPU
for the three sizes in the partial-batch test. The optional cloud
launcher is for paid runs with a separate allocation.
