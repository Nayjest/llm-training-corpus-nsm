# Which changes to Value + Gated are worth keeping?

**Keep scalar Value mixing.** The ten-epoch C recipe now
[raises the learning rate early](#early-learning-rate-on-0280) for
S, M and L. This improved the overall benchmark on one seed with
mixed results by language. New runs use [`vg9`](#refine-and-binding-on-0390) at all sizes.

## Testing the final read and decode speed on 0.39.0

**Keep [vg9](../../training/README.md#vg9) at every size.** Removing
Binding returns 64 intermediate channels to the GEGLU blocks. The other
candidate makes a second query using the first retrieval, then averages
both reads. They keep the same parameter budget. Both reduce mean chat
accuracy. The small effects of masking Binding on frozen weights did
not predict the result of reallocating its parameters during training.

| Decoder | S | M | L | Mean / 2,818 | Change in mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| vg9 control | 767 | 840 | 845 | 817.33 | 0.00 |
| Wider GEGLU without Binding | 748 | 760 | 839 | 782.33 | −35.00 |
| Binding with two reads | 710 | 808 | 837 | 785.00 | −32.33 |

The selection metric was the unweighted mean of correct whole replies
on chat benchmark 7.0.0 over S, M and L. The six new runs reuse the three
[vg9 controls](#refine-and-binding-on-0390). Each used the same 0.39.0
token packs, tokenizer, seed 0, C recipe, 2,500 text and 125 chat updates
with EMA. Each saw 37,381,884 text and 417,122 chat targets, including
the same book passages. Shared initial weights and total parameter
counts matched vg9 at each size. The short schedule measures early
learning and gives one observation per cell.

Relative to the 8,454 control answers, the wider GEGLUs gained 883
and lost 988. The second query gained 831 and lost 928. Neither
candidate improved a single size. On the separate transfer benchmark
the mean source ranking accuracy was 49.84% for vg9, 49.75% for the
wider GEGLUs and 50.25% for the second query. None showed reliable
rule application.

### Matched timing on one RTX 3090

| Size | Two vs one Refine, training throughput | Dense decode, batch 1 | Dense decode, batch 32 | Changed replies or stops | Correct reply change |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | −2.71% | +0.62% | +4.52% | 6 | −1 |
| M | −2.81% | +3.34% | +4.33% | 25 | −3 |
| L | −2.70% | +1.45% | +3.83% | 14 | 0 |

We timed the same frozen vg9 weights with the first Refine gate off and on.
The training column measures eager forward and backward on 32 short
rows of length 512. It excludes compilation, optimizer updates and long
passages. The extra pass cost 2.74% of throughput on average in this test.

Dense decode avoids dynamic row selection at single-token steps. It
runs GEGLU on all rows, then masks skipped updates. We timed generation
of 48 tokens after a 96-token prompt and alternated the order over six
timed pairs. Repeating the original path reproduced all 8,454 archived
replies and stop flags. Dense decode changed 45 and lost four correct
replies. **Reject it** under the same mean-quality rule.

### Why the transfer result matters

For each of 128 depots in six languages, the test varies the rule and
the parcel mass independently. It asks three questions about each story. With
vg9 the calibrated two-choice scores out of 3,072 were as follows.

| Size | Read the rule | Compare mass to cutoff | Apply the rule | Both mass comparisons correct / 1,536 pairs |
| --- | ---: | ---: | ---: | ---: |
| S | 1,549 | 1,536 | 1,540 | 0 |
| M | 1,536 | 1,534 | 1,543 | 1 |
| L | 1,543 | 1,539 | 1,535 | 4 |

In each pair only the mass changes, crossing the cutoff. The correct
choice reverses. Across the three sizes vg9 kept the same choice for
4,599 of 4,608 pairs. It got both sides right in five and reversed
them in four. These scores rank the two candidate answers after
subtracting their empty-prompt scores. They do not measure free
generation. The exact answers also show formatting problems.

The wider GEGLUs got both comparisons right in 14 of 4,608 pairs.
The second query raised this to 41 but reversed 35 pairs in the
wrong direction. It still kept the same choice on 4,532 pairs.

A useful next test would teach comparisons on paired examples where
changing a single number must change the answer. Keep the assessment
stories out of training. Measure pair accuracy on new templates,
numbers and units alongside the general benchmark.

[Protocol, code, timings, replies and paired results](https://github.com/Nayjest/llm-training-corpus-nsm/tree/1f89f48cf43c5a766606454065a1591309ebb77c/experiments/binding039)
are on the research branch.

## Refine and Binding on 0.39.0

**Adopt [vg9](../../training/README.md#vg9) at every size.** The same
learned scorer now decides whether to reuse the feed-forward block at
each of the two recurrent layers. M accounts for 39 of the 54 extra
correct replies. Moving Binding earlier and smoothing the gate both
ranked below this change.

Each cell counts correct whole replies on chat benchmark 7.0.0.
Select by the unweighted mean over S, M and L and keep vg8.1 on a tie.

| Decoder | S | M | L | Mean / 2,818 | Change in mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| vg8.1 control | 757 | 801 | 840 | 799.33 | 0.00 |
| Earlier Binding | 725 | 785 | 820 | 776.67 | −22.67 |
| Smooth Refine | 787 | 779 | 841 | 802.33 | +3.00 |
| Refine at both layers | 767 | 840 | 845 | 817.33 | +18.00 |

All twelve runs used the same 0.39.0 batches, tokenizer, C recipe,
seed 0, target counts and generation settings. The training jobs
matched initial weight hashes and parameter counts within each size.
The short schedule has 2,500 text updates including 9,245 book
passages of length 2,048, then 125 chat updates with EMA.
Deterministic training used PyTorch kernels on RTX 3090s.
A single short run per cell leaves full-training and seed effects open.

Across 8,454 paired answers, vg9 gained 975 and lost 921. Net changes
include +32 in Polish, +12 in Ukrainian and −2 in English. By skill,
`belief` gained 7 and `logic` gained 5, while `count` lost 1 and
`plan` lost 13. On the separate rule and event transfer test, source
ranking stayed near chance (49.73% to 49.84%) and exact answers fell
from 0.20% to 0.02%. The chat gain does not establish better general
reasoning.

| Size | vg8.1 text ms/step | vg9 text ms/step | vg8.1 generation ms | vg9 generation ms |
| --- | ---: | ---: | ---: | ---: |
| S | 69.9 | 72.3 | 579 | 405 |
| M | 117.9 | 88.0 | 792 | 586 |
| L | 164.0 | 159.9 | 465 | 470 |

Text times are medians over nine 250-step intervals after step 250.
Generation times are medians of three warm cached runs with 32 prompts
of 96 tokens and 48 new tokens each. Hosts differed across cells.
These timings cannot isolate the speed cost of the new pass.
Training evaluates it densely. On a separate frozen chat sample the
new gate selected 60.8%, 40.2% and 33.8% of input positions at the
first recurrent layer on S, M and L respectively.

[Protocol, code, generated answers and regraded results](https://github.com/Nayjest/llm-training-corpus-nsm/tree/c405ee62861556c542a6982d1ff0a5bf8d50be59/experiments/readout039)
are on the research branch. The twelve completed runs cost about $0.75
on Vast.ai including two interrupted starts on S.

## Compiling mixed-length vg8 batches on 0.39.0

**Adopt [vg8.1](../../training/README.md#vg81) at all sizes.** Keep fixed shapes
for ordinary batches. Skip compilation only for the incomplete short slice
of a partial mixed batch. The network, weights and inference path stay the
same. The new version distinguishes training runs because the kernels
round differently in BF16.

The actual ten-epoch C schedule at seed 0 has 39,942 text updates. Of the
ten incomplete batches, seven have no book passage and already run eagerly.
The other three have one book passage each. Their short slices use
8, 12 and 16 rows of 512, shapes that each occur once. The long pass uses
1×2,048, a shape that occurs 21,032 times. It stays compiled.

On a separate RTX 3090 we warmed up a 20×512 pass for each size. We then
took the three short slice sizes from the schedule and filled them with
real 0.39.0 rows from the frozen screen. We timed each forward, masked loss
and backward once eagerly and once with a new compilation. The unchanged
book pass and optimizer were excluded.

| Size | Compile and run once (s) | Run eagerly (s) | Saved (s) | Max absolute loss change | Max relative gradient L2 change |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 32.76 | 0.37 | 32.39 | 0.000059 | 1.09% |
| M | 35.28 | 0.40 | 34.88 | 0.000123 | 1.28% |
| L | 40.23 | 0.63 | 39.60 | 0.000150 | 1.49% |

Times sum the three short passes per size. The nine pairs agree on
target counts. Gradients are compared before clipping in this test.
No full epoch was timed. Actual savings depend on host CPU, existing
cache entries and how often the data produces these shapes.

[Measurement scripts, batch counts and raw timings](https://github.com/Nayjest/llm-training-corpus-nsm/tree/ea26ee3e75ed1a0541544afc7bd676e04a670856/experiments/compile039)
include the checks on target counts, losses and gradients.

### Alternatives for the whole decoder

**Reuse local compiler caches for repeats.**
With vg8 on Linux and PyTorch 2.13.0, a second process on the same RTX 3090
with the same compiler directories took **72–74% less time** to run the
first three text updates. This is a startup saving. The test did not
measure inference or a full training run.

| Size | Fixed, cold (s) | Fixed, cached (s) | Variable, cold (s) | Variable, cached (s) | Warm throughput change, variable vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 448.6 | 117.2 | 219.0 | 88.2 | −1.01% |
| M | 354.0 | 97.6 | 169.5 | 67.5 | −0.24% |
| L | 343.9 | 95.2 | 279.8 | 129.4 | −1.20% |

Each size used a dedicated GPU. All runs used the same 18 batches from
the one-epoch screen. The first three batches covered every combination
of 512-token rows and 2,048-token book rows in that screen.
The screen has 3–5 long rows per batch. The ten-epoch recipe has 0–2. Changing
only the row count from fixed to symbolic reduced the six decoder graphs
to two on S and M and four on L. The first step got slower on every size,
but fewer later compilations saved 230, 185 and 64 seconds overall on
a cold start. On a cached L restart the candidate took 34 seconds longer.

The warm rates use the median of eight blocks of 18 steps per policy,
including backward, clipping and AdamW with LR zero. Each policy ran
once cold and once in a new process with its own local caches. Small
timing differences can reflect host variation. Target counts matched.
The largest loss difference was 0.000025. Relative gradient differences
reached 0.505% with variable rows and 0.478% on a repeat of the control.
No quality claim follows from these timings.

## Binding and the second GEGLU pass on 0.39.0

**Adopt [Binding + Refine as vg8](../../training/README.md#vg8) for all sizes.**
It had the higher unweighted mean by 2.3 correct replies. The net gain
of 7 out of 8,454 comparisons (+0.083 percentage points) is small.
One short run per size cannot establish a repeatable advantage or
predict the result after ten epochs.

| Decoder | S / 2,818 | M / 2,818 | L / 2,818 | Mean correct | Change vs vg7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vg7 | 762 | 816 | 836 | 804.7 | 0 |
| Binding + Refine | 768 | 811 | 842 | 807.0 | +2.3 |

**Comparison.** Start at `fb115292` on 0.39.0 with seed 0. Run vg7 first
and the candidate second on the same RTX 3090 for each size. Both use
the C recipe with the same tokenizer, optimizer and chat EMA. Sample
2,500 of 6,761 text batches and 125 of 338 chat batches at evenly spaced
midpoints in order. All six models read the same 37,381,884 text and
417,122 chat targets, including 9,245 book passages of 2,048 tokens.
The controller replaced interrupted rentals before any models finished.
Only completed runs count. This tests early learning with one seed.

Binding adds a 48-channel causal attention head. The last decoder state
queries keys from the first recurrent layer and values after Refine in
the second. The output projection starts at zero. Removing 64 channels
across the widest GEGLUs keeps the parameter count identical to vg7.
Of 8,454 answer pairs, vg8 gained 967 and lost 960. English gained
19 and Ukrainian gained 5, while German lost 13. Transfer ranking
remained near chance (50.13% to 49.91%).

**Reject the fused Refine kernel.** On one 300 W RTX 3090 we rotated
four paths through eight blocks of 24 steps per size after warming up.
Throughput includes forward, backward, clipping and AdamW on dense
32 × 512 inputs. The timing job used a zero learning rate. It excludes
compilation, long book rows, chat and inference. Applying the existing
fused GEGLU to Refine reduced throughput by 0.09% on average. Neither
quality arm changed its activation kernel.

| Size | vg7 targets/s | Fused Refine targets/s | Binding + Refine targets/s | Binding + Refine vs vg7 |
| --- | ---: | ---: | ---: | ---: |
| S | 392,802 | 392,791 | 388,491 | −1.10% |
| M | 233,965 | 233,907 | 233,899 | −0.03% |
| L | 133,656 | 133,336 | 131,746 | −1.43% |

**Mixed-length training.** In the six quality runs, the first 250 steps
include compilation for three different splits of short and long rows.
Compare the median time per step over the next nine 250-step blocks.
The candidate always ran second and could reuse compiler artifacts.

| Size | vg7 ms/step | Binding + Refine ms/step | vg7 text total (s) | Binding + Refine text total (s) |
| --- | ---: | ---: | ---: | ---: |
| S | 55.6 | 57.6 | 516.7 | 465.2 |
| M | 76.4 | 77.2 | 441.8 | 415.2 |
| L | 198.4 | 195.6 | 781.9 | 790.2 |

[Experiment code, input hashes, raw answers, cache checks and timings](https://github.com/Nayjest/llm-training-corpus-nsm/tree/ab2c7ae8c19cbdabc7297269e47a2b92339b682a/experiments/refine039)

## Conditional FFN reuse on 0.38.0

**Adopt [Refine as vg7](../../training/README.md#vg7) at all sizes.**
It scored highest by the selection rule, the unweighted mean of correct
replies on S, M and L. The improvement costs 4.36% of text training
throughput. This was a **short screen with one seed**. The result
does not establish the ranking after ten epochs or with 2,048-token
book rows.

| Decoder | S / 2,818 | M / 2,818 | L / 2,818 | Mean correct | Change in mean vs vg6.1 | Text targets/s vs vg6.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vg6.1 | 778 | 830 | 859 | 822.3 | 0 | 0% |
| Bridge | 731 | 777 | 871 | 793.0 | −29.3 | −1.17% |
| Binding | 802 | 835 | 868 | 835.0 | +12.7 | −1.05% |
| Refine | 802 | 843 | 896 | 847.0 | +24.7 | −4.36% |

Bridge mixed first-layer and recent recurrent values. It lost on S
and M. Binding used a separate causal attention head to match keys
and values from different depths. It improved on all three sizes but
trailed Refine by 12 replies on average. We did not combine the two.
Refine reused the last recurrent layer's GEGLU on selected tokens.

**Matched inputs.** We sampled the one-epoch C recipe at `7ac78aad`
on 0.38.0 with seed 0, the same tokenizer, optimizer and chat EMA.
To fit the remaining shared balance we sampled about 38% of one epoch.
The twelve runs used identical tensors. We took complete batches at
evenly spaced midpoints in order, 2,500 of 6,623 text batches and
125 of 331 chat batches, with 37,889,610 text and 423,482 chat targets
per run. We rescored all 33,816 saved replies on chat benchmark 7.0.0.
The L control ran on a different RTX 3090 from the other eleven.
A preemption interrupted Bridge L. Only the completed restart counts.

**What changed.** Refine gained 954 replies and lost 880 relative to
the control. Accuracy rose from 2,467 to 2,541 out of 8,454 (+0.88
percentage points). Spanish gained 44 and English gained 21, while
German lost 12. On the first answer token, Refine chose a second pass
for 69.1% of control misses and 71.2% of control hits. The router
showed no preference for questions the control missed. Transfer
ranking stayed near chance (50.12% to 50.17%). Mean transfer exact
match rose from 0.63% to 3.45%, driven by S.

**Timing.** We measured all four decoders on one RTX 3090 with
32 × 512 dense text batches, forward, backward, clipping and AdamW.
After 24 warm-up steps we rotated the four variants over four blocks
of 24 steps each. The table averages the three per-size changes in
median throughput. It excludes compilation, chat, evaluation and
generation. The three rentals, including the interrupted attempt and
timing job, cost about $0.19 in total.

[Study code, saved replies, input hashes, transfer scores and GPU timings](https://github.com/Nayjest/llm-training-corpus-nsm/tree/6494c14a1d9cd26646137254d12851119060eee5/experiments/depth038)

## vg6.1 quality on 0.37.0

**Decision on 0.37.0.** Keep vg6.1 at every size. None of the three changes improved the
mean number of correct answers across S, M and L. The fastest variant
lost 69 correct answers across 8,454 comparisons. This study leaves
the architecture version and training defaults unchanged.

| Decoder | S / 2,818 | M / 2,818 | L / 2,818 | Mean correct | Change in mean | Text targets/s change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vg6.1 | 1,072 | 1,172 | 1,299 | 1,181.0 | 0 | 0% |
| Three DeltaNet-2 updates | 1,073 | 1,205 | 1,251 | 1,176.3 | −4.7 | −5.83% |
| No RoPE in DeltaNet-2 | 1,073 | 1,119 | 1,282 | 1,158.0 | −23.0 | +2.14% |
| Extra filter before GEGLU | 1,085 | 1,133 | 1,296 | 1,171.3 | −9.7 | −2.15% |

- **Three recurrent layers at quarters of the depth** replaced two at
  thirds. The change gained 33 answers on M and one on S but lost 48
  on L. Across sizes, 1,122 wrong answers became correct and 1,136
  correct answers became wrong. Counting gained 13, while English
  across all skills lost 57.
- **Removing recurrent RoPE** preserved QK normalization, gain and RoPE
  in ordinary attention. It sped up every size, with a loss of 53
  answers on M and 17 on L. S gained one.
- **A second four-tap causal filter** mixed the normalized FFN inputs
  in every block. It gained 13 answers on S and lost 39 on M and 3
  on L. Narrowing the widest FFNs kept the parameter count within
  0.052% of the control. The other arms matched its count exactly.

**Comparison.** Twelve full C-e10 runs used seed 0, release 0.37.0 at
`b189ed76`, the same 8,192-token vocabulary, schedule, optimizer and
chat EMA. All twelve input digests matched, including masks and chat
targets. Each run saw 36,342 text steps (519,320,178 targets) and
1,817 chat steps (6,272,729 targets). A Windows preparation check
gave a different step count and supplied no training data. All scored
runs used Linux and the production fused kernels on RTX 3090.
These kernels require the deterministic switch to be off. This single
seed measures the observed ranking, with no estimate of variation across
seeds. The newer 0.38.0 release was outside this comparison.

**Checks.** Regrading all 33,816 saved replies on chat benchmark 7.0.0
reproduced the table. Mean ranked transfer stayed between 49.93% and
50.22% and mean exact transfer was below 1% in every arm. Cached
and full-prefix decoding agreed on all 144 next-token choices on GPU
and again on CPU. Maximum relative logit error was below 0.00000167.

**Speed.** On one RTX 3090, each size used the same dense 32 × 512
batch. After 24 warm-up steps per arm, four rounds rotated the order
and timed 24 steps each, including backward, clipping and AdamW.
The table averages the three within-size changes in median throughput.
It excludes compilation, packing, chat training and inference.
[Raw timings, answers, transfer results and reproduction](https://github.com/Nayjest/llm-training-corpus-nsm/tree/c26f5f2b9b98354ed54ccfd071d101464e40fe72/experiments/vg7lab)
include the [per-size comparison](https://github.com/Nayjest/llm-training-corpus-nsm/blob/c26f5f2b9b98354ed54ccfd071d101464e40fe72/experiments/vg7lab/comparison.json).

## vg6.1 text training

**Adopt the fused [DeltaNet-2 training pass](../../training/README.md#vg61).**
The same vg6 decoder processed 9.41% more targets/s on average
over S, M and L. For a fixed number of targets this saves 8.55% of
the warmed text step time on average. All 18 paired windows improved.
We measured 2XL separately and excluded it from the S/M/L mean.

| C-e10 | vg6 targets/s | vg6.1 targets/s | Throughput change | Time per step |
| --- | ---: | ---: | ---: | ---: |
| S | 358,598 | 403,348 | +12.48% | −11.09% |
| M | 211,830 | 231,710 | +9.38% | −8.58% |
| L | 118,224 | 125,740 | +6.36% | −5.98% |
| 2XL | 45,162 | 47,230 | +4.58% | −4.38% |

**Same-card comparison.** On one 350 W RTX 3090 we alternated which
version ran first over six pairs of 24-step windows after 24 warmup
steps each. The table gives median throughput, then changes computed
from unrounded medians. Each version used identical initialized weights
and nonzero filter taps, a fixed synthetic batch of 32 × 512 tokens,
16,352 targets, BF16 compiled decoding, loss, backward, clipping and AdamW
at zero LR. The 2XL probe ended
at 87 °C and 1,050 MHz. All six pairs favored vg6.1, with gains from
0.57% to 7.27%. The 2XL magnitude deserves caution. The earlier vg5.1
comparison used a different card.
These measurements establish a gain over vg6. They exclude compilation,
data preparation, chat and evaluation. [Raw windows and scripts](https://github.com/Nayjest/llm-training-corpus-nsm/tree/8b81574995e758973b45a606e9ab934aaf5ad2a2/experiments/vg6lab#vg61-training-measurements).

**Numerical checks.** An initial inverse based on repeated squaring
failed with identical keys. The replacement solves triangular blocks
by doubling the block width. We compared output and all five input
gradients with PyTorch in FP32 on ordinary inputs, identical keys and
both extremes of the decay range. Maximum relative L2 error was below
1.61 × 10⁻⁶. On the complete BF16 models the first step differed by
at most 0.000051 in loss and 1.30% in relative L2 gradient error.
On the three trained S/M/L checkpoints, CPU logits and cached decoding
matched the prior implementation exactly.

**Scope.** The optimizer, model shapes, tokenizer, inference and export
path are unchanged. Training arithmetic differs, so rounding can affect
the learned weights. No additional quality run or chat gain is claimed.
Keep `--legacy-vg6` for the previous arithmetic and unfinished vg6 runs.

## Two recurrent layers on 0.36.0

**Adopt [vg6](../../training/README.md#vg6) for the highest mean chat
score.** Two DeltaNet-2 updates with Canon-A throughout the model added
50 correct answers across 8,454 questions. Accuracy rose from 40.18%
to 40.77% (+0.59 percentage points). L contributed 43 of the 50. The
tradeoff is slower training. The quality rule takes the best mean over
S, M and L and uses that decoder at every size.

| Decoder or generation policy | S / 2,818 | M / 2,818 | L / 2,818 | Mean correct | Mean change |
| --- | ---: | ---: | ---: | ---: | ---: |
| vg5 control | 1,049 | 1,152 | 1,196 | 1,132.3 | 0 |
| First and recurrent filters only | 1,057 | 1,126 | 1,185 | 1,122.7 | −9.7 |
| **Two DeltaNet-2 layers** | **1,055** | **1,153** | **1,239** | **1,149.0** | **+16.7** |
| Parallel attention and FFN | 1,029 | 1,106 | 1,197 | 1,110.7 | −21.7 |
| Always repeat one block | 1,040 | 1,135 | 1,187 | 1,120.7 | −11.7 |
| Repeat for low confidence | 1,039 | 1,140 | 1,184 | 1,121.0 | −11.3 |

**Comparison.** Twelve full runs used C-e10 on seed 0 at `59c5da97`
with the new role-binding exercises in #602. Older scores on the same
dataset version predate these exercises. We trained new controls and
verified matching digests of the input IDs, loss masks and chat targets
across all runs. Each used the same 8,192-token vocabulary, 35,429 text
steps (506,189,229 targets), 1,771 chat steps (6,170,523 targets), late
averaging and benchmark 7.0.0. Both the control and the winner have
8,910,533 / 17,288,326 / 36,302,984 parameters. No 2XL training was
part of this study. [Raw answers, training records and reproduction](https://github.com/Nayjest/llm-training-corpus-nsm/tree/8dc1251a373ea727400aceabe9aa9c8c91ed803b/experiments/vg6lab#selection).

**Quality limits.** vg6 gained 1,165 replies and lost 1,115. Counting
gained 14, belief and logic each gained 2. Data reading lost 16 and
games lost 12. Spanish gained 17, Polish 16, German 12 and English 10.
Ukrainian broke even and French lost 5. Ranked transfer remained close to
chance (50.20% to 50.04%). A single seed gives no estimate of variation
across seeds. Every quality run used vg5 training arithmetic. Production
vg6 retains the [vg5.1 kernel](#vg51-text-training) on supported shapes.
Its rounding can change the learned weights. The exact combined training
path has no separate chat score.

**Rejected changes.** Retaining local filters only at the input and
recurrent layer gained 4.12% in text throughput. Feeding attention and
FFN the same residual input gained 2.48%. Both lost chat accuracy. Using
the control weights, we repeated the first ordinary block after DeltaNet
with a separate cache and a quarter-strength residual. Fixed generation
time rose 13.45% on average (32 prompts, 96 tokens in and 48 out).
An offline policy selected the repeated reply in 2,805 cases with first
token confidence below 0.60. Both policies lost accuracy on all sizes.

**Cache checks.** All 180 cached next-token choices agreed with full
prefix evaluation on GPU. With TF32 allowed, nine of 15 probes crossed
the original 0.001 relative L2 threshold for logits. The maximum was
0.001264 rounded up. Rechecking the same checkpoints in CPU FP32 gave
a maximum below 0.00000219 and agreement on all 180 choices. On the
three winning checkpoints the production decoder reproduced the study's
initialization, logits and gradient norms exactly on CPU, including
after reloading.

**Integrated training speed.** On a single 350 W RTX 3090 we timed
all six orders of the three versions. Each path used 24 warmup steps
and six 24-step windows with the same synthetic 32 × 512 batch and
nonzero Canon-A taps. Medians include loss, backward, clipping and AdamW
at zero LR. The average of the three throughput changes was −10.62%
vs vg5.1 and −6.68% vs vg5. At fixed text volume, the measured time
per step rose 11.93% on average vs vg5.1. This excludes setup, chat
and evaluation.

| Size | vg5 targets/s | vg5.1 targets/s | vg6 targets/s | vg6 vs vg5.1 |
| --- | ---: | ---: | ---: | ---: |
| S | 412,158 | 430,135 | 375,753 | −12.64% |
| M | 251,436 | 262,585 | 234,331 | −10.76% |
| L | 142,049 | 148,375 | 135,805 | −8.47% |

The twelve training runs, generation checks and all timing jobs cost
about $2.59 on Vast.ai. The dataset changed to 0.37.0 during the study.
The new training pipeline passed compatibility checks. The quality
measurements above apply to 0.36.0 only.

## vg5.1 text training

**Adopt fused RMSNorm and Canon-A for supported text steps.** The
[vg5.1 trainer](../../training/README.md#vg51) processed **4.43% more
targets per second** on average over S, M and L. The decoder, tokenizer,
number of parameters and generation path stayed the same.

| Size | vg5 targets/s | vg5.1 targets/s | Throughput change |
| --- | ---: | ---: | ---: |
| S | 415,416 | 435,811 | +4.91% |
| M | 251,688 | 262,130 | +4.15% |
| L | 140,946 | 146,918 | +4.24% |

**Measurement.** We compared both paths on the same RTX 3090 (350 W),
PyTorch 2.13.0 with CUDA 13.0, using the compiled BF16 decoder and
nonzero Canon-A taps. Each step used a fixed synthetic batch of 32 × 512
tokens, 16,352 targets, fused cross-entropy, backward, clipping and AdamW
with zero LR. After 24 warmup steps per path we alternated which path ran
first over six pairs of 24-step windows. The table gives median rates.
The headline averages the three unrounded relative changes.
[Runner and raw windows](https://github.com/Nayjest/llm-training-corpus-nsm/tree/95e826348f8249443a6e7f8fccda9ae64e412d84/experiments/vg6lab#training-throughput).

**Checks and scope.** An earlier comparison on a different RTX 3090
found +4.39% across the three sizes. The maximum relative L2 error for
the filter output and gradients was below 1.8 × 10⁻⁷ in those fixtures.
The integrated CUDA gradient test also passed. Rounding can affect the
weights learned over many updates. We measured warmed text steps only.
There is no full-run timing, inference speedup or chat gain attributed
to this change. Use `--legacy-vg5` to reproduce the older arithmetic.

## Canon-A with DeltaNet-2

**Adopt the combined decoder as [vg5](../../training/README.md#vg5) at all sizes.**
Adding a learned four-tap filter before the attention projections improved
mean chat accuracy from 40.40% to 40.86% (+0.46 percentage points).
M accounts for most of the gain. S lost six replies.

| Size | vg4 correct / 2,818 | Combined correct / 2,818 | Change | vg4 parameters | Combined parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 1,076 | 1,070 | −6 | 8,910,533 | 8,910,533 |
| M | 1,115 | 1,156 | +41 | 17,297,286 | 17,288,326 |
| L | 1,224 | 1,228 | +4 | 36,309,896 | 36,302,984 |
| **Mean** | **1,138.3** | **1,151.3** | **+13.0** | | |

**Selection.** Choose one decoder for all sizes if it increases the unweighted
mean over S/M/L. We reused the [vg4 controls](#four-decoder-candidates-on-0360)
at the exact same 0.36.0 snapshot (`2526fcbf`, before #602), tokenizer and
C-e10 recipe. We checked the digests of the input IDs, loss masks and chat
targets. Each run used seed 0, ten epochs, 35,429 text steps and 1,771 chat
steps with late averaging. Benchmark 7.0.0 regraded both sets of 8,454
answers. Both arms trained with vg4's PyTorch loss. Production vg5 retains
the [vg4.1 loss](#vg41-text-training), whose rounding can affect training.
We have no separate chat score for this combination of loss and decoder.

**Where the score changed.** The combined model gained 1,060 answers and lost
1,021. Spanish gained 28 and Polish 18. English lost 11 and Ukrainian 5.
Belief gained 4, logic 2 and counting lost 8. Ranked transfer remained close
to chance (49.98% to 49.78%). A single seed gives no estimate of variation
across seeds. These results support the stated chat decision only.

**Cache verification.** The first research implementation discarded the
recurrent layer's three preceding inputs during generation. We excluded the
first S run and interrupted M and L before evaluation. We ran all three from
scratch with the correction. On the final weights, cached and full-prefix
decoding agreed on all 60 next-token checks. The [archive](https://github.com/Nayjest/llm-training-corpus-nsm/tree/214e737b15e7fe7a5bbc95c4dfa412a77a08b0c8/experiments/vg4next)
contains the input digests, raw answers, cache tests and regrading code.

**Net training speed.** On the same 300 W RTX 3090, vg5 processed 1.4%
more targets per second than vg4 and 5.9% fewer than vg4.1 on average.
We selected vg5 for mean chat quality. The loss optimization paid for
most of the local filters' cost. L was 0.7% slower than vg4.

| Size | vg4 targets/s | vg4.1 targets/s | vg5 targets/s | vg5 vs vg4 | vg5 vs vg4.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 381,030 | 427,072 | 396,196 | +4.0% | −7.2% |
| M | 240,376 | 258,013 | 242,791 | +1.0% | −5.9% |
| L | 137,010 | 142,473 | 136,044 | −0.7% | −4.5% |

The [three-way timing](https://github.com/Nayjest/llm-training-corpus-nsm/tree/a8ffc55d4fb334ce95eda90960a4150764f88e9d/experiments/vg4next#final-training-comparison)
rotated the paths through all six orders with 24 steps per window after
24 warmup steps each. It used the full compiled text step, synthetic
32 × 512 batch, clipping and AdamW at zero LR. The table shows medians.
Here vg4.1 gained 7.8% over vg4. The earlier 5.5% measurement below used
a different card. These figures exclude chat, validation and inference.

The follow-up cost about $1.27 on Vast.ai, including the excluded work,
three complete corrected runs and all timing checks. Reusing the archived
vg4 predictions avoided three additional training runs.

## vg4.1 text training

**Use the fused text loss across all sizes.** [vg4.1](../../training/README.md#vg41)
keeps the vg4 network and speeds up the supervised text step. On a 350 W RTX 3090,
peak allocated memory fell by 1,023–1,024 MiB. Mean throughput improved by
5.5% over vg4. The gap to vg3.1 narrowed from 14.3% to 9.6% on this machine.

| Size | vg3.1 targets/s | vg4 targets/s | vg4.1 targets/s | vg4.1 vs vg4 | vg4.1 vs vg3.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 461,424 | 375,165 | 388,933 | +3.7% | −15.7% |
| M | 359,283 | 310,548 | 335,572 | +8.1% | −6.6% |
| L | 208,437 | 186,296 | 195,217 | +4.8% | −6.3% |

**Measurement.** We alternated vg4 and vg4.1 on the same weights and ran
vg3.1 separately on the same card. Each path used 24 warmup steps and six
windows of 24 steps. Report the median rate per size, then average the three
relative changes. A step predicts 16,352 targets from a synthetic 32 × 512
batch with the compiled decoder, fused GEGLU, backward, clipping and AdamW
at zero learning rate. The [release timings](https://github.com/Nayjest/llm-training-corpus-nsm/tree/bf554da5ae83dc8aa2d197323ef78438687afbb4/experiments/vg4next/release/paired.json)
exclude compilation, data loading, evaluation, chat and inference.

**Other timings.** An earlier 390 W test of the two-pass prototype gave
+12.2%, +7.4% and +4.2%. The gain on S varied most between machines.
Keep the [original quality study](#four-decoder-candidates-on-0360)'s 300 W
throughput measurement separate. On a 210 W card we also tried parallel
reads, grouped reads and wider DeltaNet chunks. Mean changes were +1.24%,
−0.27% and +0.69%. The first-to-last control timings varied more than this
on S. Keep the existing recurrence.

**Numerics.** On identical partially masked BF16 model outputs at 1×, 5× and
12×, the largest absolute mean loss difference from PyTorch was below
0.000001. The largest relative gradient error (L2) was 0.00255%. The CUDA
tests also cover partial instruction masks and a short batch. Changes in
rounding can affect learned weights. We did not retrain to measure chat
quality for this kernel. The [archive](https://github.com/Nayjest/llm-training-corpus-nsm/tree/bf554da5ae83dc8aa2d197323ef78438687afbb4/experiments/vg4next)
includes the scripts and measurements for all three speed tests.

## Four decoder candidates on 0.36.0

**Adopt the [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791) hybrid as [vg4](../../training/README.md#vg4) at all sizes.**
It scored 26, 14 and 16 more correct answers on S, M and L at exactly the vg3.1
parameter counts. Mean accuracy rose from 39.73% to 40.40% (+0.66 percentage
points before rounding). Canon-A also improved the mean but finished second.
Attention Residuals and moving the outer FFNs to the middle lost on average.

| Decoder | S / 2,818 | M / 2,818 | L / 2,818 | Mean / 2,818 | Mean change | Training targets/s vs vg3.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vg3.1 | 1,050 | 1,101 | 1,208 | 1,119.7 | — | — |
| **Gated DeltaNet-2** | **1,076** | 1,115 | **1,224** | **1,138.3** | **+18.7** | −10.5% |
| Canon-A | 1,067 | **1,134** | 1,188 | 1,129.7 | +10.0 | −5.7% |
| Block Attention Residuals | 1,007 | 1,095 | 1,222 | 1,108.0 | −11.7 | −9.7% |
| Middle FFNs | 1,019 | 1,122 | 1,177 | 1,106.0 | −13.7 | +3.3% |

**Protocol.** Pick the largest mean chat pass count above vg3.1, weighting
S, M and L equally. Use one architecture for all sizes. The control and all
four candidates used dataset 0.36.0 at `2526fcbf`, the same whole-word
tokenizer, C-e10 recipes, seed 0, ten text epochs and chat with late averaging.
The new role-binding tasks from #602 arrived later and were absent from all arms.
Each run took 35,429 text steps and 1,771 chat steps. One SHA-256 digest
matched across every run's input IDs, loss masks and chat targets. We regraded
all 42,270 answers with benchmark 7.0.0. One seed gives no estimate of
variation across seeds. Smaller sizes inherit the decision.

**Trade-off.** On a single 300 W RTX 3090 the hybrid processed 12.5%, 10.8%
and 8.0% fewer text targets per second on S, M and L. The matched test includes
forward, backward, clipping and AdamW at zero learning rate after warmup.
It excludes chat and inference. Full runs used different hosts with different
power limits, so the table uses the matched measurement.

**Where quality changed.** Across all three sizes vg4 gained 1,131 answers
and lost 1,075. English gained 32 and Ukrainian 27. Spanish lost 8.
Belief gained 10, counting 7 and logic stayed level. Choice lost 18 and
prediction lost 12. The separate transfer test stayed near chance
(49.96% to 49.98% ranked accuracy). This supports the chat score improvement
under the stated rule. It leaves broad reasoning and transfer gains unproven.

The [experiment archive](https://github.com/Nayjest/llm-training-corpus-nsm/tree/33b1e64420d1286fd4cc7fead44191853b6dec9b/experiments/vg4lab)
contains the four implementations, input digests, answers, transfer and
timing records and the regrading script. Only the selected change enters
the trainer. Vast.ai billed about $3.12 including the matched speed test and
a Canon L restart in epoch one.

## Decoder and chat training on 0.35.0

**Use vg3 at every size.** It adds one attention head, reallocates the
remaining parameters between depth and FFN channels, and averages the
late chat weights. S, M and L gained 22, 7 and 37 correct replies. The
equal-weight mean rose from 888 to 910 out of 2,098 (+1.05 percentage
points). The change fits inside the vg2.1 parameter budgets. See the
[dimensions and compatibility flags](../../training/README.md#wider-decoder-and-late-averaging-in-vg3).

| Candidate | S / 2,098 | M / 2,098 | L / 2,098 | Mean / 2,098 | Mean change |
|---|---:|---:|---:|---:|---:|
| vg2.1 | 858 | 888 | 918 | 888.00 | 0.00 |
| vg2.1 + EMA | 857 | 892 | 940 | 896.33 | +8.33 |
| Wide | 849 | 895 | 938 | 894.00 | +6.00 |
| Wide + EMA | 854 | 894 | 949 | 899.00 | +11.00 |
| Moderately wider | 860 | 890 | 939 | 896.33 | +8.33 |
| **Moderately wider + EMA (vg3)** | 880 | 895 | 955 | 910.00 | +22.00 |
| Squared ReLU | 830 | 864 | 963 | 885.67 | -2.33 |
| Squared ReLU + EMA | 843 | 858 | 963 | 888.00 | 0.00 |
| vg2.1 + cosine chat LR | 859 | 897 | 939 | 898.33 | +10.33 |
| vg2.1 + compiled chat | 856 | 892 | 915 | 887.67 | -0.33 |

The winner has 6, 7 and 9 layers. The more aggressive width change
uses 5, 6 and 8. With the chosen shape alone the mean rose by 8.33.
Averaging added 13.67 more on that shape. Averaging alone on vg2.1
added 8.33. Start the exponential average halfway through chat and
move it 1% toward the current weights at each remaining step. These
are observed differences on a single seed. Training on 4XS through
XS remains unmeasured.

### Scope and timing

The [archive](https://github.com/Nayjest/llm-training-corpus-nsm/tree/b4798d84592596b08e68ee6b9a14d15ca1aa16f3/experiments/final035) contains the runner, compressed responses,
timings and [regrading scripts](https://github.com/Nayjest/llm-training-corpus-nsm/tree/b4798d84592596b08e68ee6b9a14d15ca1aa16f3/experiments/final035#review-without-training).
All 12 training runs used the same six-language C-e10 inputs at
[164ab57c](https://github.com/Nayjest/llm-training-corpus-nsm/tree/164ab57c),
seed 0, the digit-split 8K tokenizer, one book pass, rotating access,
instructions and contrast families. A SHA-256 over all input ids, masks
and chat targets matched on the eight hosts and the local CPU.
The access inventories used in the runs match the release pins. Regenerating
the German inventory with the later generator yields a different hash.
AdamW ran 33,411 text updates and 1,671 chat updates. Two additional
chat runs per size branched from the identical vg2.1 weights and AdamW
state. All 30 sets of answers were graded again offline. The 7.0.0
grader agreed with 6.0.0 on all 2,098 shared checks. The extra 720
checks and the dependency families added to main after launch were
outside this comparison.

| Size | vg2.1 training seconds | vg3 training seconds | Change in time | Compiled chat throughput on vg2.1 |
|---|---:|---:|---:|---:|
| S | 1,406 | 1,267 | −9.9% | +57.0% |
| M | 2,158 | 2,023 | −6.2% | +50.2% |
| L | 3,706 | 3,906 | +5.4% | +46.7% |

Training times cover text and chat including compilation and EMA
collection, excluding data preparation, evaluation and saving. The
models ran on different RTX 3090 hosts. Total observed time fell about
1%, with a slower L. Treat the speed difference as inconclusive.

Reusing the compiled text decoder beat eager chat in all 18 paired
timing rounds on the same GPUs, but changed gradients and lost one
correct answer across the three sizes. Keep eager chat. Deferring
the token count alone improved median throughput by at most 0.36%.
Keep the existing counter. Reuse packed inputs in the archive when
comparing recipes. A persistent training cache would have to track
dataset, seed, tokenizer, book and generator changes.

The series cost about $2.23 including one host replaced during startup.

Do not ship the more aggressive width change, squared ReLU, or the
cosine chat learning rate (0.0001 to 0.00001). Each scored below
vg3. The learning rate alone helped on all three sizes. Its interaction
with vg3 is unknown.

### What improved and what did not

| Checks pooled over S, M and L | vg2.1 correct | vg3 correct | Total |
|---|---:|---:|---:|
| Count | 82 | 88 | 198 |
| Belief | 143 | 152 | 336 |
| Logic | 14 | 12 | 36 |
| Unknown | 6 | 9 | 24 |
| Separate unknown prompts | 141 | 199 | 288 |
| Separate multiplication prompts | 17 | 11 | 288 |
| Separate verification prompts | 271 | 260 | 576 |
| Separate concept prompts | 10 | 16 | 288 |

Across the three sizes, vg3 solved 839 checks missed by the control and
missed 773 that it solved. The largest gains by language were Ukrainian
(+38) and English (+22). Spanish lost nine checks. The largest changes
by skill were new paraphrases (+32), planning (+17) and tables described
in prose (−13). The `beyond` generalization group lost ten checks.

The last four rows of the table are exact matches on a separate held-out sample.
They contribute no points to the main score. Ranking two answers in
the rule/event transfer test stayed near 50% for both models. Neither
passed all four combinations by exact match on any source. The chat
gain provides no evidence of a general reasoning breakthrough.

### Next comparisons in priority order

1. Reuse a vg3 text checkpoint and optimizer for paired chat tails.
   Try the cosine schedule with EMA, then the compiled decoder if the
   quality holds. Both changes can be tested without repeating text.
2. Train paired examples where changing one quantity, event or rule
   changes the correct answer. Track both answers in each pair and
   the held-out transfer grid alongside multiplication and verification.
3. Test partial factorization of the tied vocabulary with the saved
   parameters assigned to GEGLU. Earlier factorization
   improved some language-modeling measures but did not justify
   replacing the decoder.
4. Revisit local QKV mixing only if a short paired timing test closes
   the earlier throughput gap. Score the gated variant on held-out
   questions before a full run.

## Fused GEGLU on 0.35.0

**Keep the fused GEGLU kernel.** Fusing the packed GELU and product shortened
the complete training step in 59 of 60 paired rounds on one RTX 3090.
Both variants used the same six-language C recipe inputs from dataset
0.35.0, seed 0, with rotated access, one full book pass, instructions
and contrast families. The sampled batches span all ten text epochs.
The initial weights, masks, targets, clipping and AdamW settings match.

All six access inventory hashes matched the dataset pins. Generating
them on a clean checkout of 8c32ef0c produces 35,110 German training
rows instead of the release's 35,084. The [reproduction instructions](https://github.com/Nayjest/llm-training-corpus-nsm/blob/88f7e59d2f1320bc7fe1c82390237574341ceb4d/experiments/fused_steps/README.md#reproduction)
use the generator from the release commit for these inventories.

| Size | Text time change | Chat time change | Faster rounds / 20 | Estimated training step time change | Estimated seconds saved |
|---|---:|---:|---:|---:|---:|
| S | −1.21% | −4.94% | 19 | −1.46% | 21.7 |
| M | −0.83% | −4.73% | 20 | −1.09% | 25.4 |
| L | −0.79% | −4.59% | 20 | −1.04% | 43.4 |

Each phase used eight warm-up updates and ten alternating pairs of
twenty timed updates. The table uses the median paired time ratio.
The estimates weight the two phases by 33,411 text steps and 1,671
chat steps. They exclude compilation, packing, evaluation and saving.
The earlier S result of 12.14% covered an isolated feed-forward block.

The largest relative difference in the full initial gradient was 0.81%
in BF16. The exact GELU equation and inference for fixed weights are
unchanged. Training can produce different weights. This speed test did
not measure final benchmark quality. The research runs used the original
vg2 label. The [production revision](../../training/README.md#fused-geglu-in-vg21)
separates them from future runs and records the backend for comparisons.

[Paired timings and gradients](https://github.com/Nayjest/llm-training-corpus-nsm/blob/88f7e59d2f1320bc7fe1c82390237574341ceb4d/experiments/fused_steps/RESULTS.md)
and [method and code](https://github.com/Nayjest/llm-training-corpus-nsm/blob/88f7e59d2f1320bc7fe1c82390237574341ceb4d/experiments/fused_steps/README.md).

## Four follow-ups to GEGLU on 0.33.0

**Keep `vg2` at every size.** All four candidates scored lower on
average in both chat benchmarks. We reused the three existing final vg2 checkpoints
and trained one model per size for each candidate.
Each run used ten epochs and chat on 0.33.0, seed 0. Within each
size, file and tokenizer hashes, access rotation, book schedule,
parameter counts and logged steps, targets and learning rates matched.

The individual scores, first mean and change use chat 1.0.0 on GPU.
Each size had equal weight in the decision. After benchmark 2.0.0
shipped we generated all 15 sets of chat answers again in FP32 on
CPU. Of the 977 prompts, 805 matched between versions, counting duplicates.
Compare models within each version. Concept recall is separate.

| Variant | S / 977 | M / 977 | L / 977 | Mean / 977 | Change vs vg2 | 2.0.0 mean / 977 | Concepts mean / 882 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vg2 | 382 | 406 | 435 | 407.67 | +0.00 | 407.00 | 193.67 |
| Predict two tokens | 375 | 399 | 428 | 400.67 | -7.00 | 398.33 | 183.67 |
| Repeat middle pair | 364 | 383 | 414 | 387.00 | -20.67 | 384.00 | 198.67 |
| 50% RoPE | 381 | 410 | 416 | 402.33 | -5.33 | 403.33 | 191.33 |
| 75% RoPE | 353 | 403 | 411 | 389.00 | -18.67 | 384.00 | 202.67 |

The two RoPE variants rotated 32 or 48 of each head's 64 channels.
75% RoPE gained nine concept answers on average but lost 18.67 on chat.
For multi-token prediction, a rank-12 adapter predicted the token
at position t+2 with 15% of the text loss weight. Reducing the last
FFN by eight channels preserved the parameter budget. Each size
lost seven chat checks. Repeating the middle two layers with shared
weights and separate cache slots cost 42.8% more training time on M
and lost 23 chat checks. Rentals differed, so timing includes host effects.

**GEGLU speed.** On one RTX 3090 the compiled SwiGLU and GEGLU
feed-forward blocks differed by at most 0.6% in median paired time.
This does not explain the earlier 13.7% training time increase on M.
A fused Triton implementation cut block time on S by 12.14% and
showed no useful gain on M or L. These timings include forward and
backward for a single FFN. The [0.35.0 follow-up](#fused-geglu-on-0350) measured complete steps.

**The 14 lost concepts on L after switching to vg2.** Category
verification gained 26 hits while correct unknown replies lost 25.
Counting body parts, retrieving properties and completing a word in
context lost five, four and three hits respectively. For 37 count
questions with answer 2, vg2 said 4 on 34 occasions. Per-token
negative log likelihood of the correct replies fell slightly overall.
The exact-match drop alone does not establish a general loss of knowledge.
Across all 15 models, none solved a full book apply/reverse pair
in both option orders. The book check remains a separate diagnostic.

See [answers, per-skill results and charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/6d9369516f869ab4079968df9a7d782c55d4793d/experiments/next033/RESULTS.md),
[the L diagnosis](https://github.com/Nayjest/llm-training-corpus-nsm/blob/6d9369516f869ab4079968df9a7d782c55d4793d/experiments/next033/CONCEPTS.md) and [the paired timing method](https://github.com/Nayjest/llm-training-corpus-nsm/blob/6d9369516f869ab4079968df9a7d782c55d4793d/experiments/next033/SPEED.md).
The [reproduction steps](https://github.com/Nayjest/llm-training-corpus-nsm/blob/6d9369516f869ab4079968df9a7d782c55d4793d/experiments/next033/README.md) include an offline answer viewer.

## GEGLU on 0.33.0

**Use GEGLU for all sizes.** Replacing SiLU with exact GELU in the
feed-forward gate raised the mean by 16 correct answers out of 977
(+1.64 percentage points). The attention gates, value mixing and
parameter counts stayed the same. The decision used the mean chat
count with equal weight for S, M and L. The other tests are diagnostics.

| Size | vg1 chat / 977 | GEGLU chat / 977 | Change | vg1 concepts / 882 | GEGLU concepts / 882 | Change |
|---|---:|---:|---:|---:|---:|---:|
| S | 354 | 382 | +28 | 161 | 164 | +3 |
| M | 395 | 406 | +11 | 186 | 198 | +12 |
| L | 426 | 435 | +9 | 233 | 219 | -14 |
| Mean | 391.67 | 407.67 | +16.00 | 193.33 | 193.67 | +0.33 |

Across the three sizes, the net gain of 48 chat answers came mainly
from `grounding` (+18), `thread` (+17) and `chat` (+15). Other skills
together lost two. On concepts, the three sizes gained one answer
in total. L lost 14, including eight in German and four in Polish.
On the 233 Ukrainian chat questions, S gained 16, M lost one and L
gained six. On the 240 new wordings the changes were +1, −6 and 0.
On the book test, fewer questions passed in both option orders at
every size (10 to 6, 9 to 8, 17 to 13 out of 270). Neither decoder
solved a full apply/reverse pair in both orders.

We used the existing final `vg1` checkpoints and trained one `vg2`
per size on the same ten-epoch C recipe with the full book pass and
chat, seed 0. All six runs had 29,784 text updates, 1,489 chat
updates and 434,965,908 targets. The input file, tokenizer, rotation
and book schedule hashes, normalized configs and logged steps, target
counts and learning rates matched within each size. The controls did
not save all packed token IDs. One seed cannot measure variation from
initialization. Smaller sizes inherit the decision without a separate
benchmark.

Training throughput changed by −3.3%, −12.1% and +8.9% on different
rentals. L used an RTX 3090 for vg1 and an RTX 3090 Ti for vg2.
These runs establish no speed advantage.

See the [full results](https://github.com/Nayjest/llm-training-corpus-nsm/blob/4bf6e502c1ada32ef09b3b46fab50290c414dc42/experiments/decoder033/RESULTS.md)
and [scored answers and reproduction steps](https://github.com/Nayjest/llm-training-corpus-nsm/tree/4bf6e502c1ada32ef09b3b46fab50290c414dc42/experiments/decoder033).
The [Vast.ai charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/4bf6e502c1ada32ef09b3b46fab50290c414dc42/experiments/decoder033/results/cost.json)
cover only the three new runs and their setup.

## Context and cache on 0.32.0

**Keep vg1 for all sizes.** It won 11 of 12 comparisons on the 977
greedy checks after chat. All four alternatives lost on average,
including on Ukrainian and on checks outside the new-wording subset.
One seed and one epoch leave the ranking after ten epochs open.

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins vs vg1 / 3 | Warm training targets/s vs vg1 |
|---|---:|---:|---:|---:|---:|---:|
| vg1 | 303 | 307 | 310 | 306.67 | — | — |
| GQA | 264 | 285 | 292 | 280.33 | 0 | +1.0% |
| Partial RoPE | 301 | 291 | 302 | 298.00 | 0 | +4.7% |
| Bigram | 268 | 282 | 313 | 287.67 | 1 | +2.4% |
| Shared KV | 279 | 285 | 282 | 282.00 | 0 | +0.4% |

The bigram model gained three checks and 8.5% throughput on L, but
lost 35 and 25 checks on S and M. On L it fixed 101 missed checks and
lost 98 that vg1 had passed. It lost 10 Ukrainian checks. Partial RoPE
trained faster at all sizes but lost 2, 16 and 8 checks. Its 11.0% gain on L
came from a single timing comparison. The middle 80% of 100-step
windows on L took 5.71–6.33 seconds for vg1 and 5.26–5.41 for partial
RoPE. One run cannot establish a repeatable speedup.

The separate book test exposed a strong preference for one letter.
The L control answered `B.` on 526 of 540 prompts. It passed 270 under
strict scoring but repeated the same letter on 266 of 270 questions
when we swapped the choices. It answered just two questions correctly
in both orders. Bigram L answered 15 in both orders. Across all runs,
no model solved a full apply/reverse pair in both orders, even allowing
answers in words.

We trained each size on one GPU with a fresh vg1 control, rotating
the order across sizes. All 15 runs used seed 0, the same six-language
0.32.0 tokenizer and corpus, and one text epoch at a peak LR of 0.001.
This predates [access rotation](../../training/README.md#access-rotation)
for datasets starting with 0.33.0.
A complete book pass added 95,182 packed rows, bringing the book share
to 58.0% of text targets. This concentrates book training into one
epoch. The ten-epoch LR boost was inactive. Each run trained on
86,403,814 text targets in 5,649 updates and 993,779 assistant targets
in 282 chat updates. Packed text, chat inputs and loss masks matched
an independent CPU replay. We measured non-padding targets per second
after the first 100 text updates and averaged the three percentage
changes relative to each size's control.

Grouped-query attention (GQA) halved the number of KV heads. Shared KV
reused keys and values across pairs of layers. Both used the savings
to widen the FFN.
The bigram lookup used a narrower FFN to pay for its table and projection.
Partial RoPE rotated 16 of 64 channels per head. Parameter counts stayed
within 0.05% of vg1. GQA and shared KV each halved the BF16 KV cache
at 512 tokens, from 4, 6 and 10 MiB to 2, 3 and 5 MiB for S, M and L.
This measures cached tensors for one request. We did not time inference.

We re-scored all 14,655 benchmark replies and 8,100 book replies.
[Results by size, language and skill](https://github.com/Nayjest/llm-training-corpus-nsm/blob/fffe018d1c883bbba8a3ed331264453b46942386/experiments/context_mix/RESULTS.md)
include gains and losses on individual checks and timing variation.
[Vast.ai charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/fffe018d1c883bbba8a3ed331264453b46942386/experiments/context_mix/results/cost.json)
totaled $0.601. Run `python -m experiments.context_mix.analyze --check`
in the [experiment archive](https://github.com/Nayjest/llm-training-corpus-nsm/tree/fffe018d1c883bbba8a3ed331264453b46942386/experiments/context_mix)
to verify the results offline.

## Depth, width and FFN choice on 0.31.1

**Keep vg1 for S, M and L. Test GEGLU first in a full comparison.**
GEGLU won on every M and L seed. It lost 8.67 checks on S on average
and 3.11 out of 233 Ukrainian checks across all sizes. Its training
throughput was essentially flat.

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins vs vg1 / 9 | Warm training targets/s vs vg1 |
|---|---:|---:|---:|---:|---:|---:|
| vg1 | 283.33 | 277.33 | 310.33 | 290.33 | — | — |
| Deeper | 259.00 | 286.67 | 300.33 | 282.00 | 4 | -14.4% |
| Wider | 280.00 | 304.33 | 296.00 | 293.44 | 5 | +3.7% |
| GEGLU | 274.67 | 285.00 | 324.33 | 294.67 | 7 | -0.4% |
| Squared ReLU | 282.00 | 294.00 | 301.67 | 292.56 | 6 | +1.7% |

Each size averages seeds 0–2 on 977 greedy checks after chat. All five
arms in a group ran on the same GPU in rotated order. Throughput counts
non-padding text targets after the first 100 steps. Each model stayed
within 0.05% of vg1's parameter count. The shape trials changed width
by one 64-channel head and adjusted depth and FFN width to fit. GEGLU
changed only the gate activation. Squared ReLU replaced the gated FFN
with two matrices and 1.5 times the intermediate width.

The wider model gained 27 checks on M but lost 14.33 on L. All four
alternatives won every M comparison. The fresh M control scored 13 checks
below its previous mean on this release. Across all sizes, repeating vg1
changed the score by 10.78 checks per run in absolute terms on average.
The repeated controls illustrate run-to-run variation.

Squared ReLU gained 2.22 checks per run but reduced validation accuracy by
1.38 percentage points. On the separate book test, GEGLU and squared ReLU
averaged 223.11 and 211.67 strict answers out of 540 versus 252.22 for vg1.
No model solved a whole apply/reverse pair in both orders under strict scoring.

All 45 runs used one text epoch at a peak LR of 0.001 and 134 chat updates.
Packed text, chat IDs and loss masks matched for each seed, including
the earlier 0.31.1 screen. This study predates the 0.32.0 data and
[full book pass](../../training/README.md#full-book-passes).
It used the sampled book mix and no ten-epoch LR boost.

We re-scored all 43,965 benchmark replies and 24,300 separate book replies.
[Results by seed, language and skill](https://github.com/Nayjest/llm-training-corpus-nsm/blob/ee97d9fa31a49adbc3bfe5e49f513e69566a3bc4/experiments/shape_ffn/RESULTS.md)
include the repeated controls and the book diagnostic. [Vast.ai charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/ee97d9fa31a49adbc3bfe5e49f513e69566a3bc4/experiments/shape_ffn/results/cost.json)
totaled $0.915. Run `python -m experiments.shape_ffn.analyze --check`
at the [archive revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/ee97d9fa31a49adbc3bfe5e49f513e69566a3bc4/experiments/shape_ffn)
to verify the scores, pairings and parameter counts.

## Decoder screen on 0.31.1

**Keep vg1 for S, M and L.** None of the three variants won a majority
of the nine matched comparisons. All three reduced training throughput.

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins vs vg1 / 9 | Warm training targets/s vs vg1 |
|---|---:|---:|---:|---:|---:|---:|
| vg1 | 273.00 | 290.33 | 312.00 | 291.78 | — | — |
| Differential | 272.67 | 291.33 | 312.00 | 292.00 | 3 | -18.2% |
| Hybrid linear | 256.33 | 280.67 | 307.00 | 281.33 | 3 | -4.3% |
| Two residual streams | 271.00 | 292.00 | 306.33 | 289.78 | 3 | -21.0% |

Each size averages seeds 0–2 on the 977 greedy checks after chat.
Each group ran all four models on one GPU in rotated order. The text
epoch used the production one-epoch schedule (peak LR 0.001), followed
by 134 chat updates. The ten-epoch boost was inactive. Throughput counts
non-padding text targets after the first 100 updates. A full schedule
could change the quality ranking.

Differential attention subtracts a second attention output. Hybrid linear
attention alternates decayed kernel attention and softmax. Two residual
streams mix two hidden states around attention and the FFN. Extra weights
come from narrowing the FFN. All models stay within 0.05% of vg1's count.

Differential gained two checks in total across nine runs. It gained 17
on S with seed 0, lost 18 on seed 1 and tied on seed 2. Across all sizes
it improved counting (9.11 vs 7.89 out of 30) but slipped on new wording
(76.11 vs 80.22 out of 240) and Ukrainian (72.44 vs 73.67 out of 233).
Two streams led on validation accuracy yet lost two greedy checks per run.
None of the challengers solved a complete book pair in both answer orders
under strict scoring. The control did so once across nine runs.

The CPU replay matched the packed text for all three seeds. Chat inputs
and loss masks matched within each seed. We re-scored all 35,172 benchmark
replies and 19,440 separate book replies. [Full results](https://github.com/Nayjest/llm-training-corpus-nsm/blob/f946d50703ed23eb1b981cdfd5d8ed30eb25ac8a/experiments/trio/RESULTS.md)
include every seed, language, skill and the book diagnostic. [Vast.ai charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/f946d50703ed23eb1b981cdfd5d8ed30eb25ac8a/experiments/trio/results/cost.json)
totaled $0.922, including two failed starts. Run
`python -m experiments.trio.analyze --check` at the
[archive revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/f946d50703ed23eb1b981cdfd5d8ed30eb25ac8a/experiments/trio)
to verify the scores and pairings.

## Earlier studies on 0.25.0 and 0.26.0

| Direction | Result | Decision |
|---|---|---|
| Architecture | Selective additive reuse of first-layer values (SAT) with higher LR led validation by 3.05 percentage points at 600 updates. The final greedy benchmark fell by 18.33 checks out of 977. | Keep scalar Value + Gated. |
| Optimizer | Raising LR to 0.0012 alone won all nine early comparisons on each release. After chat it won three of nine benchmark pairs and lost one check on average. The Muon hybrid cut throughput by 11.6% in the short test. | Keep AdamW at 0.001. |
| Reasoning | The four-language screen averaged 198.78, 196.00 and 192.44 of 925 with the original prefix, standard refinement and contrastive refinement. No model solved an entire held-out trio. | Drop this contrastive loss. |
| Training speed | On 0.26.0 the compiled decoder processed 34.2% more training tokens per second after warm-up, with +0.01 points validation accuracy. Including compilation, 600 updates took 29.3% longer. | Compile only long eligible runs. Inference is unchanged. |

## Full comparison on 0.26.0

The confirmation uses the frozen [977 checks](cases.json) and
[first-line grader](../../training/bench_v1.py) of benchmark v1.0.0.

Each size averages seeds 0–2. All 27 runs used the same six languages,
tokenizer, ten text epochs and 5% chat tail. L also had 96 instruction
updates. Inputs and assistant masks matched within each triple. Every arm
compiled the decoder. All 26,379 greedy answers were scored again from the
saved outputs. These runs predate the book mix, scheduled instructions and
0.27.0/0.28.0 releases.

| Recipe | S passed / 977 | M passed / 977 | L passed / 977 | Mean passed / 977 | Exact validation answers | Exact probe answers |
|---|---:|---:|---:|---:|---:|---:|
| Value + Gated, LR 0.001 | **380.00** | 385.00 | **415.67** | **393.56** | 86.70% | 85.44% |
| Value + Gated, LR 0.0012 | 369.67 | **393.00** | 415.00 | 392.56 | 86.70% | 85.52% |
| SAT, LR 0.0012 | 359.00 | 380.33 | 386.33 | 375.22 | **87.23%** | **86.76%** |

At equal higher LR, SAT lost 17.33 checks to scalar mixing. Against the
original recipe, its largest losses were grounding (5 of 66 fewer), unseen
wordings (4.78 of 240 fewer) and familiar wordings (2.89 of 80 fewer).
It gained 0.89 of 28 on belief and 0.56 of 12 on logic but lost 1 of 30
on counting. Small categories and three seeds limit these comparisons.

## Three challengers on 0.28.0

**Keep the scalar decoder across sizes.** Short convolutions beat the baseline
by 2.33 checks on average but lost 8 on L and reduced training throughput by 9.6%.
Per-head mixing lost 3.33 checks. Token-dependent mixing lost 6.22.

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins–ties–losses | Valid exact | Probe exact | Warm targets/s vs base | Wall time vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Value + Gated | 278.67 | 289.00 | 322.00 | 296.56 | reference | 67.13% | 69.58% | reference | reference |
| Per head | 274.00 | 295.33 | 310.33 | 293.22 | 3–1–5 | 67.60% | 69.72% | +0.9% | -0.5% |
| Per token and head | 274.00 | 285.00 | 312.00 | 290.33 | 4–0–5 | 67.86% | 70.05% | -1.1% | +2.6% |
| Dynamic QKV convolution | 292.67 | 290.00 | 314.00 | 298.89 | 4–1–4 | 68.76% | 70.91% | -9.6% | +17.9% |

Scores count checks passed after chat. Each size averages three seeds.
Wins, ties and losses compare each candidate with the baseline in the same
nine groups. Valid and probe measure exact answers averaged over six
languages. Warm speed counts non-padding text targets per second after the
first 100 updates. Wall time includes compilation, chat and evaluation,
excluding shared setup. Percentage changes average same-GPU ratios.

Each of the nine size and seed pairs ran all four decoders on one RTX 3090
or 3090 Ti in rotating order. All 36 runs used the six-language 0.28.0
release, the same tokenizer, the book mix, AdamW at 0.001, one text epoch
(2,673 updates) and 134 chat updates with scheduled instructions.
Within each seed, packed text, chat IDs and loss masks matched across all
sizes and variants. We re-scored all 35,172 saved greedy answers.

Each layer after the first learns one weight for mixing the current
values with those from the first layer. The first two candidates use separate
weights per head, either fixed across tokens or predicted for each token.
The [convolution](https://arxiv.org/abs/2606.03825) adds a causal four-token
filter to Q, K and V. All models fit the same parameter ceiling per size.

The runs predate decoder version tags. The baseline corresponds to
[`value_gated` v1 (`vg1`)](https://github.com/Nayjest/llm-training-corpus-nsm/pull/498).
The three challenger names identify experimental variants only.

The convolution gained 14 checks on S and 1 on M. The S differences were
0, −4 and +46. Across all sizes, excluding one seed at a time moved the
mean gain between −0.50 and +6.50. It lost one counting check out of 30
on average. This implementation uses four PyTorch shifts. The paper's
fused kernel was outside this comparison.

All three raised exact validation accuracy. None earned a switch after
one epoch. Only revisit convolutions if a faster kernel closes the speed
gap. Then compare a full training schedule against the same baseline on
all sizes before changing the default.

[Results by seed, skill and language](https://github.com/Nayjest/llm-training-corpus-nsm/blob/3c36f1da0be1d03fcfd0627721fdeb77548c12c6/experiments/arch028/RESULTS.md) and
[provider charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/3c36f1da0be1d03fcfd0627721fdeb77548c12c6/experiments/arch028/results/cost.json) cover all nine rentals
($1.019). Run `python -m experiments.arch028.analyze --check` at
[the archive revision](https://github.com/Nayjest/llm-training-corpus-nsm/blob/3c36f1da0be1d03fcfd0627721fdeb77548c12c6/experiments/arch028/README.md) to reproduce the tables.

## Compiled attention on 0.28.0

**Keep the scalar decoder and use SDPA's built-in causal flag.** This won
all 24 paired timing windows. The Triton convolution improved on four
PyTorch shifts but lost all 24 comparisons with the original scalar decoder.

| Size | Scalar targets/s | Shifts targets/s | Triton targets/s | Triton vs shifts | Triton vs scalar | Native causal targets/s | Native causal vs scalar |
|---|---:|---:|---:|---:|---:|---:|---:|
| S | 251,242 | 220,625 | 232,966 | +5.6% | -7.3% | 286,658 | +14.1% |
| M | 264,984 | 236,158 | 248,699 | +5.3% | -6.1% | 294,608 | +11.2% |
| L | 112,964 | 101,037 | 105,712 | +4.6% | -6.4% | 122,498 | +8.4% |
| Mean change | | | | +5.2% | -6.6% | | +11.2% |

Each size used one RTX 3090 and the same seed-zero text batches from the
screen. All four variants compiled. After 100 warm-up updates, each ran
eight windows of 48 updates in balanced order, including backward and
AdamW. Compare rates within each size. These repeated timings measure
training speed only. They do not establish chat quality or inference speed.

The first launch selected the old filter when compilation constructed a
causal mask. We discarded those timings. The repeat verified a Triton call
per layer in the compiled graph. [Full results](https://github.com/Nayjest/llm-training-corpus-nsm/blob/5920534512c0d38552d6457ab4fefb3d132b7622/experiments/qkv_fusion/RESULTS.md)
and [charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/5920534512c0d38552d6457ab4fefb3d132b7622/experiments/qkv_fusion/results/cost.json)
include only verified timings and the cost of both launches ($0.159). Run `python -m experiments.qkv_fusion.analyze --check`
at [the archive revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/5920534512c0d38552d6457ab4fefb3d132b7622/experiments/qkv_fusion) to verify the tables.

## Early learning rate on 0.28.0

**Use the initial LR boost alone in ten-epoch C training.** This was the
only change to improve all three sizes on seed 0. The evidence covers
one initialization per size. It does not establish a repeatable gain,
especially for Ukrainian, or a gain on the later 0.29.0 book mix.

| Training schedule | S / 977 | M / 977 | L / 977 | Mean / 977 | Mean change | Validation | Probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original vg1 | 356 | 376 | 405 | 379.00 | — | 86.41% | 85.00% |
| Early LR | **381** | **384** | **416** | **393.67** | **+14.67** | 86.83% | 85.76% |
| Value cap | 350 | 367 | 415 | 377.33 | −1.67 | 86.49% | 84.96% |
| Early LR + cap | 356 | 367 | 403 | 375.33 | −3.67 | 86.75% | 85.67% |

Scores count greedy checks after chat. Validation and probe are mean exact
answer accuracy. The three sizes carry equal weight. Early LR gained
1.50 percentage points on the full benchmark. Most gains came on unseen
wordings. Outside that category M lost ten checks.

| Early LR minus original | S | M | L |
|---|---:|---:|---:|
| New wordings / 240 | +15 | +18 | +4 |
| Other checks / 737 | +10 | −10 | +7 |
| Ukrainian / 233 | +13 | −14 | −16 |

Language and wording categories overlap. Look for replication across
seeds before treating the aggregate result as general.

All 12 runs used the same six-language data, book mix, BPE and vg1 weights
at initialization within size. The early schedule warmed up to 0.0012,
held it through epoch one and tapered to the usual 0.001 by epoch six. Chat used 0.0001
throughout. The cap lowered the maximum first-layer Value coefficient
to 0.5 by the end of epoch eight and held that bound through chat.

Each LR pair shared its exact state up to epoch five. Every model saw
26,724 text and 1,336 chat updates. This saved work during the comparison.
LR schedules ran on separate GPUs, so the results cannot show a speedup.
The audit matched packed inputs and assistant masks and replayed all
11,724 answers. This screen predates the separate book cognition v2 test.

[Results and reproduction](https://github.com/Nayjest/llm-training-corpus-nsm/blob/7e3327d14f9512536c5e89f47663f4763ab8e047/experiments/vg_schedule/RESULTS.md)
and [Vast.ai charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/7e3327d14f9512536c5e89f47663f4763ab8e047/experiments/vg_schedule/results/cost.json)
cover this launch ($1.48 after the last rental closed). Run `python -m experiments.vg_schedule.analyze --check`
at the linked revision to verify the tables.

## Evidence

- [Short studies and costs](https://github.com/Nayjest/llm-training-corpus-nsm/blob/271f1ee4d78244c491fb5e800401c0b0abffe38a/experiments/gated/results.md) cost $1.477 across five launches.
- [Complete tables by epoch, seed, skill and language](https://github.com/Nayjest/llm-training-corpus-nsm/blob/951f369ec0c990f29c41a388acbf55d97c54b52e/experiments/confirm_sat/RESULTS.md)
  and [the charge breakdown](https://github.com/Nayjest/llm-training-corpus-nsm/blob/951f369ec0c990f29c41a388acbf55d97c54b52e/experiments/confirm_sat/cost.json)
  cover the $4.949 confirmation, including a failed boot and one restart
  after a GPU stalled during chat. Only completed trials count toward quality.
- Run `python -m experiments.confirm_sat.analyze --check` at
  [the complete results revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/951f369ec0c990f29c41a388acbf55d97c54b52e/experiments/confirm_sat)
  to verify the pairings, parameter limits, scores and tables. The last L
  control finished after the speedup merged. [Launch code](https://github.com/Nayjest/llm-training-corpus-nsm/tree/49df8f8300780c62d17484001897789a4c6c1f8c/experiments/confirm_sat).
