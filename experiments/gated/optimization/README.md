# Optimization probes for Value + Gated Attention

Eight automated tests pass. The historical curves use release 0.23.0.
The [new GPU results](../results.md) cover the first 600 updates. Only
the longer proposed schedules remain unmeasured. XS is for tests only.

## Observations from the archived study

[The curve reader](curves.py) reads [the control summary](../../fast_study/results/summary.json)
and [the Value summary](../../fast_study/results/value_summary.json). It reports
all 54 full curves for Qwen3, Packed, Value, Depth, Decay and Gated, with three
seeds per size and arm. The historical Decay arm changes value mixing. It
does not measure an earlier learning rate decay.

Mean held-out exact chat accuracy (%) for Gated. Epochs 1–9 and 10t use text
updates only. 10c includes the separate chat phase. The last column compares
10c with Packed on matched seeds in percentage points.

| Size | E1 | E5 | E7 | E8 | E9 | 10t | 10c | 10c − Packed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 45.58 | 65.30 | 67.25 | 67.76 | 71.33 | 73.78 | 73.99 | +1.22 |
| M | 51.00 | 68.18 | 69.72 | 69.79 | 72.86 | 75.60 | 75.85 | −0.40 |
| L | 55.40 | 70.83 | 72.90 | 73.41 | 77.05 | 79.31 | 79.23 | +1.16 |

The original run decays over the last 20% of text updates. The mean gain
from E8 to 10t was 6.02, 5.81 and 5.89 points respectively. Chat then
changed accuracy by +0.21, +0.25 and −0.07 points. M led Packed by 6.55
points at E1 and finished 0.40 points behind it. These observations motivate
an earlier decay experiment. They give no final score for a shorter schedule.

### First observed time to threshold

The 60% threshold follows the [earlier study](../../fast_study/results.md).
70% and 75% are additional descriptive cutoffs. Entries are cumulative
training minutes at the first qualifying checkpoint for each seed, then
averaged across hits. The second column lists Gated stages in seed order.
Every numeric cell below has 3/3 hits. A dash means 0/3.

| Size | Gated stages at 70% | Gated ≥60% | Packed ≥60% | Gated ≥70% | Packed ≥70% | Gated ≥75% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S | 10t / 9 / 9 | 5.33 | 7.47 | 16.81 | 16.45 | — |
| M | 9 / 6 / 7 | 4.56 | 8.09 | 16.76 | 23.01 | 22.77 |
| L | 5 / 4 / 5 | 9.85 | 10.09 | 22.38 | 25.50 | 44.32 |

* Control curves carry cumulative seconds. The Value summary stores endpoints.
  For each Value run, the reader joins its archived `metrics.json` by source,
  size, seed and arm, checks the scores and totals, then sums recorded training
  windows through each packed epoch boundary. It adds chat seconds only for 10c.
  Controls have no separate 10t observation. Evaluation, text packing and
  checkpoint transfers are outside the timed windows. Chat includes preparation.
* No interpolation, epoch-time prorating or projection. A first hit can be
  transient. For example, M seed 1 crossed 70% at E6 and fell below at E7.
  Missing timing stays unknown even if a later checkpoint has timing.
* Hosts differed. L Gated reached 70% at 22.62, 27.04 and 17.48 minutes.
  Cross-job differences cannot establish a speedup. XS has timing-only data
  for other arms and no full Gated curve.

## Four experiment families

[probes(t)](schedules.py) makes independent copies of the ten-epoch C recipe.
Use the same initialization, batches, masks, clipping and validation set per
size and seed. Compare each change against `control` independently.

| Family | Keys | Change from control | Short check |
| --- | --- | --- | --- |
| Shorter horizon | `short7`, `short8` | 7 or 8 epochs with decay fractions 2/7 or 2/8, preserving two nominal decay epochs | Fork the identical AdamW prefix before the first LR difference and replay the new tail. |
| LR or decay | `higher_lr`, `earlier_decay` | Raise peak LR from 0.001 to 0.0012 alone, or keep 0.001 and start decay at 70% instead of 80% of steps | Compare the higher LR during warmup and hold. Fork the earlier decay just before 70%. |
| EMA | `ema` | Average FP32 parameters from the first completed step with decay 0.99 | Score raw and averaged weights on the same held-out inputs. |
| Selective Muon | `muon` | Change only the packed attention and FFN matrices to PyTorch Muon | Compare a matched prefix, including optimizer time. Check loss, clipping and throughput. |

Use `case = probes(cfg["train"])[key]`, then `total = case.total_steps(epoch_steps)`
with the actual per-epoch packed step counts. The schedule uses the trainer's
integer rounding. With 1,550 steps per epoch, the short tails begin at step
7,750 of 10,850 and 9,300 of 12,400. A 600-step prefix of the original recipe
cannot distinguish these tails. When reusing a prefix, restore the model,
optimizer, RNG and data position together, then compute the new horizon.
For final comparisons evaluate before and after the same chat protocol,
record the actual chat budget and keep any refinement identical.

### Trainer interface

```python
from experiments.gated.optimization import EMA, optimizer_of, probes, set_lr

case = probes(cfg["train"])[key]
opt = optimizer_of(model, case.train, case.variant)
avg = EMA(model, case.ema_decay) if case.ema_decay is not None else None
total = case.total_steps(epoch_steps)

# Inside the training loop, with a zero-based step and the trainer's loss.
set_lr(opt, step, total, case.train)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), case.train["clip"])
opt.step()
opt.zero_grad(set_to_none=True)
if avg is not None:
    avg.update(model)
```

* `optimizer_of(model, t, "adamw")` delegates to `training.train.optimizer_of`.
  The default is AdamW. The `"muon"` variant exposes ordinary PyTorch
  `param_groups`, `zero_grad`, `step`, `state_dict` and `load_state_dict`.
  Restore a hybrid checkpoint into the same variant and parameter layout.
  Save the step, schedule and optional `avg.state_dict()` alongside model
  and optimizer state. Restore EMA with `avg.load_state_dict(...)`.
* Muon covers the packed linear weights `qkv`, `out`, `gate_up` and `down`
  with momentum 0.95 and Nesterov. The tied embedding/readout is optimized
  once. It and the small per-head gate matrices keep AdamW with weight decay.
  Norms, Q/K gains and mixing scalars keep AdamW without decay.
* All groups receive the scheduled base LR. Installed PyTorch 2.13.0 applies
  `adjust_lr_fn="match_rms_adamw"` internally to the Muon direction, multiplying
  the base LR by `0.2 * sqrt(max(rows, cols))` per matrix. Decoupled decay
  uses the base LR. Avoid a second multiplier. This matches the intended RMS
  convention without guaranteeing equal realized updates.
* Evaluate EMA inside `with avg.average_parameters(model):` using the usual
  evaluation mode and no gradients. The context restores live weights even
  after an exception. EMA adds one FP32 parameter copy and a temporary live
  copy during evaluation. Sampling once per window with decay `0.99 ** width`
  approximates per-step EMA. Include averaging overhead in end-to-end decisions.

## Reproduce the CPU checks

PowerShell commands from this worktree use the installed Python and PyTorch.

```powershell
$root = 'C:/CODE/nsm-vg-main-01a2b94b'
Set-Location -LiteralPath $root
$dir = "$root/experiments/gated/optimization"
$python = (Get-Command python).Source
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = '.'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $python -B "$dir/curves.py" --thresholds 60 70 75
& $python -B "$dir/test_optimization.py" -v
& $python -B "$dir/smoke.py"
```

Verified on CPU with torch 2.13.0+cu130. All eight tests passed, including
bitwise agreement with independent native optimizer updates and bitwise
continuation of model, optimizer and EMA after an in-memory checkpoint.
The smoke check exercised all seven cases for three synthetic updates each
at selected schedule positions on a two-block, width-32 decoder. All losses
and EMA outputs were finite. A separate two-batch call through the shared
`screen.window` processed 28 targets with all three Muon/AdamW groups at
0.001 after warmup. These checks cover compatibility only.

## Decision rule

Advance a probe to a matched longer comparison only if it stays finite and
improves early held-out accuracy or answer bits per character without a
clear regression in the other metric, or reaches the same threshold faster
on the same device. Measure short schedules through their own decay. For a
default change, require repeated paired runs on 0.25.0, equal weighting of
S/M/L and per-size reporting. Require improved final exact chat and lower
measured time to the same fixed threshold, with no mean per-size regression
in exact chat, Core or All. Report misses separately and withhold a decision
for incomplete pairs. XS is a compatibility check only. These prefixes cannot establish final accuracy.
