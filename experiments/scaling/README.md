# Scaling study, round 1: epochs, size, fresh stories and weight decay

Round 1 of [docs/proposals/scaling.md](../../docs/proposals/scaling.md)
(§8). It measures how the chat bench grows with epochs at S, M and L,
whether fresh stories or a stronger weight decay pay at 40 epochs, and
what a step costs at each size and batch. The decoder is `vg2`, on
datasets 0.35.0, with the bench v6.0.0 (2,098 checks) asked in the chat
template on each machine. The rules R1–R4 were fixed before the runs.

The law that came after it (F57, §1 of the proposal) predicts every cell
of this round from its S run at 10 epochs within 0.6 points of valid
answers: `python -m training.law --show 0.35.0`.

```sh
python -m experiments.scaling.analyze      # the tables of results.md, from training/runs/ and training/timing/
```

- Runs: the 21 folders `training/runs/2026-12-31_qwen3-{s,m,l}-c-scale*`
  and `2026-12-31_qwen3-s-c-e10-…_s0`, named before the configs lost
  the `qwen3-` prefix. Their configs are now
  `training/configs/experiments/scaling/*-c-scale*.toml`; the launches are
  `training/cloud-scaling.yml` and `training/cloud-scaling-pool.yml`.
- Timing: [`training/timing/results/timing.json`](../../training/timing/results/timing.json).
  This is the paired timing on one RTX 3090, 8 of its 9 cells; the ninth
  hit torch's recompile limit, fixed since in `training/timing.py`.
- Results: [results.md](results.md).
- Cost: 34.2 machine-hours on RTX 3090s, **$6.80** at the rental prices
  (the launcher counts $5.02, without the hours no watch saw). That
  includes two smoke launches at $0.24.

What it found, by the rules:

- **R1, the budget of a size.** No doubling of epochs passes. Each
  doubling adds 18–33 of 2,098 checks: S +21.0 and +18.3, M +27.5,
  L +33.0, a mean of 25 (1.2%). That is below the 1.5% price and short of
  2 SE with 2–3 seeds. Valid answers before the chat phase rise 3.1–4.8
  points with each doubling at every size: longer runs learn the corpus's
  own questions much more than the bench.
- **R2, the size for a time.** At equal minutes on one machine, the
  larger model wins. L at 10 epochs (58 minutes, 932) beats M at 20
  (62 minutes, 896.5) and S at 40 (77 minutes, 895.0). A doubling of size
  adds 38–44 checks and costs 1.6–1.75 times the time; a doubling of
  epochs adds 25 and costs twice.
- **R3, fresh stories.** Ten epochs of a pool of four times the stories
  (126,345 steps) score 885.0 against 895.1 for the release at those
  steps (−10.1, SE 21.0). Read the release again.
- **R4, weight decay 0.3 at 40 epochs.** 907.5 against 895.0 (+12.5,
  SE 21.0). Keep 0.1.
- **The method check.** `qwen3-s-c-e10` and the periodic S at 10 epochs,
  seed 0 each, read the same data: rotation, books, contrast windows,
  records, steps and chat steps. Their bench differs by 11 checks (846
  against 835), about half the spread between seeds.
- **The decay's gain (E1 of the proposal) holds here too.** It adds
  8.6–10.6 points of valid answers at every size and budget on the
  release, and 12.5 with weight decay 0.3.
- **Batch.** Four times the batch adds 9–14% to the tokens a second:
  S 451k → 507k, M 290k → 322k; L adds 6% at twice the batch.
