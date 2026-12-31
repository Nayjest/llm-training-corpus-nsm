# Scaling study, round 1: results

Bench v6.0.0 in the chat template, 2098 checks. σ = 21.0 checks (1.00%), pooled over 11 degrees of freedom (floor 1.0%).

| size | arm | epochs | seeds | bench | sd | valid before chat | chat valid | steps | train min |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S | fresh pool | 40 | 2 | 885.0 | 22.6 | 76.40 | 79.39 | 126345 | 103 |
| S | recipe | 10 | 1 | 846.0 | nan | 69.91 | 73.81 | 33411 | 24 |
| S | release | 10 | 3 | 855.7 | 18.1 | 70.16 | 74.29 | 33399 | 25 |
| S | release | 20 | 3 | 876.7 | 16.8 | 73.71 | 77.16 | 64244 | 50 |
| S | release | 40 | 2 | 895.0 | 4.2 | 76.82 | 79.70 | 125918 | 92 |
| S | wd 0.3 | 40 | 2 | 907.5 | 3.5 | 75.46 | 77.60 | 125918 | 81 |
| M | release | 10 | 2 | 869.0 | 25.5 | 74.06 | 78.21 | 33398 | 38 |
| M | release | 20 | 2 | 896.5 | 31.8 | 78.23 | 81.70 | 64248 | 90 |
| L | release | 10 | 2 | 932.0 | 1.4 | 77.84 | 82.01 | 33398 | 65 |
| L | release | 20 | 2 | 965.0 | 1.4 | 82.61 | 86.25 | 64248 | 152 |

## R1: the budget of a size

A doubling is worth its time when it gains at least 1.5% of the checks (31) and at least 2 SE.

| size | doubling | gain | SE | needed | verdict |
|---|---|---:|---:|---:|---|
| S | 10 → 20 | +21.0 | 17.1 | 34.3 | not worth it |
| S | 20 → 40 | +18.3 | 19.2 | 38.3 | not worth it |
| M | 10 → 20 | +27.5 | 21.0 | 42.0 | not worth it |
| L | 10 → 20 | +33.0 | 21.0 | 42.0 | not worth it |

## R2: the bench against minutes on one machine

Minutes are the runs' steps (main and chat phase) at the timing machine's steps a second, batch 32.

| size | epochs | minutes | bench |
|---|---:|---:|---:|
| S | 10 | 21 | 855.7 |
| M | 10 | 33 | 869.0 |
| S | 20 | 40 | 876.7 |
| L | 10 | 58 | 932.0 |
| M | 20 | 62 | 896.5 |
| S | 40 | 77 | 895.0 |
| L | 20 | 109 | 965.0 |

## R3: fresh stories

The pool arm at 126345 steps: 885.0 against 895.1 for the release at those steps: -10.1 (SE 21.0); valid -0.42 against 40 epochs. Read the release again.

## R4: weight decay 0.3 at 40 epochs

907.5 against 895.0: +12.5 (SE 21.0). Keep 0.1.

## Method check

- access_rotation: same
- books: same
- contrast: same
- train_records: same
- train_tokens: same
- steps 33411 / 33411, chat steps 1671 / 1671
