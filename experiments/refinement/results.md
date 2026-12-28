# Paired continuation results

All numbers are mean counts over three seeds unless the seeds are shown individually.
Each column uses the same initial weights within a seed.

## Correct chat replies out of 925

| Size / data | Original | Replay | Fresh |
|---|---:|---:|---:|
| S / 0.18.0 | 347.3 | 340.3 | 348.0 |
| M / 0.18.0 | 363.7 | 364.7 | 359.0 |
| L / 0.24.0 | 397.7 | 392.0 | 390.0 |

## Differences in correct replies

Each cell lists seed 0, 1 and 2. Compare replay with the original to isolate
the extra training phase, then compare fresh with replay to isolate insertion.

| Size / data | Replay − original | Fresh − replay | Fresh − original |
|---|---|---|---|
| S / 0.18.0 | -1, -3, -17 | +12, +3, +8 | +11, +0, -9 |
| M / 0.18.0 | +3, +1, -1 | -10, -4, -3 | -7, -3, -4 |
| L / 0.24.0 | -16, -4, +3 | +2, -6, -2 | -14, -10, +1 |

## Where the score changes

The 495 core questions exclude wording, grounding and thread probes.
The Ukrainian column spans all skills and overlaps the other columns.

| Size / data | Arm | Core / 495 | New wording / 240 | Grounding / 66 | Ukrainian / 228 | Ended / 925 |
|---|---|---:|---:|---:|---:|---:|
| S / 0.18.0 | base | 215.0 | 69.3 | 18.0 | 91.7 | 924.3 |
| S / 0.18.0 | replay | 211.0 | 69.0 | 15.7 | 86.7 | 924.0 |
| S / 0.18.0 | fresh | 220.3 | 68.0 | 15.3 | 88.7 | 924.0 |
| M / 0.18.0 | base | 231.0 | 69.0 | 17.3 | 94.7 | 924.0 |
| M / 0.18.0 | replay | 231.3 | 70.7 | 16.7 | 94.0 | 923.0 |
| M / 0.18.0 | fresh | 232.0 | 66.3 | 16.3 | 94.3 | 923.7 |
| L / 0.24.0 | base | 243.7 | 86.3 | 20.3 | 96.7 | 924.3 |
| L / 0.24.0 | replay | 240.0 | 87.3 | 18.3 | 96.3 | 925.0 |
| L / 0.24.0 | fresh | 238.0 | 85.0 | 21.3 | 98.0 | 924.7 |

## Instruction checks outside the benchmark

The first four scores are out of 384. Given means the target name appears in the
request. Fact asks who performed an action. Both counts the scenes where changing
the question about the same facts produced both correct names without options.

| Size / data | Arm | Given name | Given letter | Fact name | Fact letter | Both / 96 |
|---|---|---:|---:|---:|---:|---:|
| S / 0.18.0 | base | 129.7 | 13.0 | 119.7 | 0.0 | 2.3 |
| S / 0.18.0 | replay | 124.7 | 13.0 | 119.0 | 0.0 | 1.3 |
| S / 0.18.0 | fresh | 249.3 | 65.0 | 149.0 | 56.0 | 2.3 |
| M / 0.18.0 | base | 132.0 | 0.7 | 104.0 | 5.7 | 1.3 |
| M / 0.18.0 | replay | 137.0 | 1.0 | 104.3 | 2.0 | 1.0 |
| M / 0.18.0 | fresh | 300.7 | 41.3 | 120.3 | 68.0 | 2.0 |
| L / 0.24.0 | base | 59.7 | 107.3 | 59.0 | 125.3 | 1.3 |
| L / 0.24.0 | replay | 62.3 | 110.7 | 62.0 | 127.3 | 1.3 |
| L / 0.24.0 | fresh | 308.0 | 127.0 | 119.7 | 176.0 | 1.7 |

## Ability to answer both questions without options

Each row pools the three seeds. In each scene the two questions
have different correct answers. Unchanged counts identical normalized responses.

| Size / data | Arm | Scenes | Both correct | Unchanged |
|---|---|---:|---:|---:|
| S / 0.18.0 | base | 288 | 7 | 232 |
| S / 0.18.0 | replay | 288 | 4 | 220 |
| S / 0.18.0 | fresh | 288 | 7 | 269 |
| M / 0.18.0 | base | 288 | 4 | 179 |
| M / 0.18.0 | replay | 288 | 3 | 178 |
| M / 0.18.0 | fresh | 288 | 6 | 249 |
| L / 0.24.0 | base | 288 | 4 | 205 |
| L / 0.24.0 | replay | 288 | 4 | 202 |
| L / 0.24.0 | fresh | 288 | 5 | 250 |

## Exploratory lower learning rate, seed 0 only

| Size / data | Base | Replay | Fresh | Lower replay | Lower fresh |
|---|---:|---:|---:|---:|---:|
| S / 0.18.0 | 348 | 347 | 359 | 355 | 347 |
| M / 0.18.0 | 360 | 363 | 353 | 360 | 360 |
| L / 0.24.0 | 404 | 388 | 390 | 397 | 395 |
