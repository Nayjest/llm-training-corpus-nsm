# Paired answer results

Held-out probe at the last update, in seed order 0, 1, 2. Each seed has 512 groups.
Exact counts individual replies including EOS. Changed and stable require both sides.
All four requires both sides of both questions. Ranked compares Yes and No on the
changed question and requires both choices correct. All but ranked require EOS.
Each percentage is the mean across seeds.

| Arm | Exact /2048 | Exact % | Changed /512 | Stable /512 | All four /512 | Ranked /512 |
|---|---|---:|---|---|---|---|
| base | 1012, 1024, 1036 | 50.00 | 0, 1, 0 | 250, 255, 262 | 0, 0, 0 | 0, 1, 0 |
| rank | 1012, 1039, 1036 | 50.24 | 0, 16, 0 | 250, 249, 262 | 0, 5, 0 | 0, 16, 0 |
| stable | 1012, 1025, 1036 | 50.02 | 0, 2, 0 | 250, 255, 262 | 0, 0, 0 | 0, 2, 0 |
| weighted | 1012, 1044, 1036 | 50.33 | 0, 27, 0 | 250, 239, 262 | 0, 4, 0 | 0, 27, 0 |
| joint | 1012, 1051, 1036 | 50.44 | 0, 30, 0 | 250, 237, 262 | 0, 6, 0 | 0, 30, 0 |
| shuffled | 1012, 1012, 1036 | 49.80 | 0, 0, 0 | 250, 250, 262 | 0, 0, 0 | 0, 0, 0 |
| question | 1012, 1036, 1036 | 50.20 | 0, 0, 0 | 250, 262, 262 | 0, 0, 0 | 0, 0, 0 |
| state | 2048, 2048, 2048 | 100.00 | 512, 512, 512 | 512, 512, 512 | 512, 512, 512 | 512, 512, 512 |
| control | 2048, 2048, 2048 | 100.00 | 512, 512, 512 | 512, 512, 512 | 512, 512, 512 | 512, 512, 512 |
| predict | 1114, 998, 1185 | 53.66 | 55, 0, 58 | 248, 243, 275 | 3, 0, 2 | 55, 0, 58 |
| unrelated | 1012, 1036, 1036 | 50.20 | 0, 15, 0 | 250, 247, 262 | 0, 5, 0 | 0, 15, 0 |

Correct intermediate status out of 2,048 prompts per seed

| Target | 0 | 1 | 2 |
|---|---:|---:|---:|
| predict | 1114 | 998 | 1185 |
| unrelated | 998 | 944 | 1050 |

## Validation during training

Best all-four count on the 512 validation groups and the first measured step
at or above 90%. A dash means the arm never reached that level at a checkpoint.
Scores were logged every 96 steps. Checkpoints were not selected on probe.

| Arm | Best /512 | Steps to 90% | Seeds reaching 90% |
|---|---|---|---:|
| base | 0, 0, 1 | –, –, – | 0 |
| rank | 0, 12, 0 | –, –, – | 0 |
| stable | 0, 0, 0 | –, –, – | 0 |
| weighted | 0, 5, 0 | –, –, – | 0 |
| joint | 0, 11, 0 | –, –, – | 0 |
| shuffled | 0, 0, 0 | –, –, – | 0 |
| question | 11, 0, 0 | –, –, – | 0 |
| state | 512, 512, 512 | 192, 192, 192 | 3 |
| control | 512, 512, 512 | 192, 192, 192 | 3 |
| predict | 9, 11, 3 | –, –, – | 0 |
| unrelated | 0, 8, 0 | –, –, – | 0 |

## State after each narrated step

GPU runs. Each seed uses the original 512 probe groups. Steps to 90% use
all four correct answers on validation. A dash means the target was missed.

| Arm | Exact /2048 | Changed /512 | Stable /512 | All four /512 | Best valid /512 | Steps to 90% |
|---|---|---|---|---|---|---|
| base | 1012, 1034, 1036 | 0, 11, 0 | 250, 253, 262 | 0, 3, 0 | 0, 8, 0 | –, –, – |
| ledger | 1012, 1033, 1036 | 0, 0, 0 | 250, 260, 262 | 0, 0, 0 | 0, 0, 0 | –, –, – |
| shuffled | 1012, 1035, 1036 | 0, 0, 0 | 250, 262, 262 | 0, 0, 0 | 0, 0, 0 | –, –, – |

## Free places after an edit

Each seed has the same probe pairs. The first three scores use the pairs
with a different final count. The fourth uses the old unchanged count controls.
The validation threshold is 90% of the changing count pairs correct on both sides.

Always answering zero scores 326/1050 individual answers and 0/525 complete changing pairs on the probe.

| Arm | Each count /1050 | Both /525 | Original four /525 | Stable pairs /174 | Best valid /510 | Steps to 90% | Records | Targets |
|---|---|---|---|---|---|---|---|---|
| repeat | 326, 326, 326 | 0, 0, 0 | 0, 0, 0 | 73, 73, 73 | 0, 1, 0 | –, –, – | 8282, 8324, 8258 | 862600, 867835, 857556 |
| added | 326, 326, 326 | 0, 0, 0 | 0, 0, 0 | 73, 73, 73 | 2, 0, 0 | –, –, – | 8282, 8324, 8258 | 859390, 864537, 854396 |
| shuffled | 326, 326, 326 | 0, 0, 0 | 0, 0, 0 | 73, 73, 73 | 0, 0, 0 | –, –, – | 8282, 8324, 8258 | 859390, 864537, 854396 |

## Cancellations

Exact includes the answer token and EOS. Whole requires every answer
in the pair or quartet. Steps to 90% use whole validation groups.
A dash means no checkpoint reached the target. Each column lists seeds 0, 1, 2.

| Screen | Arm | Task | Exact | Whole | Best valid (whole) | Steps to 90% |
|---|---|---|---|---|---|---|
| change | old | one | 512, 512, 512 / 1024 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| change | old | two | 1024, 1024, 1014 / 2048 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| change | old | long | 326, 326, 326 / 1050 | 0, 0, 0 / 525 | 0, 0, 4 | –, –, – |
| change | old | original | 1043, 1043, 1057 / 2100 | 0, 0, 0 / 525 | 6, 0, 6 | –, –, – |
| change | new | one | 1024, 1018, 1024 / 1024 | 512, 506, 512 / 512 | 512, 512, 512 | 384, 384, 384 |
| change | new | two | 1016, 1000, 1016 / 2048 | 0, 0, 1 / 512 | 0, 0, 0 | –, –, – |
| change | new | long | 326, 327, 323 / 1050 | 0, 3, 0 / 525 | 4, 8, 3 | –, –, – |
| change | new | original | 1043, 1030, 1057 / 2100 | 0, 0, 0 / 525 | 0, 0, 3 | –, –, – |
| change | shuffled | one | 512, 512, 512 / 1024 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| change | shuffled | two | 1024, 1024, 1024 / 2048 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| change | shuffled | long | 326, 326, 326 / 1050 | 0, 0, 0 / 525 | 0, 0, 1 | –, –, – |
| change | shuffled | original | 1043, 1043, 1057 / 2100 | 0, 0, 0 / 525 | 1, 0, 4 | –, –, – |
| bind | plain | roles | 1026, 1020, 1021 / 2048 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| bind | split | roles | 1023, 1014, 1021 / 2048 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| bind | random | roles | 1024, 1024, 1024 / 2048 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| bind | local | roles | 1058, 1839, 1857 / 2048 | 0, 328, 371 / 512 | 0, 352, 412 | –, –, – |
| bind | local_random | roles | 1024, 1024, 1024 / 2048 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| bind | same_vocab | roles | 1877, 1855, 1835 / 2048 | 397, 365, 361 / 512 | 404, 423, 375 | –, –, – |
| bind | same_vocab_random | roles | 1024, 1024, 1024 / 2048 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |
| release | direct | one | 1024, 1024, 1024 / 1024 | 512, 512, 512 / 512 | 512, 512, 512 | 192, 384, 384 |
| release | shuffled | one | 512, 512, 512 / 1024 | 0, 0, 0 / 512 | 0, 0, 0 | –, –, – |

## One chat pass on S

All runs start from the same S checkpoint trained on 0.38.0. The release probe is
a subset of the short probe. Exact includes the digit, period and turn terminator.
Steps to 90% use both answers correct on the short validation pairs.

| Seed | Arm | Steps | Best valid /576 | Steps to 90% | Short exact /1152 | Short pairs /576 | Release pairs /102 | Long exact /1152 | Long pairs /576 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | base | 0 | – | – | 0 | 0 | 0 | 0 | 0 |
| 0 | direct | 77 | 576 | 48 | 1152 | 576 | 102 | 167 | 6 |
| 0 | shuffled | 77 | 0 | – | 576 | 0 | 0 | 318 | 0 |
| 1 | base | 0 | – | – | 0 | 0 | 0 | 0 | 0 |
| 1 | direct | 77 | 576 | 48 | 1152 | 576 | 102 | 235 | 4 |
| 1 | shuffled | 77 | 0 | – | 576 | 0 | 0 | 318 | 0 |
| 2 | base | 0 | – | – | 0 | 0 | 0 | 0 | 0 |
| 2 | direct | 76 | 569 | 48 | 1151 | 575 | 102 | 184 | 3 |
| 2 | shuffled | 76 | 0 | – | 576 | 0 | 0 | 318 | 0 |
