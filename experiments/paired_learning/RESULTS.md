# E40–E45 · Matched-token results

**Keep the current trainer.** E45 led on validation pairs but gained
little on individual answers. No arm solved an entire eight-question
group on either probe. The release runs struggled to learn the
training questions themselves. This leaves transfer unresolved.

## Canonical prompts

Each run used 1,507,328 non-padding input positions and 65,536 answer tokens.
All six arms use a small answer-only decoder. E40 approximates shuffling
in the main trainer. E44 and E45 spent 16,384 of the answers on roles.
The twins column gives the percentage of direct rows with an opposite prompt in
the run and in the same batch. The control reorders the opening list.
Stable counts unchanged predictions, including unchanged errors.

| Arm | Twins, any / batch | Valid pairs /1,536 | Probe exact /3,072 | Pairs /1,536 | Both wrong /1,536 | All 8 /384 | Control pairs /1,536 | Stable /3,072 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E40 | 50.0% / 1.5% | 0 | 1536 | 0 | 0 | 0 | 0 | 3072 |
| E41 | 100.0% / 3.1% | 0 | 1536 | 0 | 0 | 0 | 0 | 3072 |
| E42 | 100.0% / 100.0% | 15 | 1535 | 13 | 14 | 0 | 17 | 2977 |
| E43 | 100.0% / 100.0% | 15 | 1536 | 12 | 12 | 0 | 4 | 2946 |
| E44 | 100.0% / 3.1% | 0 | 1536 | 0 | 0 | 0 | 0 | 3072 |
| E45 | 100.0% / 100.0% | 50 | 1541 | 58 | 53 | 0 | 48 | 2632 |

No seed reached 90% on either plot at steps 128, 256, 512, 768
or 1,024. The table gives best validation by plot, then final probe
counts over both plots, in seed order 11 / 29 / 47.

| Arm | Holder /512 | Position /512 | Probe exact /1,024 | Probe pairs /512 |
|---|---|---|---|---|
| E40 | 256 / 256 / 256 | 256 / 256 / 256 | 512 / 512 / 512 | 0 / 0 / 0 |
| E41 | 256 / 256 / 256 | 256 / 256 / 256 | 512 / 512 / 512 | 0 / 0 / 0 |
| E42 | 258 / 258 / 260 | 258 / 260 / 258 | 511 / 512 / 512 | 3 / 0 / 10 |
| E43 | 258 / 256 / 260 | 260 / 256 / 259 | 512 / 511 / 513 | 0 / 10 / 2 |
| E44 | 256 / 256 / 256 | 256 / 256 / 256 | 512 / 512 / 512 | 0 / 0 / 0 |
| E45 | 257 / 259 / 257 | 258 / 261 / 259 | 515 / 516 / 510 | 14 / 27 / 17 |

The validation tie between E40 and E41 selected full exposure. E43
tied E42, so E45 used paired batches and role practice without the
extra loss. E45 won on validation pairs. On probe its 58 jointly
correct pairs came with 53 jointly wrong pairs. A constant answer
already gets 1,536 individual answers right. E45 added five and
changed 440 answers when only the initial list order changed.
No arm solved a whole group. There are only 12 probe object pairs,
shared across templates and seeds. These counts are dependent.

Elapsed 300.9 s on NVIDIA RTX A2000 8GB Laptop GPU, peak allocated 95 MiB.

## Full English texts, datasets-v0.37.0

Each arm used the same 1,024 training records in 64 passes per seed.
Each run had 4,421,504 non-padding input positions, 559,232 padding
positions and 65,536 answers. Both arms include all twins each pass.
Entries give exact answers, jointly correct pairs and complete groups.
Extra uses full English versions of the canonical probe setups.

| Arm | Twins, any / batch | Train /3,072 /1,536 /384 | Valid /192 /96 /24 | Probe /192 /96 /24 | Extra /3,072 /1,536 /384 |
|---|---|---|---|---|---|
| E40 | 100.0% / 6.1% | 1536 / 0 / 0 | 96 / 0 / 0 | 96 / 0 / 0 | 1536 / 0 / 0 |
| E45 | 100.0% / 100.0% | 1708 / 207 / 13 | 100 / 7 / 1 | 95 / 5 / 0 | 1549 / 89 / 0 |

Role questions at step 256 in E45, by seed. The two tasks ask
which of the last two actions mentions the object or the target.
The final columns show direct answers at step 1,024.

| Seed | Train object /1,024 | Train target /1,024 | Valid object /64 | Valid target /64 | Train E45 exact /1,024 | Extra E45 exact /1,024 | Extra E40 pairs /512 | Extra E45 pairs /512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 512 | 592 | 32 | 32 | 519 | 511 | 0 | 2 |
| 29 | 512 | 554 | 32 | 34 | 511 | 512 | 0 | 2 |
| 47 | 513 | 648 | 32 | 30 | 678 | 526 | 0 | 85 |

Elapsed 91.2 s on NVIDIA RTX A2000 8GB Laptop GPU, peak allocated 176 MiB.

E45 got 95 of 192 published probe questions right against E40's 96.
On the larger set seed 47 supplied 85 of the 89 successful pairs.
The object role stayed within one answer of half even on train.
First establish reliable learning of that role in the training format
before testing transfer or spending more on pair losses.

A separate seed-11 replay (22.8 s) reproduced the canonical E43 weights
bit for bit and all full-text E45 logged losses and predictions. Paid cost $0.
