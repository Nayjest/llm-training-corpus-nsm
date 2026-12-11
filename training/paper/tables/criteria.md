# Success criteria

The criteria of the pre-registration (paper section 2), judged per run.

| model | seed | 1. learns (bpc ≤ ½ gzip, ≤ 1.1 × train) | 2. words train shows (≥ 99%) | 3. valid answers (≥ 80%, > majority) | 4. carries over (bench > majority; probe ≥ valid − 10) |
|---|---:|---|---|---|---|
| qwen3-4xs | 0 | pass: worst 0.23 of ½ gzip, 1.03 × train | **fail**: 97.5% at worst; reading in samples.md | **fail**: 66.5% | **fail**: bench 81/220, probe 48.1% |
| qwen3-3xs | 0 | pass: worst 0.17 of ½ gzip, 1.04 × train | pass: 100.0% at worst; reading in samples.md | **fail**: 76.5% | **fail**: bench 95/220, probe 54.5% |
| qwen3-2xs | 0 | pass: worst 0.15 of ½ gzip, 1.07 × train | pass: 100.0% at worst; reading in samples.md | pass: 81.0% | **fail**: bench 97/220, probe 57.9% |
| qwen3-2xs | 1 | pass: worst 0.15 of ½ gzip, 1.07 × train | pass: 100.0% at worst; reading in samples.md | pass: 81.2% | **fail**: bench 92/220, probe 58.7% |
| qwen3-2xs | 2 | pass: worst 0.15 of ½ gzip, 1.08 × train | pass: 100.0% at worst; reading in samples.md | pass: 81.0% | **fail**: bench 91/220, probe 58.5% |
| qwen3-xs | 0 | **fail**: worst 0.14 of ½ gzip, 1.13 × train | pass: 100.0% at worst; reading in samples.md | pass: 83.3% | **fail**: bench 99/220, probe 60.3% |
| qwen3-xs | 1 | **fail**: worst 0.14 of ½ gzip, 1.12 × train | pass: 100.0% at worst; reading in samples.md | pass: 83.8% | **fail**: bench 102/220, probe 61.1% |
| qwen3-xs | 2 | **fail**: worst 0.14 of ½ gzip, 1.13 × train | pass: 100.0% at worst; reading in samples.md | pass: 84.9% | **fail**: bench 112/220, probe 62.9% |
| qwen3-s | 0 | **fail**: worst 0.14 of ½ gzip, 1.17 × train | pass: 100.0% at worst; reading in samples.md | pass: 85.9% | **fail**: bench 100/220, probe 61.2% |
| qwen3-s | 1 | **fail**: worst 0.14 of ½ gzip, 1.16 × train | pass: 100.0% at worst; reading in samples.md | pass: 87.2% | **fail**: bench 109/220, probe 64.0% |
| qwen3-s | 2 | **fail**: worst 0.14 of ½ gzip, 1.17 × train | pass: 100.0% at worst; reading in samples.md | pass: 85.7% | **fail**: bench 115/220, probe 61.4% |
| qwen3-s-nonames | 0 | **fail**: worst 0.13 of ½ gzip, 1.15 × train | pass: 100.0% at worst; reading in samples.md | pass: 86.1% | **fail**: bench 127/220, probe 63.2% |
| qwen3-m | 0 | **fail**: worst 0.13 of ½ gzip, 1.21 × train | pass: 100.0% at worst; reading in samples.md | pass: 88.9% | **fail**: bench 110/220, probe 66.3% |
| qwen3-m | 1 | **fail**: worst 0.13 of ½ gzip, 1.22 × train | pass: 100.0% at worst; reading in samples.md | pass: 87.3% | **fail**: bench 110/220, probe 63.5% |
| qwen3-m | 2 | **fail**: worst 0.13 of ½ gzip, 1.20 × train | pass: 100.0% at worst; reading in samples.md | pass: 88.3% | **fail**: bench 106/220, probe 65.5% |
