# Success criteria

The criteria of the pre-registration (paper section 2), judged per run.

| model | seed | 1. learns (bpc ≤ ½ gzip, ≤ 1.1 × train) | 2. words train shows (≥ 99%) | 3. valid answers (≥ 80%, > majority) | 4. carries over (bench > majority; probe ≥ valid − 10) |
|---|---:|---|---|---|---|
| qwen3-s | 0 | **fail**: worst 0.14 of ½ gzip, 1.17 × train | pass: 100.0% at worst; reading in samples.md | pass: 85.9% | **fail**: bench 100/220, probe 61.2% |
| qwen3-s | 1 | **fail**: worst 0.14 of ½ gzip, 1.16 × train | pass: 100.0% at worst; reading in samples.md | pass: 87.2% | **fail**: bench 109/220, probe 64.0% |
| qwen3-m | 0 | **fail**: worst 0.13 of ½ gzip, 1.21 × train | pass: 100.0% at worst; reading in samples.md | pass: 88.9% | **fail**: bench 110/220, probe 66.3% |
