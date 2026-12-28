# Counterfactual answer groups

The [paired results](../results.md) cover S, M and L after 600 text updates on 0.25.0. The initial local export only checked the CPU implementation.

## Why this test

`python -m experiments.gated.intelligence.evaluation` re-scores the saved replies in `experiments/fast_study/results` against its own `release.json` cases with the repository's bench scorer. The archive uses dataset 0.23.0. We keep exactly one accepted answer equal to the local yes or no, ignoring case. This excludes four cross-language answers. Each of the 68 questions occurs in nine runs across S, M and L with seeds 0–2.

| Archived answer | Questions | Value + Gated | Packed |
|---|---:|---:|---:|
| Yes | 23 | 104 / 207 | 116 / 207 |
| No | 45 | 162 / 405 | 198 / 405 |
| All | 68 | 266 / 612 | 314 / 612 |

The deficit is 48 responses, including 36 on no. The question mix is skewed and runs reuse questions. This observation motivates testing sensitivity to changes in evidence. It does not identify a cause.

## Data

`groups.py` draws four named cards and their numbers. Exactly one of two indicated cards was drawn. Ask whether its number equals, exceeds or falls below a fixed target. If both possibilities satisfy the predicate the answer is yes. If neither does it is no. If just one does it is unknown. Every group has two satisfying and two failing cards. Only the two possible card identifiers change between prompts.

For example, with A = 21, B = 25, C = 12 and D = 13, ask whether the number exceeds 20. Choosing A or B implies yes, C or D implies no, and A or D leaves the answer unknown. Each prompt states the rule for uncertainty. The model sees only the rendered user text, never metadata, label indices or other prompts in the group.

Split before translating. Train uses cards and test uses tickets with separate rules, fact sentences, choice sentences, questions and instructions in **en, es, pl, uk**. Identifier pools and interleaved two-digit value pools are disjoint across splits for every seed. The key contains the predicate, target and sorted assignments, independent of language, split and display order. All translations stay together. Shared answer words and the three logical relations are intentional.

The default data seed is 17. Training uses 96 keys × 4 languages × 3 labels = 1,152 rows. Held-out evaluation uses 48 × 4 × 3 = 576 rows. Each relation occurs equally often at these sizes. JSONL export is optional. The paired runner generates the same data in memory.

## Run

Use the repository's training dependencies and a local NSM chat export containing its tokenizer and weights. Run these PowerShell commands from the worktree root. Output paths must be new.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = '.'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:PYTHONDONTWRITEBYTECODE = '1'
$here = Join-Path (Get-Location) 'experiments/gated/intelligence'
$tiny = (Get-Item 'training/checkpoints/_smoke/2026-12-28_qwen3-skills-tiny-chat_d0.25.0_s0/final').FullName
python -m unittest discover -s $here -v
python -m experiments.gated.intelligence.evaluation
python -m experiments.gated.intelligence.groups --out "$here/data"
python -m experiments.gated.intelligence.run --export $tiny --smoke --out "$here/smoke.json"
```

For a future paired screen, set `$export` to the absolute path of a trained chat export. The first command uses a fixed sample per language. The second runs the full current bench with the repository's 200-token cap. Run one protocol per output. CPU is the default. An explicit `--device cuda` is available for a separately provisioned worker.

```powershell
python -m experiments.gated.intelligence.run --export $export --steps 96 --seed 0 --out "$here/quick.json"
python -m experiments.gated.intelligence.run --export $export --steps 96 --seed 0 --panel-limit 0 --max-new 200 --out "$here/full.json"
```

## Matched comparison

1. Load the local export through `training.model.load_model` and measure the unmodified baseline. Train the control with answer cross-entropy alone.
2. Reload the same export with a fresh optimizer and reset the training seed. Train with the extra contrastive term. Neither arm saves weights.
3. Both arms use the same shuffled plan with one whole group per language per update. At 96 steps every training group appears once. Each group scores all nine prompt–answer combinations. Both arms compute the same graph with weights 0 and 0.1 for the contrast term. AdamW uses a constant learning rate of 3e-5, betas (0.9, 0.95), weight decay 0.1 and gradient clipping at 1.
4. For matrix entry `S[i,j]`, average the log probabilities of answer j under prompt i, including the closing chat token. Base loss is the negative mean diagonal. For each fixed answer, take a softmax over its three prompts at temperature 0.25 and penalize the negative log probability of its correct prompt. A prompt-independent preference for a label cancels in that column. The control isolates the extra loss given the same counterfactual data.

The runner checks identical step, group, supervised token, candidate input and padded token counts. Reports include hashes for the plan, groups, panels, tokenizer, config and safetensors, per-arm training time and candidate input tokens/s. Scoring all candidates costs extra compared with ordinary answer-only training. Timing includes optimizer initialization on the first update and is sensitive to warm-up and arm order.

## Read the results

- `synthetic.whole` requires all three localized replies to match greedy decoding token by token including punctuation and the turn end. Teacher-forced argmax on every gold token gives the same exact-match test. Also inspect the yes/no pair, individual labels, languages and relations. `forced_whole` ranks the three possible replies by mean log probability, rejecting ties. It is a diagnostic only.
- `polar` measures free responses on current single-answer yes/no cases, split by label. `rest` covers the remaining bench items. Both use the repository's chat prompts and `training.bench.score`. The quick sample uses 12 questions per language per panel and 32 generated tokens. The full current panels have 68 and 857 items in this 0.25.0 worktree. No bench question enters training.
- `comparisons` records paired wins, losses, percentage-point changes and the fraction of previously correct items still correct. A zero denominator yields a null retention rate. `--out` includes the per-item answers and synthetic score matrices for checking individual changes. Translations of one key are dependent observations.

## Verification and decision

The CPU smoke on the tiny 0.25.0 Value + Gated chat export used two updates per arm, eight groups, 90 supervised tokens, 9,450 candidate input tokens and 9,936 padded positions per arm. Baseline, control and contrast each scored 0/12 complete triples, 0/36 exact answers and 0/4 on each bench panel with a four-token cap. Retention was undefined. All nine CPU tests passed, including the optional local export test. The generator CLI produced 1,152 and 576 rows. These checks cover wiring and accounting only.

**Proposed decision rule.** Freeze the settings above before running trained exports. Use the same three seeds at each of S, M and L. For each size require a positive mean paired gain in whole groups and full polar score over both control and baseline, with no mean drop on the remaining bench against either reference. Check paired losses, both polar labels and retention. Count translations together by semantic key when estimating uncertainty. A forced-choice gain alone is insufficient. Use XS only to debug the protocol. Require separate repeated throughput measurements on matching hardware before claiming a speed gain.

This narrow synthetic task couples new facts with new wording and tests only one uncertainty pattern. It cannot separate those two generalization effects or establish a broad reasoning gain. The [96-step comparison](../refine.py) uses a fresh 600-step prefix for each size and seed. Fully trained chat models remain untested.
