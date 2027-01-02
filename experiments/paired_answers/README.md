# Paired answer losses on waiting lists

This is a local screen for [plan item 4](../README.md#plan), understanding
a rule stated in prose. The standard [booking generator](../../nsm/booking.py)
makes a pair of stories. An intervention changes the answer to one question
and leaves a second answer unchanged. In a conventional language model each
answer contributes its own loss. Does comparing the two readings also help?

**Keep the training defaults.** The joint arm solved both changed answers
in 0, 30 and 0 of 512 groups. The higher score on the middle seed coincided
with fewer correct stable pairs. Neither the individual terms nor their
combination reliably improved the paired task.

The largest gap was between supplying the queried group's final status
and asking the model to infer it. The supplied status solved every group
on all three seeds. Even when trained to predict that status before
answering, the model solved all four answers together on only 3, 0 and
2 groups. Supplying the true intermediate training target gave 53.66%
individual accuracy versus 50.20% with scrambled status supervision.
Both methods solved five complete groups in total across the three
evaluations of the same probe. Supervising intermediate counts during
training also left the paired task unsolved. [Full results](RESULTS.md)

## Design

- The English generator produces complete stories and questions. One example
  consists of four independent prompts. The two stories are never in the same
  attention window. Every group has one changing and one invariant yes/no
  question. Controls about counts are excluded. The independent reader checks
  the rendered records. No prompt repeats across the three splits of a run.
- Sampling follows the release split by the event pattern. Seeds 0, 1, 2
  use distinct training draws, each with 1,536 groups seen once. The same
  512 validation and 512 probe groups are used across seeds. The input
  digests in the seed files check this pairing. Groups can share a pattern
  inside a split. They are not 512 distinct kinds of situation.
- Each arm starts from the same seed with a new two-layer causal decoder
  of width 64, two heads and RoPE. The whitespace vocabulary is learned
  on train only. The target is a whole answer word with punctuation followed
  by EOS. Training uses 384 AdamW updates of four groups (16 records) at
  0.003. The initial runs use the CPU and deterministic PyTorch operations. A
  second baseline run at seed 0 reproduced all saved checkpoints' scores.
  Local compute incurred no cloud charge.
- All arms use full language modeling, ignoring padding. The ordinary loss
  is a sum over tokens divided by their weight sum. The two additional
  terms each have weight two per pair in that numerator. They do not
  supervise other tokens. Hyperparameters were fixed across seeds.
- Validation is every 96 steps. The probe is scored once at the final
  step. Exact match includes EOS. The ranked metric compares first-token
  logits for the two possible answer words. These are tiny model results
  and do not establish transfer to books or changes in S through 2XL.

## Losses

Write the margin for an example as the logit of the correct answer
minus the other answer's logit. Both logits are read at the same prompt
position, before either answer is visible.

| Arm | Additional supervision |
|---|---|
| base | None |
| rank | For a changing pair, softplus of the negative sum of its two margins. With opposite labels this compares the Yes versus No gap across contexts. |
| stable | Smooth L1 between the two margins on an invariant question. |
| weighted | Eight times the normal weight on the answer word. EOS keeps weight one. |
| joint | All three interventions together. |
| shuffled | Joint loss with the second margin rotated by one group in each batch, after signing by its own label. Same supervision budget but the two margins come from unrelated stories. |

## State diagnostics

The initial experiment left most pairs unsolved. The following exploratory
checks ask how much the model can do if part of the task is already solved.
Each starts from scratch. Validation and probe include the same additional
information as training, except for the predicted state.

| Arm | Information after the question |
|---|---|
| question | The requested predicate, booked or waiting, read from the question. |
| state | The queried group's actual final status, reconstructed from the story by the independent reader. |
| control | Actual status and requested predicate. Comparing them gives the answer. |
| predict | Train to write the actual status before the answer. Supply no status at evaluation. Run the decoder again with its own greedy intermediate token in place of the reference. |
| unrelated | Shuffle intermediate training targets across prompts using the seed. Repeat predict with that supervision and the same inference procedure. |

The first three checks have the weighted arm's loss. The state and control
checks deliberately supply privileged information. Those scores measure
how easy the remaining readout is. They cannot be counted as inference
from prose. The predict arm gives weight eight to both the intermediate
token and the answer. Its intermediate token costs one more position and
an extra evaluation pass. Its answer score measures the visible answer
after that step. We also count agreement with the reference status.

## Two follow-ups on the same rules

### Does predicting state along the way help?

[Ledger](ledger.py) takes the same 1,536 training groups and checks their
input digests against the first experiment. At the final word of each
narrated event line it trains a second linear head to predict two numbers,
the free places and the number of waiting groups. A line with two requests
has one label after both. Each number contributes one cross entropy term.
The shuffled arm permutes pairs of numbers across training positions.
The base arm uses the original eightfold answer weight without the extra
head loss. All three use a fresh model per seed and arm. Evaluation uses
only the ordinary decoder on the original text. The labels never enter
the prompt. The extra supervision failed to improve complete groups.

### Are count questions missing?

In 0.39.0 the generator includes a number only as the unchanged control.
[Counts](counts.py) tests the two additional questions in
[#629](https://github.com/Nayjest/llm-training-corpus-nsm/pull/629)
when a change of policy, order, party size or decision changes the number
of unfilled places. The extra question is identical on the two sides.

Each seed draws 1,536 training groups, including the original numeric
controls, from a separate series of generator seeds. The three arms use
the same two groups per update for 768 steps with the same decoder, loss
and optimizer as the weighted baseline. This yields six records for each
changing count and four for other groups. Compare arms within this screen.

- **Repeat** fills the two additional slots with one of the original
  questions on both sides, alternating by group index.
- **Added** uses the actual counts in those slots.
- **Shuffled** uses the identical prompts and the same multiset of
  additional labels, permuted across training examples.

The first 768 unique story pairs in each held split supply the evaluation.
The main measure requires both changed counts including the end markers.
The original four answers are also scored on those same pairs.
Stable counts are evaluated only on groups that already asked for them.
Their count appears only once per side in that metric. Pairs with equal
counts and no original count question do not enter either count score.
[Results and denominators](RESULTS.md#free-places-after-an-edit) include
the actual token budgets. The repeat arm uses slightly longer prompts.

On all three seeds both the repeat and added arms solved **0 of 525**
changing count pairs. Each got 326 of 1,050 individual counts, matching
the score of always writing zero. The aggregate scores alone do not tell
us which number the model wrote in each story. The additional records
expose a gap in coverage. They have not shown a benefit to this decoder.

These are small, deterministic screens of the English generator. The
first seed repeated the ledger and added arms with matching scores.
The ledger runs and count seeds 0 and 1 used a local RTX A2000. The GPU
was busy for count seed 2, so all three arms of that seed used a single
CPU thread. Compare arms within each seed. Do not attribute differences
between devices to the data. No cloud instances were rented. Multilingual
training and the release decoders remain untested.

## A group cancels

A group booked four places and withdrew. That frees four places. A
group that requested those places and was still waiting can withdraw
without freeing any. The question and action are identical on the two
sides. A constant zero gets half the answers and no complete pair.

Three local CUDA screens used a fresh two-layer, two-head decoder of
width 64 with RoPE, AdamW at 0.003, an answer weight of eight and
whitespace tokens. Each answer includes the period and must be followed
by EOS. Each run starts from scratch. Validation is checked periodically
and the probe is read at the last update. The [tables](RESULTS.md#cancellations)
show individual accuracy, complete groups and when each seed reaches
90% on validation. The three seeds share the same probe.

### Add short cases to long stories

[changes.py](changes.py) uses the English pilot phrases in
[changes.yaml](changes.yaml). Each of the 768 updates reads two
long-story groups from the added-count condition. Every long group
contributes four original turns plus both count questions if the
number changes. The new arm also reads two single-group pairs and two
two-group quartets per step. The shuffled control permutes the extra
answers across all training prompts before training. Only those two
arms match for total tokens. The old arm has the same number of updates.
Validation runs every 192 steps.

- **One** changes only whether the group had booked. A hash reserves
  person and size combinations, with 126 for training, 21 for validation
  and 17 for probe. The 512 probe pairs reuse these 17 combinations in
  different wordings. The new arm solved 512, 506 and 512 pairs. Neither
  control solved any.
- **Two** assigns opposite statuses to two groups. Each group withdraws
  in turn, then the statuses swap and each withdraws again. The split
  hashes the unordered pair of people. Just one of the three runs solved
  a single complete quartet.
- **Long** requires both final counts on 525 changing pairs of long
  stories. The new arm solved 0, 3 and 0 pairs. **Original** requires
  the four yes/no answers on those same stories. All arms scored zero
  complete groups on the probe.

### Match the person to the right request

[binding_cases.py](binding_cases.py) isolates the two-group quartets.
Both the unordered name pair and the combination of sorted sizes and
event are held out. Input prompts remain disjoint after renaming.
Each seed trains on 3,072 generated quartets in 1,536 updates with
validation every 256 steps.

- **Plain** keeps each word intact. **Split** makes the possessive a
  separate token so `Mary` and `Mary's` share a name. Both solved zero
  complete quartets on every seed. **Random** scrambles split's labels.
- **Local** replaces each name with a token for the first or second
  person mentioned in this story. **Local_random** permutes answers
  using the same vocabulary and inputs. **Same_vocab** keeps the split
  vocabulary and reuses the first two alphabetically sorted training
  name IDs for the two local roles. Split and same_vocab start with
  identical weights. **Same_vocab_random** scrambles answers with those
  same inputs and vocabulary. The local roles come from the order of the names,
  independent of booking status and the question.

Local solved 0, 328 and 371 of 512 complete quartets. The matched
vocabulary version solved 397, 365 and 361. Each shuffled control solved
zero quartets on every seed. The matched version got all 1,024 waiting
withdrawals right on every seed, but missed 171, 193 and 213 confirmed
withdrawals. This comparison fixes a major confound in local, where
shrinking the vocabulary also changes initialization. It still gives
the decoder a simpler job by replacing arbitrary identities with two
known labels at both training and evaluation. It does not show that a
model can learn to do that mapping itself from unrestricted prose.

### Test the proposed release wording

[candidate.py](candidate.py) reads the [six-language adapter](https://github.com/Nayjest/llm-training-corpus-nsm/pull/632)
in English. The same 1,536 generated training pairs are shuffled in a
different order per seed. The sampler uses many draws, rejecting either
side of a pair if the prompt has already occurred. Each of the 768
updates reads two pairs. The probe reserves two settings as well as
the 17 person and size combinations. All three seeds solved all 512
pairs. Permuting answers left all pairs unsolved. The validation
threshold was reached at steps 192, 384 and 384.

This isolates one decision with an explicit status. One release has
only 126 English training pairs. The full training mix, its tokenizer
and its multilingual decoders have yet to be tested for a learning
benefit. No training loss or name substitution is proposed for them.

## A single chat pass on the multilingual S checkpoint

[adapt.py](adapt.py) takes the proposed release draw from #632 and the
local S checkpoint trained on 0.38.0. It uses S's 8k tokenizer, the
standard record selector, default type weights, a 512-token context,
the chat layout and an answer-only loss. The input consists of just
the **1,512 new training records** in six languages, one pass. Each
of three packing seeds starts from the same pretrained weights. The
control shuffles the replies within each language before packing. It
keeps every non-answer token, mask and batch boundary identical within
seed. No checkpoint is saved or modified.

Four packed rows per update take 77, 77 and 76 updates with AdamW at
0.0001, betas 0.9 and 0.95, weight decay 0.1 and gradient clipping at
1. The runs use a local RTX A2000. All numbers count additional updates
after the shared pretraining run. Validation is checked every 24 steps
and at the end. Answers must generate the digit, period and chat end
token. The causal check compares all three next tokens on the gold
prefix. On seed 0 the code also decodes the release probe from prompts
with all answer tokens removed.

- Each validation or probe draw has 96 pairs per language. The first
  17 probe pairs in each language are exactly the release subset. More
  draws vary the wording while keeping the same held keys. Neither the
  translations nor the repeated wordings represent independent rules.
- With correct supervision, each seed first crossed 90% on validation
  at step 48. The runs solved 576, 576 and 575 of 576 probe pairs and
  all 102 release pairs each. The single miss was in Ukrainian. The
  initial checkpoint and every shuffled run solved zero complete pairs.
- The long probe uses the first 96 distinct pairs per language from
  held event patterns with different final counts, starting at draw 0.
  It uses the first available count question in each language. Correct
  supervision solved just 6, 4 and 3 of 576 pairs. Individual exact
  counts (167, 235 and 184 of 1,152) were below the shuffled runs (318
  each). There is no useful evidence of transfer to the long stories.

The [tables](RESULTS.md#one-chat-pass-on-s) show a narrow learning
effect under concentrated supervision. The three seeds vary the order
and packing of a single training draw. They share an initialization.
This screen does not measure the effect of mixing the new records with
the rest of the corpus or retention on unrelated tasks.

## Reproduce

From the repository root, for each seed N in 0, 1 and 2, run the following
commands with N replaced by the seed. RUN is experiments/paired_answers.
The first command draws and trains the six principal arms. For the second,
replace MODE with question, state, control, predict and unrelated in turn.
Run the final two commands after collecting all seeds.

```text
python -m experiments.paired_answers.run --seed N --output RUN/seedN.json
python -m experiments.paired_answers.calibrate --seed N --mode MODE --output RUN/MODEN.json
```

For the follow-ups set `CUBLAS_WORKSPACE_CONFIG` to `:4096:8` before
starting Python on CUDA. Use the same source revision for the draws,
since edits to the wording change both hashes and input tokens.

```text
python -m experiments.paired_answers.ledger 0 1 2
python -m experiments.paired_answers.counts 0 1
python -m experiments.paired_answers.counts 2
python -m experiments.paired_answers.changes 0 1 2
python -m experiments.paired_answers.binding_cases 0 1 2
python -m experiments.paired_answers.candidate 0 1 2
python -m experiments.paired_answers.adapt S_FINAL 0 1 2
python -m experiments.paired_answers.analyze --check
python -m unittest experiments.paired_answers.test_pairs experiments.paired_answers.test_changes
```

For the seed 2 count run, hide the GPU by setting `CUDA_VISIBLE_DEVICES`
to `-1` before starting that command. The experiment records the device
in the JSON. Clear the variable again before subsequent CUDA runs.

Set `S_FINAL` to the local `final` folder for the S run
`2027-01-02_s-c-e10-families-mixed-full1-q0.5-inplace0.5-vg6.1_d0.38.0_s0`.
The candidate and adapt commands require `nsm/cancellation_release.py` and
`nsm/langs/en/cancellations.yaml` from [the generator commit](https://github.com/Nayjest/llm-training-corpus-nsm/commit/355f5e7a833cb25f7d9607a38f64f7914b0e44fe).
Use a checkout containing those two files and this experiment. The
other commands, including the table check, run without the new generator.

[Measured counts and validation checkpoints](RESULTS.md)
