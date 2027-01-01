# E40–E45 · Can paired training teach object swaps?

[Results and decision](RESULTS.md) · [Canonical plan](PLAN.md) · [Release follow-up](RELEASE_PLAN.md)

Plan item 7, a small controlled check before changing the chat trainer.
A model can get half the answers by ignoring every move. We therefore
score both answers to each unchanged question when two objects swap,
and require all eight answers for a complete group.

## What ran

`worlds.py` draws English `put_and_take` and `moved_while_away` scenes
with the repository simulator. It checks the original English
renderings and reserved cases, projects each complete group into
fixed-width events and uses the release split on the unordered object
pair. Both sides share the setup and all four questions. One example,
including the answer token, is

```text
Kate left bread and pear . Kate went away . bread to Laura . pear to Helen . Item bread Target Laura Same-move? Yes.
```

Changing the two item tokens in the last moves flips the answer.
Switching only the opening list leaves it unchanged. Names, objects
and relation-plus-place targets are atomic. `Item-move?` and
`Target-move?` ask which of the two moves contains that argument.
The answer is one token, including punctuation. There are 83 train,
10 validation and 12 probe object pairs. Setups vary across draws
and the three seeds reuse the same evaluation inputs.

E40 approximates the shuffled answer-token objective. This is a
standalone decoder trained from scratch, with no books, pretrained
weights, production tokenizer or production trainer. E41 changes
twin frequency and thus the number of setups. E42 isolates batching
on E41's examples. E43 adds a loss on the difference of the two
Yes-minus-No scores. E44 and E45 devote the first quarter of the
same budget to intermediate questions, then ask directly. There is
no trace at inference. The two training prompts in a paired E45
role example ask about different arguments. The same-task twin rates
in the report refer to the direct phase. The [plan](PLAN.md) fixes
the selection rule and the [decision](selection.json) precedes probe
scoring. We did not test a scrambled role phase or unrelated tasks.
These comparisons cannot establish transfer to new skills.

The decoder has three layers, four heads, width 64 and learned
positions. It predicts one token by full-vocabulary argmax at the
last prompt position. AdamW uses a constant 0.002 learning rate
without a restart. Seeds 11, 29 and 47 each initialize every arm
identically within a format. The 92-token canonical model has
113,884 parameters. The 180-token full-text model has 128,628.
Only comparisons within a format have matching token budgets.

## Release check

`release.py` regenerates every English branch group and verifies a
one-to-one match with the exact text and split of all 1,152 records
in the tagged 0.37.0 release. Tokenization preserves whitespace,
punctuation, numbered lines, case, `>` and `<`. A final task marker
selects the original question or asks for the first or second of
the two moves on lines 4 and 5. The public reader derives the direct
answer and the same parser supplies the role positions. Vocabulary
construction lists word forms from all splits. Held-only words get
no training examples. Each prompt fits, with right padding ignored
by the causal readout. The extra set renders the earlier probe
worlds in full English, separate from the 64 published probe records.

This follow-up deliberately repeats the small published pool for
64 epochs to test training fit. Every text appears equally often
in both arms. E45 keeps each pair together and alternates the
intermediate question per pair across the first 16 epochs. This
changes batching and supervision together. It does not isolate a
causal contribution from either change. The two held-out sets
share the release split and templates.

## Reproduce from the repository root

Use the same CUDA model and packages for deterministic replay.
The Git tag `datasets-v0.37.0` must resolve locally. The commands
below use the workstation's shared GPU queue. Adjust only its
location if the checkout lives elsewhere.

```powershell
$study = 'experiments/paired_learning'
$queue = 'C:/CODE/llm-training-corpus-nsm/docs/proposals/book-learning/sessions/run_one.py'
python -B "$study/prepare.py"
python -B "$study/train.py" --freeze
python -B "$study/test_paired.py" -v Design
python -B $queue --min-mb 3200 --wait 1200 -- python -B -u "$study/train.py" --smoke
python -B $queue --min-mb 3200 --wait 1200 -- python -B -u "$study/train.py"
python -B "$study/release.py" --freeze
python -B $queue --min-mb 3200 --wait 1200 -- python -B -u "$study/release.py"
python -B $queue --min-mb 3200 --wait 1200 -- python -B -u "$study/repeat.py"
python -B "$study/analyze.py"
python -B "$study/test_paired.py" -v
```

To check the archived scores on CPU, run `prepare.py`, both freeze
commands, then the tests. Preparation reconstructs all generated arrays
and checks their digests without rewriting the Windows run manifests.
The local attributes preserve CRLF in the original JSON files and LF
in the frozen source files. The arrays and the local weight cache
are ignored. The canonical runner reuses complete cached runs after
checking the manifest and weight hashes. Use a fresh checkout for
a full rerun. Raw predictions, validation curves and budgets are
in [results.json](results.json) and [release_results.json](release_results.json).
The initial smoke repeated 16 steps. The first longer attempt
stopped at the metadata writer before any scores were accepted.
The [initial manifest](initial_manifest.json) and [final manifest](manifest.json)
keep the same plan and data hashes. Only the writer was corrected.
Elapsed times in the report cover completed runs, excluding queue
time, smoke and failed attempts. All computation was local, $0 paid.
