# Learning a winning rule from a previous round

This opt-in experiment extends [NSM contrast families](../../docs/contrast.md).
It tests a first step towards a reusable application reader. The generator
uses Python's standard library and six reversible language resources.
There is no book-specific input, external corpus, LLM generation or change
to the default release or training mix.

## What changes

The game has two players and one move each. Either the first move always
wins or the last one always wins. The source gives the result of a previous
round. The event describes the new players. Three questions ask for the
rule, the first player and the winner. The pilot treats these as separate
binary tasks. Each response can be checked without any earlier reply.

One English source from the seed 7 probe reads

> In this game, either the first move always wins or the last one always wins. Last round, the move at 12:34 beat the one at 11:41.

The second move wins here. Swapping the two times changes the rule with
identical word counts. The following cases and controls use that source.

| Event | Winner | Intervention |
|---|---|---|
| This round, Helen puts down a coin before Matthew. | Matthew | Reference |
| This round, Matthew puts down a coin after Helen. | Matthew | Change both mention order and comparison |
| This round, Helen rings the bell before Matthew. | Matthew | Change activity and object |
| This round, Helen puts down a coin earlier than Matthew. | Matthew | Rephrase the comparison |
| This round, Helen puts down a coin after Matthew. | Helen | Change just the comparison |
| This round, Matthew puts down a coin before Helen. | Helen | Exchange the players, keeping all words |

The aligned Ukrainian application reads

> Цього разу Петро кладе монету раніше, ніж Христина.
>
> Хто цього разу перемагає?
>
> Христина.

[Domain](../../nsm/core/contrast/dependency.py) · [semantic tests](../../nsm/test_dependency.py) ·
[English](../../nsm/langs/en/contrast.yaml) · [Ukrainian](../../nsm/langs/uk/contrast.yaml)

The generator builds eight traces per family by crossing previous time
order, current role assignment and the before/after comparison. It uses
`relation.Fact` and `relation.ends` to resolve the current order. An
independent reader parses the printed clauses, sorts the old times and
selects a player from the new comparison or clock times. Ties, unrecognized
relations, identical participants and stale answers are errors. Each of
the 12 edges has three matched questions. Each changed factor has an
unaffected question too. The form controls also rebind names, substitute
objects and change the question.

The existing `Family` hash owns the sorted pair of old times. Both verdict
verbs, orientations, paraphrases, people and translations for a pair share
one split. Time gaps can recur and every family shares the same two-rule
hypothesis space. No claim concerns unseen physical laws. Distinct question
rows and translations of a source are correlated.

## Files and results

The [export audit](audit.json) covers seed 7, 12 source families per split,
shared by six languages. Each training version contains 2,304 chats.
The mixed version rotates original, reworded and clock-based descriptions
across families, keeping every target identical to the plain version.
Validation and probe each export 936 paired rows. The longest training
chat takes 183 tokens including the initial separator. Both sides of every
evaluation pair fit 512 tokens, including an 80-token reply allowance.
The audit checks sources, family keys, chat replay and the local 0.33.0
chat tokenizer round trip. It does not scan all earlier releases.

The [reader experiment](pilot.py) draws its own fresh families from the same
generator. It never trains on those small export files. [Results](results.json)
include seed settings, split IDs, validation histories and counts. Use
[analyze.py](analyze.py) to regenerate the tables. The probe has 128
families, 64 per source verb, eight applications per family and 512 pairs
per intervention. Validation is disjoint and the same size. Each seed
uses 32 simultaneous updates of 32 applications per arm. The reader sees
each training family once. Seed changes affect the generator and shuffling.
The probe remains fixed across seeds. All weights start at zero.

[Reader](reader.py) fits three small supervised classifiers on CPU.
It receives the separated source, the visible event, the two names in
mention order and a specified task. A hand-coded comparator signs the
word features by the order of two printed clock times. Names are masked.
One classifier learns from the source whether the first move wins.
Another learns whether the first mention plays first. The final classifier
takes both continuous scores and their product, without gold intermediate
answers. All three are trained with explicit labels. No gradient passes
back from the final classifier to the first two. This tests immediate
application with the source available. It does not measure storage of
book content, free generation or learning from arbitrary prose.

| Training or evaluation control | Correct winners per seed | Both correct on changed-condition pairs | First checked validation step at 90%, seeds 11 / 29 / 47 |
|---|---:|---:|---|
| Plain | 1,024/1,024 | 512/512 | 4 / 4 / 4 |
| Mixed wording, equal number of exercises | 1,024/1,024 | 512/512 | 4 / 8 / 4 |
| Trained and tested without source | 512/1,024 | 256/512 | never |
| Source shuffled within training batch | 512/1,024 | 0/512 | never |
| Trained only with “beat” | 512/1,024 | 256/512 | never |
| Plain reader given the opposite evidence | 0/1,024 | 0/512 | evaluation only |

Validation checks occur at step 1 and every fourth step. All arms finish
at step 32. The two practice versions share the same episode budget, not
necessarily the same number of text tokens. The beat-only arm replaces
the two “lost to” families per step with two extra fresh “beat” families.
The stored training IDs are the union used by the arms. The wrong-source
control deliberately reverses a known rule. An arbitrary decoy need not
reverse a conclusion.

**Memory.** Exact lookup recalls 1,024/1,024 training items per seed.
It has zero probe hits. Falling back to the first name gives 512/1,024.

**Transfer.** On new time pairs, plain practice handles rebinding names,
exchanging objects, ringing a bell instead of placing an object, and
reversing both mentions and comparison. It gets 100% on these paired
tests. On unseen “earlier/later than” or two current timestamps it
gets 50% of winners and zero complete changed-condition pairs. Mixed
practice reaches 100% on those forms after seeing them in training.
The beat-only reader scores 512/512 on “beat” and 0/512 on the withheld
“lost to”. These are diagnostic results on a deliberately small grammar.

One discrepancy matters. In the new bell context the mixed reader gets
only 50% on the explicit first-player question despite 100% winners.
The final classifier sees a continuous score whose relative magnitude can
still carry information when its zero threshold gives the wrong label.
Correct outcomes alone do not establish reliable intermediate role binding.

## Reproduce locally in PowerShell

Use the repository root as the working directory. The standard library
suffices for generation and the learned reader. The tokenizer audit needs
the installed `tokenizers` package. The training integration tests require
the training environment. The shared launcher below belongs to this
workstation. Exit 75 means no child was started. Use a fresh output directory.

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:TOKENIZERS_PARALLELISM = "false"
$gate = "C:/CODE/llm-training-corpus-nsm/docs/proposals/book-learning/sessions/run_one.py"
$d = "nsm/out/roles-" + [guid]::NewGuid().ToString("N")
python -B -m unittest -v nsm.test_dependency
python -B -m nsm.contrast --domains dependency --each 12 --chats --out "$d/roles-train"
python -B -m nsm.contrast --domains dependency --each 12 --split valid --pairs --out "$d/roles-valid"
python -B -m nsm.contrast --domains dependency --each 12 --split probe --pairs --chats --out "$d/roles-probe"
python -B -m experiments.dependency.export --out "$d/roles-mixed.jsonl"
python -B -m experiments.dependency.audit --root $d --out "$d/audit.json"
python -B $gate --min-mb 1152 --wait 300 -- python -B -m experiments.dependency.pilot --out "$d/results.json"
python -B -m experiments.dependency.analyze "$d/results.json"
python -B $gate --min-mb 1024 --wait 300 -- python -B -m unittest -v nsm.test_dependency nsm.test_relation nsm.test_contrast nsm.test_kinds explorer.test_app.Pages.test_contrast
python -B $gate --min-mb 2100 --wait 300 -- python -B -m unittest -v training.test_contrast
```

The reproducibility target is the JSON content. Compare parsed JSON across
operating systems to ignore line-ending differences in the reports.
