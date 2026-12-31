# Learning a winning rule from a previous round

The dependency domain is part of standard [NSM contrast training](../../docs/contrast.md)
and the default generator export. It uses Python's standard library and
six reversible language resources. The published datasets stay unchanged.
The small reference reader below is a separate experiment.

## What changes

The game has two players and one move each. Either the first move always
wins or the last one always wins. Half the standard training draw gives the result
of a previous round. The other half states the rule directly. The event
describes the new players. Three questions ask for the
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
unaffected question too. The `names` pair rebinds players and asks for the
new winner. Substituting objects or rewording the question keeps the answer.

The existing `Family` hash owns the sorted pair of times. Both verdict
verbs, orientations, paraphrases, people and translations for a pair share
one split. Time gaps can recur and every family shares the same two-rule
hypothesis space. No claim concerns unseen physical laws. Distinct question
rows and translations of a source are correlated.

### Explicit rules

In the [direct version](../../docs/contrast.md#equivalent-rules-and-negative-questions),
the two times describe the current round. Both moves are printed in
chronological order without saying who played at either time. Changing
“The first move always loses” to “The first move never loses” leaves the
event and the starter unchanged and reverses the winner. The reader
checks the position against a truth table for games with no draws.
The two times remain visible in every family to prevent identical
prompts across splits. The `polarity_first_wins` and `polarity_winner`
probe pairs use separate affirmative and negative wording and test
both reversed and preserved answers. They are sampled independently
into `equivalent.jsonl`. The usual validation and probe chats and
`pairs.jsonl` keep the previous-round evidence and the same sampling
order as #594.

## Sentence forms in the standard stream

The same six language files provide these comparisons. Every row below
puts Helen first in the text. Which player moves first changes between
the two columns. Swapping the two names independently gives the other
two events. Each family tests both rules on all four events.

| Form | Helen moves first | Helen moves last |
|---|---|---|
| Original | This round, Helen puts down a coin before Matthew. | This round, Helen puts down a coin after Matthew. |
| Fronted clause | After Helen makes a move, Matthew makes a move. | Before Helen makes a move, Matthew makes a move. |
| Two sentences | Helen makes a move. Later, Matthew makes a move. | Helen makes a move. Earlier, Matthew made a move. |
| Explicit ranks | Helen makes the first move and Matthew makes the last move. | Helen makes the last move and Matthew makes the first move. |
| Probe only | Helen and Matthew play this round. Matthew closes the round with a move. | Helen and Matthew play this round. Matthew opens the round with a move. |

Training and validation cycle over the first four forms. Probe cycles
over all five. Each complete family keeps its 24 standalone chats and
eight multi-turn chats. The original form gets one quarter of a full
64-family training draw per language. For comparisons across versions,
keep the supplementary probe scores separate.
The new forms also use generic moves in place of concrete objects. A
difference from the original form would mix lexical and syntactic effects.

On the validation and probe splits, `--pairs` adds a comparison against
the original wording for each new form available in that split. On probe
the `closing` axis also includes a changed-answer pair that repeats the
same name on both sides. A reader that always picks the repeated name
cannot get both answers right.

This tests near transfer. With just two moves, opening and closing
the round paraphrase the familiar first and last positions. The new
construction repeats one name and drops the explicit rank words. A
correct answer here alone cannot establish transfer to new rules,
new domains or longer sequences.

## Files and results

The [export audit](audit.json) covers seed 7, 12 source families per split,
shared by six languages. Each training version contains 2,304 chats.
The separate historical mixed pilot still rotates original, reworded
and clock-based descriptions across families. The audit checks that it
shares the standard export's family identifiers, queries and answers.
Validation exports 1,152 paired rows. Probe exports the original 1,296
pairs plus 288 polarity pairs in a separate file. The
longest standard training chat takes 177 tokens including the initial
separator, and the historical mixed pilot reaches 182. Both sides of every
evaluation pair fit 512 tokens, including an 80-token reply allowance.
The audit checks sources, family keys, chat replay and the local 0.33.0
chat tokenizer round trip. It does not scan all earlier releases.

The same audit also draws 64 training families per language. Each event
form has eight induction families and eight direct families. Among the
standalone questions asking whether the first move wins, every one of
the eight printed rule sentences occurs eight times per form and
language. Each direct family has four affirmative and four negative
answers. This checks generator balance before packing.

The [reader experiment](pilot.py) draws its own fresh families from the same
generator with `wording=1` for every split, including training. It never
trains on those small export files. [Results](results.json)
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
the installed `tokenizers` package and the repository's 0.33.0 chat tokenizer.
The explorer and training integration tests require their respective
environments. Use a fresh output directory.

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:TOKENIZERS_PARALLELISM = "false"
$d = "nsm/out/roles-" + [guid]::NewGuid().ToString("N")
python -B -m unittest -v nsm.test_dependency nsm.test_equivalent
python -B -m nsm.contrast --domains dependency --each 12 --chats --out "$d/roles-train"
python -B -m nsm.contrast --domains dependency --each 12 --split valid --pairs --out "$d/roles-valid"
python -B -m nsm.contrast --domains dependency --each 12 --split probe --pairs --chats --out "$d/roles-probe"
python -B -m experiments.dependency.export --out "$d/roles-mixed.jsonl"
python -B -m experiments.dependency.audit --root $d --out "$d/audit.json"
python -B -m experiments.dependency.pilot --out "$d/results.json"
python -B -m experiments.dependency.analyze "$d/results.json"
python -B -m unittest -v nsm.test_relation nsm.test_contrast nsm.test_kinds explorer.test_app.Pages.test_contrast
python -B -m unittest -v training.test_contrast training.test_dependency_forms
```

The reproducibility target is the JSON content. Compare parsed JSON across
operating systems to ignore line-ending differences in the reports.
