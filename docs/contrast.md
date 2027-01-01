# Contrast families

A family starts with shared facts and several ways the story can go.
For each edge we ask the same question about two worlds. For each
world we also change the question. A return changes the giver's final
balance, leaves the initial balance alone and conserves the total.
A useful model should get both sides right in all three cases.

The [standard trainer](../training/README.md#contrast-families) generates
the chats as it packs the release. They use spare space in ordinary
training rows. Both text-only recipes and recipes with a final chat
phase get families by default. Generation uses the standard library.
The release also publishes a bounded sample of whole families as
`contrast` records. A reader of the text files can use them directly.
The trainer excludes this fixed sample from prefix, epoch and chat
replay, so live draws are counted once and `--no-contrast` remains a
control. Validation and probe keep the fixed examples. The
`datasets-v0.33.1` tag pins the original seven-domain generator and
reference exports.

## Inspect object swaps

`python -m nsm.branches` audits question selection and checks for a
particular shortcut in paired stories. It runs two separate checks.

* **Retention.** How often does the ordinary question cap keep the
  home question in both branches of `false_belief`? The original
  positive and negative stories can be told apart by the presence of
  “took”. Only the selection counts are reported for this check.
* **Object swaps.** Can the answer change while the words and their
  counts stay identical? Two derived plots use the pack actions from
  `put_and_take` and `moved_while_away`. In one, two people take one
  object each. In the other, one person moves two objects to different
  places. The other version swaps the objects in the final two actions.
  Both plots stop before any search or explanation.

Each set crosses two objects with two holders or two destinations,
giving four questions per story. Every question flips across the swap.
Each story gives two yes and two no answers. A guess based only on the
story, only on the question or on the unordered words of both scores
exactly 50% over a complete set. Matching the last two action clauses
can still solve the task. These checks establish a property of the
generator and give no evidence of model reasoning or transfer.

The simulator supplies the answers. The spatial validator independently
replays the propositions. The audit rejects the whole set if word counts
differ after splitting on whitespace, a question changes, a member is
reserved or duplicated, or one prompt exceeds `--max-chars` including
its answer. These filters can change which wordings survive.

```sh
python -m nsm.branches --lang uk,en --each 128 --sets 16 --out scratch/swaps
```

`--each` bounds attempts per scenario and language. Omit `--sets` to
inspect the full budget. A quota shortfall or zero yield exits with an
error. A fresh output directory receives an aggregate `audit.json` and
Markdown answer keys for manual inspection. The audit assigns no data
split and emits no training or benchmark records. The release separately
uses the simulator to publish `branch` records. It assigns object pairs
to splits across languages and keeps all eight questions of a set together.

The [guided](records.md#guided) and [composed](records.md#composed)
records reuse this assignment. The release also pairs sensitive and
stable questions in [roles](records.md#roles) and changes a local rule
or an irrelevant detail in [lessons](records.md#lesson). These four
types go through the ordinary fixed training pool.

## Generate and inspect

The CLI and standard training use eight ordinary domains, journal,
[direction panels](#direction-panels) and [role binding](#role-binding). Use
`--domains dependency` to inspect just the [two-round game](../experiments/dependency/README.md).
The player names change in the `names` pair and the answer must name
the new winner. Rewording, changing the object and restating the
event with clock times preserve the answer. Concept cards follow the
object in each version. Generic moves and clock times name no object.

The dependency stream rotates one construction per complete family.
Each standard language draw requests 16 families of the original card
or coin comparison, 16 with a fronted clause, 16 with two sentences and
16 with the players' ranks stated. See `form_base`, `form_front`,
`form_split` and `form_ordinal` under the language's dependency cell in
the export audit and the trainer's `dataset.contrast.cells`. The latter
counts actual deliveries after packing. Existing checkpoints preserve
the form schedule they began with.

Only probe adds the opening or closing move. Its two matched versions
mention the players in the same order and repeat the same name.
Switching from opening to closing reverses the correct winner.
Export probe pairs to inspect this test alongside the original controls.

### Equivalent rules and negative questions

Each language's standard training draw uses the earlier round to infer the rule
in 32 of 64 dependency families. The other 32 state the rule directly.
Two players make one move each, with no draws. Each event form crosses
both positions and both predicates. The same two clock times identify
the family across splits and languages. In a direct game the times refer
to the current round and are always listed in chronological order.
The times alone give no clue to the rule. The 32 direct families take
the place of 32 previous-round exercises within the existing quota.

| First move wins | Last move wins |
|---|---|
| The first move always wins. | The first move never wins. |
| The first move never loses. | The first move always loses. |
| The last move never wins. | The last move always wins. |
| The last move always loses. | The last move never loses. |

Half the training families in three more domains replace selected questions.
For example, “Who left first?” becomes “Which of the two did not leave
the room last?” This works for the two distinct departures in **visit**,
the two distinct final positions in **space** and the two distinct
lighting times in **circuit**. The reader eliminates the named extremum
after replaying the story. It rejects ties. These changes keep the same
answers, family quotas and chat counts. The occupied space can change.

The export audit and standard padding report count direct families under
`reading_first_wins`, `reading_first_loses`, `reading_last_wins` and
`reading_last_loses`, and negative questions under `reading_not` by family.
Older checkpoints and fixed chat replay keep the wording they started with.
The [dependency audit](../experiments/dependency/audit.json) also checks
the printed clauses in a full draw. Each of the eight rule sentences
has eight standalone rule questions per event form and language.

Validation and probe retain the original wording, chats and pair selection
from #594. For these four domains, `--split probe --pairs` writes an
additional `equivalent.jsonl` file with its own random draw. The standard
`pairs.jsonl` and its audit counts stay unchanged. The additional file
reserves “does win” and “does not win” for
`polarity_first_wins` and `polarity_winner`. A polarity change alone
reverses the answer. Switching the named position as well restores it.
The other three domains reserve questions that exclude one alternative
for the `exclude` axis. These are checks on held-out wording within
familiar tasks. Generalization to other tasks still needs measurement.

In Explorer, open **Generate → Contrast families**. Pick a language,
domain, split and seed to inspect a family. Each comparison shows both
first turns, the expected answers, the concept cards and the level.
Choose the probe split to see the additional axes alongside the usual
pairs. The same page also shows the multi-turn chats separately.

Run from the repository root. Choose a new output directory each time.

```bash
python -m nsm.contrast --lang uk,en --domains transfer --each 3 --chats --out nsm/out/gifts
python -m nsm.contrast --each 2048 --inventory --out nsm/out/families
python -m nsm.contrast --split valid --each 32 --pairs --out nsm/out/family-valid
python -m nsm.contrast --split probe --each 32 --pairs --out nsm/out/family-probe
```

The default seed is 7. The same seed gives matching semantic samples in
de, en, es, fr, pl and uk. `--each` counts batches per language and domain.
For journal, panel and binding tasks it stops at the last available family. Large
quotas in a small split can exhaust a domain. A failed draw raises an
error instead of counting a repeated family.

Here are two independent first messages from the transfer stream at seed 7.
Each pair of lines before the assistant's reply is one user turn.

```console
Спочатку в Ірини — 58 чашок, а в Марти — 9. Ірина дала Марті 8.
> Скільки зрештою має Ірина?
< 50.

William had 58 cups and Samuel had 9. William gave Samuel 8.
> How many does William end up with?
< 50.
```

For the small fixed control in [the tests](../nsm/test_contrast.py),
both people begin with three apples. The table shows final counts.
Changing the person in the question keeps the story byte-identical.

| Event | Юра | Оля |
|---|---:|---:|
| Юра дав Олі 2. | 1 | 5 |
| Оля дала Юрі 2. | 5 | 1 |
| Юра хотів дати Олі 2, але не дав. | 3 | 3 |
| Юра дав Олі 2. Оля повернула Юрі 1. | 2 | 4 |
| Юра лише уявив, як дає Олі 2. | 3 | 3 |

## What changes

| Domain | Intervention | State and independent check |
|---|---|---|
| transfer | Direction, intention, execution, return, reality | Native `World` actions and a separate hypothetical world. Replay uses signed net amounts and checks both balances. |
| visit | Length of one stay, crossing another departure and two observation times | Sorted entry and exit events. Replay links each duration to its visitor by name, then computes the intervals. |
| space | Direction or distance of a jump, with and without crossing | Native grid comparison. Replay adds signed displacements and sorts the positions. |
| circuit | Exchange the two button connections while keeping both delays and presses fixed | A schedule of lamp events. Replay follows the printed connections, including a missing press. |
| belief | Who missed the move, who returned first, where the object went or what someone reported | Native `mind.minds` at each step. Replay searches the last observation or report available to one person or to a pair. |
| domino | Direction of the push | Native `predict.fallen`. Replay stops at the first gap in the printed row. |
| logic | Polarity of one universal rule in two chains | Native `logic.answer` on the equivalent predicate types. Replay follows the printed implications. The third answer is unknown. |
| dependency | Swap previous times or reverse the explicit rule, swap current players, or reverse one comparison | Native `relation.ends` selects the player. Replay sorts the earlier moves or resolves an explicit rule, then reads the new order independently. |
| journal | Reading boundary, reader or the first native `vary` switch in a scenario chain | Run the pack and allocate numbered entries to readers. Replay uses the visible entries and cut. |
| panels | Flip a link, the observed direction or the rule in force | Propagate same or opposite directions. A separate reader enumerates assignments compatible with the visible facts. |
| binding | Exchange people, roles, codes or lines | Reconstruct the positions, roles and comparison from the displayed names and relation. |

The journal keeps the opening and consequences of the pack story. Its
questions test access to the narrative, including copying the first or
last entry a person read. Only `branch_rendered` involves a native
change to the story. `branch_answer_changed` records a changed reply on
such an edge. A quoted answer can change with the wording of an entry.
Do not count every timeline as a new transition in the underlying pack.

## Direction panels

Each arrow points up or down. If A and B point opposite ways and B and
C also point opposite ways, an observation that A points up tells us C
points up. A disconnected arrow may remain unknown. The answer depends
on the active links, including any override or change at a signal.

| Domain | Operation | Training families per language | Chats per family |
|---|---|---:|---:|
| panel-one | Follow one link | 108 | 4 |
| panel-two | Compose two links | 54 | 8 |
| panel-three | Compose three links | 27 | 16 |
| panel-select | Ignore an irrelevant link | 27 | 16 |
| panel-exception | Replace the usual rule when a lamp is on | 27 | 16 |
| panel-change | Use the rule in force before or after a signal | 27 | 16 |
| panel-partial | Distinguish an entailed direction from missing evidence | 3 | 144 |
| panel-combined | Apply an override followed by another link | 0 | 32 |

The [generator](../nsm/core/contrast/panels.py) rotates the disconnected
arrow in each partial family. The other inputs are one and two steps
from the target. An observed name and a target name alone
then give equal counts of up, down and unknown. Each binary task has
216 examples of each answer per language. Each partial task has 144
of each answer. A [reader](../nsm/core/contrast/panel_read.py) checks
the rendered text independently. Both use the same translations from
each language's `contrast.yaml`. Wording stays fixed across interventions.

Selection, override and signal tasks include a third link. With a lamp
or signal it appears under the same unconditional heading as in the
probe. Training questions never require following that link. Using the
last link and the observation alone gets 50% in all three tasks.
Using either of the two candidate rules unconditionally still gets
75% because the rules agree in half the grid. Check full families and
the cases where the candidates disagree. Either fixed choice gets 50%
on those cases.

All tasks share split ownership by the sorted set of symbols, including
across languages and seeds. Each size reserves six symbol sets for
validation and six for the probe. The combined task is only in the probe.
It tests a withheld combination of operations within the same setting.

Use `panels.batches(code, task, seed, split)` for these streams. Without
`--each`, the CLI draws the full panel and binding quotas and ten batches
per remaining domain. Explicit caps count families and can give partial evidence a
larger share of exported chats. Report by task. For example, inspect
the held combination and its paired controls with
`python -m nsm.contrast --split probe --domains panel-combined --pairs --out nsm/out/panel-probe`.

## Role binding

A name can occupy a different position in each line. A second mention
can also express the same fact from the other person's perspective.
The [generator](../nsm/core/contrast/binding.py) makes each question an
independent chat. Each family balances the two answers to every fixed
question. The [reader](../nsm/core/contrast/binding_read.py) works from
the visible lines, including inflected names, without the draw or key.

| Task | What varies | Families per language | Chats per family |
|---|---|---:|---:|
| bind-position | Name order and an unrelated sentence between list and question | 8 | 8 |
| bind-gift | Giver, recipient and telling the story from either side | 18 | 8 |
| bind-race | Earlier and later finishers, before and after | 18 | 8 |
| bind-scale | Who has more cards, twice or half, whose count is known | 20 | 8 |
| bind-lines | Independent name orders in two shifts, line order and the list requested | 4 | 64 |
| bind-alias | Letter assignments, chair and scribe, order of the codes and of the roles | 8 | 32 |

For `bind-scale`, knowing the larger count requires division even when
the sentence uses “twice”. The reply selects an operation only. For
`bind-alias`, a consistent exchange of names preserves the letter.
The report and the answer both use А/Б in Ukrainian and A/B elsewhere.
Reversing only the codebook changes it. With both mention orders
balanced, comparing the first names of the two lines gives 50%.

For `bind-lines`, swapping the lines preserves every answer about a
named shift. It changes a physical row answer exactly when the two
lists disagree. A strategy that always reads the top line gets 75%
overall and 50% on disagreements. Check both `line/change` and
`line/same` pairs. Half of the families ask for physical rows using
digits and half use ordinal words. Each also asks by shift name.
The `row-wording` control tests both phrasings on the same pair of
conflicting lists. Both questions must get the same position.

Use `binding.batches(code, task, seed, split)` or inspect a single task
with `python -m nsm.contrast --domains bind-lines --split probe --pairs --out nsm/out/shifts`.
All six tasks use one split per sorted pair of participant indices across
languages and seeds. The three splits have 682, 73 and 65 possible pairs
respectively. Individual names can recur. These tests measure new
combinations within the templates. Compare historical scores on their
original cells and report the new domains separately.

## Ownership and replay

[The core](../nsm/core/contrast/) exposes `families(domain, seed, split)`,
`render(code, family, surface_seed)` and `stream(code, domain, seed, split)`.
Use `journal.journals` for pack stories. A batch contains a family and
its rendered cases. For a case, `batch.family.members[case.member]` is
the trace with `facts`, `events`, `states` and an `answers` mapping keyed
by the frames in `case.queries`. Native pack traces retain the scene and
its page allocation. These objects can also feed a separate explanation
renderer. Training here uses direct answers only.

Keys group casts, nouns, wordings, turn subsets, translations and
interventions. They also collapse role reversals for transfers, reflected
domino rows, alternative durations at the same arrivals and continuations
of the same pack root. The key determines a stable digest and one split.
Transfers use the existing dialogue holdout. Panels reserve fixed symbol
sets for validation and probe across all tasks and languages. Binding
uses the digest of the shared participant key. For it and the remaining
domains the first 16 bits reserve 3/16 of keys. The last bit divides
those keys into valid and probe.

The return-order intervention replaces roughly a quarter of the belief
families in each split, including valid and probe. The same key still
belongs to the same split, but the prompts and questions can change.
For comparable belief scores, rescore both checkpoints on the same
saved prompts or generate both evaluations from the same revision.
The release's reserved names and scenes are filtered before use.

A case has only one story. Every query is a complete first turn with
that story. Ordinary domains also have a shuffled multi-turn sample per world. Independent
random streams choose the cast, mention order, phrases, question order
and depth. JSONL metadata such as `key`, `member`, `queries`, `arguments`
and `axis` stays out of the model input. The reader solves from the story
and current question only. It shares the language resources with the
writer, so a mistranslation common to both can still pass.

The `concepts` and `layer` fields use the same world-id mapping and
level calculation as the release. They describe the story and its
actual question set. The audit counts each concept once per standalone
prompt and records a histogram of levels. The figures belong to this
sample only. Adding fresh draws to the published totals would double
count some source narratives.

`audit.json` reports distinct keys, stories, first prompts, depths, answer
frequencies, changed and invariant edges, and first and last mention hits
for two-person name answers. `reduced_keys` also removes absolute time
or position offsets and collapses location identities in belief histories.
Logic counts distinct predicate assignments to one graph shape. These
counts measure data diversity. They cannot establish generalization or
exclude every lexical shortcut. `--inventory` lists applicable pack ids,
language gaps and every registered record kind. `related_only` marks a
similar operation with no native adapter. Fixed and uncovered kinds stay
visible when another record kind is added.

## Sample audit on 0.33.0

Before the addition of dependency, seed 7 drew 2,048 train keys in each of seven domains.
The six languages share these 14,336 keys. Counts below are per language.
The final column includes a multi-turn chat for each story. Across the
seven domains the sample touches 79 distinct concepts and primes per
language. The audit lists the identifiers for each domain.

| Domain | Reduced keys | Stories | Standalone questions | Chats |
|---|---:|---:|---:|---:|
| Transfer | 2,048 | 12,288 | 69,632 | 81,920 |
| Visit | 2,048 | 4,096 | 36,864 | 40,960 |
| Space | 2,045 | 8,192 | 49,152 | 57,344 |
| Circuit | 2,041 | 4,096 | 40,960 | 45,056 |
| Belief | 1,376 | 8,192 | 53,280 | 61,472 |
| Domino | 2,048 | 4,096 | 20,480 | 24,576 |
| Logic | 2,048 | 8,192 | 49,152 | 57,344 |
| Total | | 49,152 | 319,520 | 368,672 |

Across single questions in Ukrainian, each binary class occurred 2,048
times for execution, 8,192 for presence, 6,160 for knowledge and 2,048
for whether a domino fell. The three logic answers each occurred 16,384
times. Of 57,344 two-person name answers, choosing the first person
mentioned gave 28,718 hits and choosing the last gave 28,620. Numeric
answers can still be skewed. Drawing both propagation distances before
placing unrelated pieces reduced the frequency of two falling dominoes
from 1,718 to 991 of 4,096 cases. Allowing an object to return to a
previous location in longer histories increased distinct belief histories
from 560 to 1,376 after removing location identities. The two alternative
destinations remain unseen until the last move.

The inventory covers all splits. Each of the 146 pack ids supplied a
timeline in at least one language. The counts were 137 each in de, en,
pl and uk and 136 each in es and fr. French `float_sink` failed the
reserved-text filter. In each language 44 ids, including continuations,
had a native branch with a changed reply. The rest of the usable ids
are listed as `timeline_only`.

Of the 41 other record kinds, four share a solver directly, eleven have
a related operation, and fifteen are classified as lexical or fixed for
this pass. The remaining eleven have no adapter yet. They are calendar,
conversation, estimate, followup, form, program, shape, symbolic, talk,
translate and unknown. Sharing a solver covers only the subtask in the
domain table. For example, the mind adapter covers changes of location
and leaves unexpected box contents out.

## Training and evaluation

Run `python -m training.train training/configs/s.toml` or the usual
chat recipe. For six languages the standard path requests 5,358
batches, including 456 binding families with 6,144 chats,
1,638 panel families with 18,144 chats and 384
dependency families with 12,288 chats. Each dependency family
contributes eight stories with three standalone questions and
one multi-turn chat each. The trainer assigns a separate row to each new chat
and carries over batches that need more space. The actual order and
number delivered depend on the spare space after packing. Inspect
`dataset.contrast` in the run metadata. A control uses `--no-contrast`.

Each window reports how many pending families exceeded the remaining
token budget in `over_budget`. A deferred family can appear again in
later windows. The final report warns about each language/task below
quota and records the number of missing families in `shortfalls`.
This includes families that the packer never drew because it ran out
of rows. An empty `pending` list alone cannot certify full delivery.

Before panels, in a CPU capacity check using the 0.35.0 six-language tokenizer and
seed 0, the standard packer placed all 3,264 batches in ten windows of
12,000 synthetic 512-token rows each. Each row began with one separator.
The 85,072 chats used 10,857,903 spare positions including separators
and added 580,393 supervised tokens. Dependency contributed 1,331,365
positions and 75,391 targets. This measures the quota with ample space.
Actual training rows can have less room.

The earlier seven-domain CPU packing check on datasets 0.33.1 at seed 0 covered all main
epochs, access rotation, book placement and the planned skill positions
where applicable. Both recipes delivered all 2,880 batches. Matching
the SHA-256 of each JSONL line with multiplicity recovered the same
72,788 chats as the reference export, including 63,044 standalone
questions. The order differed because a batch can wait for space.

| Standard recipe | Main steps | Chat steps | Chats in main | Chats in the tail |
|---|---:|---:|---:|---:|
| `qwen3-s` | 123,983 | 0 | 72,788 | 0 |
| `qwen3-s-c-e10` | 29,784 | 1,489 | 69,226 | 3,562 |

Both used 9,823,600 previously empty positions and added 501,794
assistant targets. The chat tail kept its original 5,226,146 targets
and gained 22,391 of those new targets. The main rows retained their
original tokens. The check used the planned locations of skill rows
without running the adaptive skill optimizer. It measures data delivery
only. Other seeds and shorter schedules can give different counts.

### Fixed replay experiment

The separate fixed-budget profile and its CPU audit measure the cost
of replacing replay rows. Standard training leaves replay in place.
Use the training environment with the release's six-language chat tokenizer.
The following commands run on CPU without a model.

```bash
python -m training.contrast --chats nsm/out/family-train.jsonl --out nsm/out/family-cost.json
python -m training.audit_contrast --train nsm/out/family-train.jsonl --valid nsm/out/family-valid/pairs.jsonl --probe nsm/out/family-probe/pairs.jsonl --out nsm/out/ownership.json
python -m training.audit_dialogue --config training/configs/experiments/contrast/l-families.toml --out nsm/out/mixed
python -m training.audit_dialogue --config training/configs/experiments/contrast/l-families.toml --replay-control --out nsm/out/control
```

The [profile](../training/configs/experiments/contrast/l-families.toml) keeps ten text
epochs, access rotation, a 512-token context and 3,072 chat steps of 32
rows. `[chat.contrast]` requests 64 families per domain and language plus
32 journal batches per language. Training varies the domain seed across
languages to draw more situations. All streams obey the same ownership
rule. The CPU control keeps this profile's rotation and other settings
while leaving the contrast rows in replay. To train a control separately,
pass `--no-contrast` to the fixed-budget recipe.

The capacity check packs the requested records into an empty window.
The mixed audit also tokenizes the release, reconstructs the last rotated
epoch and runs the trainer's actual `chat_batches` through the final
shifted targets. Compare its contrast digest with the capacity check.
The training entry point is `training.train` with that profile.

On 0.33.0 at training seed 0, the mixed CPU run drew from 497,144 replay
candidates. It delivered 72,788 contrast chats including 63,044 standalone
questions. These occupied 19,912 of 98,304 rows and 9,843,512 tokens.
One overlong French journal batch was replaced. The contrast rows carried
501,794 supervised tokens out of 9,075,474 in the full chat phase. All
six rotations stayed inside their token budgets across all ten epochs.
The capacity check and mixed audit produced byte-identical contrast
JSONL with SHA-256 `4b22d0d77a06fa1140409f566e3c87083e866b331eb30109b0380eeeadf7aff3`.

| CPU audit, seed 0 | Chat steps | Supervised tokens | Chat preparation |
|---|---:|---:|---:|
| Replay control | 3,072 | 10,761,819 | 54.6 s |
| With families | 3,072 | 9,075,474 | 89.0 s |

The same rotated records and instruction counts were used in both runs.
The optional mix spent 20.26% of rows on 5.53% of supervised tokens.
Total supervision fell by 15.67%. Every standalone question repeats its
story to make the answer independent of chat history. Reduce `each` to
trade fewer complete families for more replay. The timings are single
local observations of packing, export and label checks after loading
the corpus. They exclude model execution and can vary with CPU load.

In this experiment, families replace eligible replay rows after other reserved rows
and before in-place instructions. A long chat rejects its whole batch.
A family has at most one chat on any row, even across languages. Both
the 14 million occupied-token cap including separators and the 50% row
cap are hard limits. Exceeding either stops the run. Only assistant
tokens including the end marker carry loss on these rows. The digest,
per-cell counts, rejected batches and delivered targets go to
`run.json` under `dataset.contrast`.

### Held-out pairs

The ownership audit verifies exported keys, prompts, stories, the
standalone counterpart of each follow-up and exact first-user-turn
overlap across splits with the release. Older release records have no
family keys. Reusing an old scenario as reading material remains possible.
Pair export samples up to one example per axis and change label per
batch, including mention and wording controls where applicable. Each
side starts a new chat. Use valid during development. For an existing
local final checkpoint the separate CPU scorer is

```bash
python -m training.check_contrast RUN_ID nsm/out/family-probe/pairs.jsonl --out nsm/out/pair-results.json
python -m training.check_contrast RUN_ID nsm/out/family-probe/equivalent.jsonl --out nsm/out/equivalent-results.json
```

Keep the extra axes in a separate report for comparisons across versions.
Compare `both / pairs` separately on changed and unchanged answers,
alongside `correct / (2 * pairs)` and the share of identical predictions.
The scorer requires exact text and an end marker. It counts a pair as
`over_budget` if either side lacks room for 80 generated tokens or its
answer would exhaust that allowance. No question is truncated.

Before the addition of dependency, at seed 7 with 32 batches per cell, the valid export contained 5,346
changed and 6,600 unchanged pairs. Probe had 5,370 changed and 6,646
unchanged pairs. All fit the 512-token check. The ownership audit
found no cross-split collisions in exported keys, stories or first
prompts, and none against the 530,311 release chats it checked by
first user turn. These are measurements of the data pipeline only.
