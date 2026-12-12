# Training data, described

[README](README.md) · **DATA** · [VERIFY](VERIFY.md) · [RESEARCH](RESEARCH.md) · [REPORT](REPORT.md)

This page describes exactly what the models in the reported runs were
trained on: how a record is generated, what its fields mean, how
splits/scales/headers/languages are chosen, and what each training
script's pool contains. Nothing here is prose summary of code that
says otherwise — where a number matters, the formula or file is named.
For the step-by-step way to regenerate and check every artifact, see
[VERIFY](VERIFY.md); for results, [REPORT](REPORT.md).

## 1. Anatomy of one record

A record is generated as a language-neutral **payload** (canonical
data: a digit sequence, an expression, parameters), an **answer**
computed from the payload by `cases.build`, and a **clause** — a
natural-language prompt in one language that prints the payload —
wrapped in one **header** shape. The same seed gives the same payload
in every language and header; only the words around the canonical data
change (`test_seeded_and_language_independent_shape`).

English, `md` header, case `insert_at`:

```text
# Insert a digit
Answer: In 8 1 0 0 5 5, insert ins=9 at position n=2.
< 8 9 1 0 0 5 5
```

Ukrainian, `chat` header, case `mul_table` (the same record shape the
chat arms train on; `<|im_start|>assistant` at the end is the
generation prompt, not content):

```text
<|im_start|>system
Відповідай лише результатом.<|im_end|>
<|im_start|>user
Порахуй: Добуток 8*9 — який?<|im_end|>
<|im_start|>assistant
72<|im_end|>
<|im_start|>assistant
```

Payload fields (`cases.build` returns `(payload, answer)`):

| field | meaning | used by |
|---|---|---|
| `seq`, `sep` | the symbol sequence and its separator/format (`" "`, `", "`, `"\n"`, `" - "`, `"bullet"`, `" -> "`, `"->"`, `"-->"`, `""`) | copy/mirror/reverse/edit/bracket-sequence cases |
| `expr` | canonical arithmetic expression text (`12*34`, `(3+4)*5`, `gcd(12,8)`, `2^7`, `12<<3`, `6!`) | compute cases |
| `value` | a single number the prompt refers to as `value=` | bases, primes, bits, Collatz |
| `n` | a position or term number, printed `n=` | nth/find-count via `target=`, progressions_nth, edits |
| `target` | the symbol to find/count/delete/after-insert, printed `target=` | find/count/edit cases |
| `ins` | the symbol to insert/substitute, printed `ins=` | edit cases |
| `k` | divisor for partitioning, printed `k=` | `partition` |
| `char` | one character, printed `char=` | `bytes_of_char` |
| `size`, `pos`, `moves` | ring size, start, net moves | ring cases |
| `balanced`, `prime` | truth values for localised yes/no answers | judge cases |

The `name=value` tokens (`n=`, `target=`, `ins=`, `value=`, `k=`,
`char=`, `pos=`, `moves=`, `sep=`) are deliberate canonical notation,
identical in all languages: they are part of the *data format*, like
the digits themselves, and they are what the validator parses
([§9](#9-the-validator-what-it-recomputes)).

**Canonical decomposed answer format** (used by `add_column`,
`sub_column`, `div_steps`, `binary_trace`, `powers_trace`,
`mul_large_scratch`): instead of answering with the bare result, the
answer is one fixed step-by-step skeleton — the same template for
every record of the skill, with only the numbers changing — e.g.
`58-24` answered as `58-24=50-20=30 ; 8-4=4 ; 58-24=34`, not `34`.
"Decomposed" = the computation is broken into small local steps
(tens, then units) that are written out as tokens instead of being
done invisibly in one forward step; "canonical" = the skeleton is
fixed by the generator (no free-form reasoning, no LLM), so it can
be recomputed and checked exactly (see §9). Screen result (§15):
decomposed variants learn where direct ones do not
(`sub_column` .95 learnable vs `sub_small` .13 not_at_budget).

## 2. Generation and seeds

All randomness flows through `random.Random` instances seeded from
strings/ints; there is no global RNG state and no `hash()` (Python's
hash randomization would break reproducibility — an early version of
`train_tiny.make_recs` used it; fixed to `zlib.crc32(case)`).

- `cases.make_record(case, lang, header, seed, split, scale)`:
  `rng = Random(f"sf:{case}:{seed}:{split}")`. The same `rng` stream
  draws, in order: the scale (if not given), the payload, the clause
  template and the intent frame. Same `(case, seed, split)` ⇒ same
  payload, clause choice and frame in every language (the template
  *lists* are parallel across languages by construction of
  `strings.yaml`).
- `cases.records(...)` / CLI: seeds `seed*100003 + i`.
- `train_tiny.make_recs(cases, n, seed, split)`: per case, record `i`
  uses seed `seed*7919 + i*31 + crc32(case) % 997`; language and header
  are drawn from a separate `Random(seed)` stream.
- `learnspeed.fresh_batch`: one `Random` per run phase; each record's
  seed is `rng.randrange(10**9)` (fresh records every batch — no fixed
  pool; see [VERIFY](VERIFY.md) step 7 for why v2 differs from v1).
- `gated`: pretrain stream `Random(50000+seed)`, target stream
  `Random(60000+seed)`, identical across arms.
- `transfer` / `digit_patch_train`: NSM rows shuffled with
  `Random(seed)`; symbolic records via `make_record` with
  `seed*31 + i`-style offsets (see each script).

`split` is part of the seed string, so train and test draws of the
same numeric seed are different records (checked by
`test_seeded_and_language_independent_shape` and audit step 4 in
[VERIFY](VERIFY.md)).

## 3. Clauses, frames, headers, languages

`strings.yaml` holds all language data, one record per language
(`en`, `uk`, `es`, `pl`); Python never branches on a language code.

- `titles[case]` — one short title per case per language.
- `clauses[case]` — 2–3 prompt templates per case per language, with
  `{seq}`/`{expr}`/`{n}`/`{target}`/`{ins}`/`{value}`/`{k}`/`{char}`/
  `{sep}`/`{ring}`/`{pos}`/`{moves}` slots filled from the payload.
  This is where formulation variety lives.
- `intents[intent]` — generic frames per language (`repeat`, `reverse`,
  `compute`, `continue`, `list`, `judge`, `bare`, `chat`), each a list
  of 1–3 templates with one `{data}` slot; the clause is plugged into
  a frame, multiplying surface variety without multiplying data files.
  Case → intent mapping is in `CASES` (catalogue in [§8](#8-case-catalogue)).
- `answers.yes/no`, `chat_system` — localised judge answers and the
  chat system line.

Header shapes (`cases.header_lines` / `render`), applied to the clause
and answer:

| header | shape |
|---|---|
| `md` | `# {title}` line, then clause, then `< {answer}` |
| `hash` | `#{title-without-spaces}`, then clause, then `< {answer}` |
| `plain` | `{title}`, then clause, then `< {answer}` |
| `caps` | `{TITLE.upper()}`, then clause, then `< {answer}` |
| `chat` | ChatML blocks: optional system, user clause, assistant answer, trailing `<|im_start|>assistant` generation prompt |
| `chat_think` | like `chat`, but trace-case answers are split into `<think>steps</think>` + final result inside the one assistant turn (task/thinking/answer); non-trace cases render as plain `chat` |

`ring_multiturn` under `chat` is genuinely multi-turn: user ring/start,
then alternating `move ±1` user turns and position answers (see
`cases.ring_turns`); under other headers it collapses to one canonical
clause line. `prompt_of(record)` returns the exact text a model reads
before producing the answer, for every header — training and
evaluation both consume it, so what is measured is what was trained.

Naturalness caveat, inherited from the main corpus's own open
questions: uk/es/pl templates are mechanically consistent but were not
native-speaker checked.

## 4. Scales (lengths)

Every case builder takes `scale ∈ {small, medium, long, extrapolate}`
and maps it to lengths via `len_for(scale, small, med, long, extra)`
(e.g. `copy_digits`: 4/8/16/32 symbols; `add_ones_long`: 12/24/48/96
ones; `count_up`: up to 5/12/30/64). If the caller does not fix the
scale, `scales_for` draws it: train — small/medium/long at weights
5/3/1 (long examples are priming for length generalisation, §3 of
[RESEARCH](RESEARCH.md)); test — small/medium/long/extrapolate at
3/3/2/2. Test results are always reported **by scale**, because the
length cliff was the sharpest boundary found (REPORT §4.4).

Context budget: records are byte-length checked in
`test_records_fit_a_small_context` (extrapolate records ≤ 512 UTF-8
bytes). Under the corpus BPE the probe (REPORT §3) estimates ~249
spaced digits fit a 512-token copy record; generated extrapolate
records stay well below that.

## 5. Splits and held-out combinations

`split ∈ {train, test}` is part of generation, not a post-hoc shuffle.

- Infinite universes (random sequences, large operands): train/test
  differ by seed namespace only.
- Finite universes: a combination is **held out** (test-only) when
  `zlib.crc32(key) % 5 == 0`, keyed by the canonical expression
  (`mul_table`, `div_floor`, `div_mod`, `add_small`, `sub_small`,
  `mul_as_add`, `powers_small`, `gcd_small` — enforced via
  `cases.draw`, which raises rather than silently falling back).
  Train never shows held-out combinations; test shows only them.
  This is the main corpus's `probe` idea at case scale.
- Known exception: `compare_vals` has no held-out enforcement (its
  universe is large but small-scale draws collide by chance — audit
  measured 108/400 overlap at small scales; RESULTS for that case
  should be read as memorisation-inclusive). `is_prime` has no `expr`
  key by construction.

## 6. Sequence formats and their token costs

Measured with the corpus BPE (`probe_tokenizer.py`,
`results/probe_tokenizer.json`; patched column from
`digit_patch.py`, REPORT §10):

| format | tokens/element (orig) | example |
|---|---:|---|
| space | 1.0 | `1 2 3` |
| comma / comma+space | 1.9 | `1, 2, 3` |
| newline | 1.9 | one element per line |
| dash inline | 1.9 | `1 - 2 - 3` |
| bullet lines | 2.9 | `- 1␊- 2` |
| numbered lines | 3.9 | `1. 1␊2. 2` (ambiguous for digits) |
| arrow tight `->` / `-->` | 2.8–2.9 | `1->2->3`, `1-->2` |
| arrow spaced ` -> ` | 2.8–2.9 | `1 -> 2 -> 3` |
| arrow long spaced ` --> ` | 3.7–3.8 | spaces break the `--` merge |

Space is the only 1.0 format (the space merges into the following
digit token); every other separator is a token of its own. Formats are
experimental factors, not styles: `copy_spaced`, `copy_comma`,
`copy_newline`, `copy_dash`, `copy_bullet`, `copy_arrow`,
`copy_arrow_tight`, `copy_arrow_long`, `copy_packed` (no separator —
digits merge under BPE, which is the point of the case).

## 7. Training pools: what each script actually feeds

| script | data source | records | encoding | loss | reported run shape |
|---|---|---|---|---|---|
| `train_tiny` (matrix) | `make_recs`: all selected cases, random lang/header per record | pool = cases × `--n-per-case` (160), *fixed* pool reused every epoch | UTF-8 bytes, vocab 259 (`PAD/BOS/EOS` + bytes); `[BOS] prompt answer [EOS]` | answer tokens only (default) or all | shuffled: 900 steps × batch 64; staged: 300/level cumulative; eval: fixed test pool (`seed+777`), 12/case, by scale |
| `learnspeed` (v2) | fresh record per batch element, en only, md/chat, small+medium train scales | unbounded stream (no pool) | same byte encoding | answer only | pretrain 150 + target 300 steps, batch 64, checkpoints every 50; test: 32 records × {small, medium, long} fixed seeds |
| `gated` (v3) | as learnspeed, target `nth_symbol` | fresh stream | same | answer only | pretrain chunks of 50 until prereq test content ≥ 0.7 (cap 1000; reached 450), matched-scrambled control at same steps, target 400 |
| `transfer` | `datasets/en/records.yaml` types arithmetic/numbers/sequence/spelling/words + optional symbolic pretrain pool (96/case byte records) | train sample 4,000 NSM records | UTF-8 bytes | all tokens (LM) for NSM; answer-only for symbolic phase | 900 total steps split 0/300 symbolic; eval on filtered valid rows (≤300) |
| `digit_patch_train` | NSM en train sample (all types) + symbolic en records (md/plain), or symbolic-only with `--nsm 0` | 6,000 + 250/case (16 cases), or 400/case symbolic-only | BPE: original or patched tokenizer, truncate 256 tokens | all tokens (LM) | 600–800 steps × batch 32, 3XS-class Qwen3 from `training.model.build` |
| `learnable` (screen, REPORT §13/§15) | one case at a time: fixed pool of 192 en/md train records (768 in the pool-size probe), test 24 en/md medium records | 192 unique records/case, sampled with replacement | UTF-8 bytes | answer only | checkpoints at 10/30/90/270 repetitions (steps 15/45/135/405 × batch 128); sizes S d128×4, L d192×5 — see `results/learnable_summary.md` and `results/learnable_pool768.json` |
| `audit`, `probe_tokenizer`, `digit_patch` (probe part) | — | — | — | — | no training |

Common conventions: records are truncated at the model's context
(byte model 512, BPE pilot 256); padding token id is 0 / EOS id;
`prompt_of` defines the train/test boundary identically in training
and evaluation; evaluation is teacher-forced exact-answer +
token/content accuracy unless a script says `free_exact`
(greedy generation, learnspeed final checkpoint only).

### How accuracy is counted (learnability screen)

The screen's sets are small by design and must be read as such:
**train pool 192 unique records** (en/md; `--pool` to change),
**test 24 held-out records** (en/md, medium scale, fresh seeds —
`--test-n` to change; 128 in the large-pool rerun), plus a
24-record readout of pool records for the memorisation gap.
Accuracy is **teacher-forced**: the model reads the true prompt and
the true answer prefix, and we score its next-token predictions on
the answer part only.

- **content accuracy** — pooled over all test records: correct
  answer tokens / all answer tokens, counting only *content* bytes
  (alphanumeric or `+-*/%()<>^!|`); spaces, commas and EOS excluded,
  so separator guessing cannot inflate it. Denominator for 24
  records ≈ 24 × (answer content tokens) — hundreds of tokens, so
  content accuracy is much finer-grained than exact accuracy.
- **exact accuracy** — fraction of test records with *every* answer
  token correct; at 24 records one record = 4.2 percentage points.

Known limitation, addressed by the large-pool protocol (REPORT
§19): a fixed 192-record pool repeated for hundreds of epochs
measures memorisation alongside learning. Where the generator is
unbounded (random sequences, large operand ranges), a maximal
fresh pool (8,192 records, ≤6.3 epochs at the same sample budget)
is the cleaner measurement; finite universes (times table, byte
values of one character, …) are capped by their combination count
regardless of pool size.

## 8. Case catalogue

Generated from `cases.CASES` + `cases.DESCRIBE` by `catalogue.py`
(run it after adding a case; `test_every_case_is_described` enforces
coverage). Levels and needs are the *hypothesised* graph tested in
REPORT §9 — not established prerequisites. The visual full listing —
every case with an example record and its build counts (records,
unique texts, unique payloads in the defined 38,880-record build) —
is [CATALOGUE.md](CATALOGUE.md), generated by `build_catalogue.py`.

<!-- catalogue:start -->
| case | level | what it asks | prompt intent | needs (hypothesised) |
|---|---|---|---|---|
| `copy_spaced` | L0 | copy a random symbol sequence, symbols separated by spaces | repeat | — |
| `copy_comma` | L0 | copy a digit sequence separated by commas | repeat | — |
| `copy_digits` | L0 | copy a digit sequence separated by spaces | repeat | — |
| `copy_letters` | L0 | copy a letter sequence separated by spaces | repeat | — |
| `copy_packed` | L0 | copy a number written without separators | repeat | — |
| `copy_newline` | L0 | copy digits, one per line | repeat | `copy_digits` |
| `copy_dash` | L0 | copy digits separated by dashes | repeat | `copy_digits` |
| `copy_bullet` | L0 | copy a bullet list of digits | repeat | `copy_newline` |
| `copy_arrow` | L0 | copy digits joined by spaced arrows -> | repeat | `copy_dash` |
| `copy_arrow_tight` | L0 | copy digits joined by tight arrows -> | repeat | `copy_dash` |
| `copy_arrow_long` | L0 | copy digits joined by long arrows --> | repeat | `copy_arrow_tight` |
| `mirror_digits` | L0 | write the digits, then the same digits backwards | repeat | `copy_digits` |
| `reverse_seq` | L0 | write the digits backwards | reverse | `copy_digits` |
| `count_up` | L0 | write the counting sequence 1..n in the named separator | list | `copy_digits` |
| `continue_count` | L0 | continue a counting sequence by one or two | continue | `count_up` |
| `nth_symbol` | L0 | give the symbol at position n of a sequence | bare | `copy_spaced`, `count_up` |
| `nth_indexed` | L0 | nth symbol of a sequence with printed indices | bare | `nth_symbol`, `copy_spaced` |
| `insert_at_indexed` | L0 | insert into an indexed sequence at position n | list | `insert_at`, `nth_indexed` |
| `find_symbol` | L0 | give the first position of a target symbol | bare | `copy_spaced` |
| `count_symbol` | L0 | count occurrences of a target symbol | bare | `copy_spaced`, `count_up` |
| `bytes_of_char` | L0 | give the UTF-8 bytes of a character as decimal values | list | `copy_digits` |
| `insert_at` | L0 | insert a given digit at a given position | list | `copy_spaced`, `nth_symbol`, `count_up` |
| `delete_at` | L0 | delete the digit at a given position | list | `nth_symbol` |
| `replace_at` | L0 | replace the digit at a given position | list | `nth_symbol`, `copy_spaced` |
| `swap_at` | L0 | swap positions n and n+1 | list | `nth_symbol`, `copy_spaced` |
| `duplicate_each` | L0 | write every digit twice in a row | list | `copy_spaced` |
| `paren_depth` | L1 | deepest bracket nesting depth | compute | `paren_balance` |
| `copy_bytes` | L0 | copy a comma list of byte values (0-255) | repeat | `copy_digits`, `copy_comma` |
| `add_ones` | L1 | add ones, sum of at most 10 | compute | `count_up`, `continue_count` |
| `add_ones_long` | L1 | add a long run of ones (length-scaled) | compute | `add_ones` |
| `add_small` | L1 | add 2-3 small numbers, sum at most 10 | compute | `add_ones` |
| `add_100` | L1 | add 2-3 numbers, sum at most 100 | compute | `add_small` |
| `sub_small` | L1 | subtract, result non-negative | compute | `add_small`, `compare_vals` |
| `mixed_addsub` | L1 | mixed + and - chain, left to right | compute | `add_100`, `sub_small` |
| `compare_vals` | L1 | which of two numbers is greater | compute | `count_up` |
| `paren_eval` | L1 | evaluate an expression with one bracket pair | compute | `mixed_addsub`, `mul_table`, `paren_depth` |
| `paren_balance` | L1 | are the brackets in a bracket string balanced (yes/no) | judge | `copy_comma` |
| `mul_table` | L1 | multiplication table, one pair | compute | `add_small` |
| `mul_as_add` | L1 | rewrite a product as a sum of equal parts | compute | `add_ones_long`, `mul_table` |
| `cyclic_next` | L1 | next symbol of a repeating group | continue | `nth_symbol`, `count_up` |
| `insert_between_all` | L1 | insert a digit between every pair of neighbours | list | `insert_at`, `copy_spaced` |
| `insert_after_target` | L1 | insert a digit after every occurrence of a target | list | `insert_at`, `find_symbol` |
| `insert_after_marked` | L1 | mark target positions, then insert after each | list | `insert_after_target`, `find_symbol` |
| `delete_all_target` | L1 | delete every occurrence of a target digit | list | `delete_at`, `count_symbol` |
| `paren_expr_balance` | L1 | are the brackets in a full expression balanced (yes/no) | judge | `paren_balance`, `paren_depth` |
| `paren_complete` | L1 | append the missing closing brackets to an expression prefix | list | `paren_depth` |
| `div_floor` | L2 | integer division quotient | compute | `mul_table`, `sub_small` |
| `div_steps` | L2 | division with quotient-remainder trace | compute | `div_floor`, `sub_small` |
| `binary_trace` | L2 | decimal to binary by repeated halving, remainders shown | list | `binary_enc`, `div_mod` |
| `powers_trace` | L2 | power by repeated multiplication steps | compute | `powers_small`, `mul_table` |
| `div_mod` | L2 | division remainder | compute | `mul_table`, `div_floor` |
| `binary_enc` | L2 | decimal to binary, bits space-separated | list | `div_mod`, `partition` |
| `binary_dec` | L2 | binary bits to decimal | list | `copy_digits` |
| `hex_enc` | L2 | decimal to hexadecimal | list | `div_mod` |
| `oct_enc` | L2 | decimal to octal | list | `div_mod` |
| `hex_dec` | L2 | hexadecimal to decimal | list | `copy_letters` |
| `mul_tens` | L2 | multiply by ten, a hundred, or a round number | compute | `mul_table`, `count_up` |
| `powers_two` | L2 | value of 2^k | list | `mul_table` |
| `powers_small` | L2 | value of a^b, small base and exponent | compute | `mul_table` |
| `primes_list` | L2 | list all primes up to a bound | list | `div_mod` |
| `is_prime` | L2 | is the number prime (yes/no) | judge | `div_mod`, `primes_list` |
| `partition` | L2 | split numbers into divisible-by-k and the rest | list | `div_mod` |
| `sort_seq` | L2 | sort numbers ascending | list | `compare_vals` |
| `digit_sum` | L2 | sum of the digits of a sequence | compute | `add_small` |
| `digit_prod` | L2 | product of the digits of a sequence | compute | `mul_table` |
| `mul_large` | L3 | large multiplication, direct answer | compute | `mul_table`, `add_100` |
| `mul_large_scratch` | L3 | large multiplication with partial products | compute | `mul_as_add`, `add_100` |
| `add_column` | L3 | two-digit addition step by step (tens, then units) | compute | `add_100` |
| `sub_column` | L3 | subtraction step by step, tens then units (no borrow) | compute | `sub_small`, `add_column` |
| `precedence_expr` | L3 | evaluate with multiplication before addition | compute | `mul_table`, `mixed_addsub` |
| `paren_expr` | L3 | evaluate a nested-bracket expression | compute | `paren_eval`, `precedence_expr`, `paren_complete` |
| `bits_bytes` | L3 | bit length of a number (no leading zeros) | compute | `binary_enc`, `powers_two` |
| `shift_byte` | L3 | left/right shift inside one byte (mask 255) | compute | `bits_bytes` |
| `progressions_next` | L3 | next term of an arithmetic or geometric progression | continue | `add_small`, `mul_table` |
| `progressions_nth` | L3 | the n-th term of a progression | compute | `progressions_next`, `mul_table` |
| `gcd_small` | L3 | greatest common divisor | compute | `div_mod`, `primes_list` |
| `paren_fix_position` | L2 | one bracket is flipped; give its position | compute | `paren_depth`, `paren_complete` |
| `ring_direct` | L4 | position on a ring after a net move | compute | `nth_symbol`, `cyclic_next` |
| `ring_multiturn` | L4 | ring walker as multi-turn chat, one step per turn | chat | `ring_direct` |
| `factorial_val` | L4 | factorial value | compute | `mul_table` |
| `collatz_steps` | L4 | Collatz steps from n to 1 | compute | `partition`, `div_mod` |
<!-- catalogue:end -->

## 9. The validator: what it recomputes

`cases.verify(record)` re-renders the record, splits prompt/answer by
header shape, and recomputes the expected answer **from the prompt
text alone** (`solve_from_text`), then compares strings. Families:

- expression cases: the canonical expression is extracted
  (`_expr_token` / balanced-candidate search) and evaluated with a
  restricted AST evaluator (`+ - * // % **`, parentheses, `gcd()`,
  factorial `!`, shifts, `?` comparison) — never `eval` on raw text;
- sequence cases: digit/symbol runs are extracted by token-shape
  matchers (`_seqs_in`, `_digit_seqs_in` — number-token runs only, so
  one-letter words like «У»/«y» before the data cannot join the run);
- edit cases: seq + `n=`/`target=`/`ins=` are parsed and the edit is
  re-applied;
- bracket cases: depth/completion/fix are recomputed by scanning or
  brute-force single-flip search (generation guarantees uniqueness);
- judge cases (`paren_balance`, `paren_expr_balance`, `is_prime`):
  truth is recomputed from the payload the text prints (the bracket
  string / the number) and compared to the localised yes/no;
- scratch cases (`mul_large_scratch`, `add_column`): the final
  `=value` of the step chain must equal the evaluated expression.

Known validator limits, stated plainly: `continue_count` may ask for
two numbers and verification accepts that prefix; canonical tokens
(`n=` etc.) are notation, so "from the text alone" means from the
text including its notation, exactly as a reader of the record would
read it. The full-corpus equivalent is `nsm.validate`; this validator
is experiment-local because the experiment must not touch `nsm/`.

## 10. Provenance of reported numbers

Every number in REPORT.md traces to an artifact in `results/` produced
by the command named in [VERIFY](VERIFY.md)'s traceability table.
Regenerating them in order reproduces the report; the audit
(`results/audit.json`) records the v1 defects and their fixes so the
superseded v1 numbers can be told apart from the corrected ones.
