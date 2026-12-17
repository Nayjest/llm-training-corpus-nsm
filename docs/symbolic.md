# Symbolic records: symbols as written, in four categories

`symbolic` (`nsm/core/symbolic.py`) is one record type with 27 kinds in
four categories ordered by complexity. Every record is a short
dialogue — one task asked, one answer — in the corpus's own `>`/`<`
shape, so `nsm.chat` renders it as chat messages unchanged. The same
problem is told in English, Ukrainian, Spanish and Polish: the
canonical data (digits, an expression, `n=`/`ins=`/`target=`/
`value=`/`char=` notation) is identical in every language, only the
words around it change, in two clause variants and three intent
frames per kind (`grammar.yaml`, `symbolic.asks`/`symbolic.clauses`).

```text
> Repeat exactly: The digits are 9 1 0 2.
< 9 1 0 2.

> Повтори точно: Цифри такі: 9 1 0 2.
< 9 1 0 2.

> Compute: Subtract step by step, tens then units: 27-15.
< 27-15=20-10=10 ; 7-5=2 ; 27-15=12.

> Write: value=21 in binary by repeated halving, showing each remainder.
< 21 r1 ; 10 r0 ; 5 r1 ; 2 r0 ; 1 r1 ; = 1 0 1 0 1.
```

## Categories and levels

| category | level | kinds |
|---|---|---|
| sequences | L0 | `copy_digits`, `copy_newline`, `copy_arrow`, `mirror_digits`, `reverse_seq`, `count_up`, `continue_count`, `duplicate_each` |
| sequences | L1 | `nth_symbol`, `find_symbol`, `insert_at`, `insert_between_all` |
| calc | L2 | `add_column`, `sub_column`, `div_steps`, `mul_as_add`, `binary_trace`, `powers_trace` |
| numbers | L2 | `binary_dec`, `powers_two`, `bytes_of_char` |
| numbers | L3 | `is_prime`, `gcd_small` |
| brackets | L1 | `paren_depth`, `paren_expr_balance` |
| brackets | L2 | `paren_complete`, `paren_fix_position` |

40 records per kind per language (1,080 per language). Answers for
calc kinds are *canonical decomposed formats*: one fixed step
skeleton per kind (tens then units; guess-multiply-subtract;
halve-and-show-the-remainder), so the computation is written out as
checkable steps instead of one invisible leap to the result.

## Sequence formats and their token costs

Measured under the corpus BPE (`training/tokenizers/bpe8k-d0.1.0`),
tokens per element for a digit sequence:

| format | tokens/element | note |
|---|---:|---|
| space | 1.0 | the space merges into the following digit token |
| comma | 1.9 | separator is its own token |
| newline | 1.9 | one element per line; boundaries structural |
| dash (`1 - 2 - 3`) | 1.9 | |
| arrows (`1 -> 2 -> 3`, `1-->2`) | 2.8 | no `->` token exists; `-`/`>` stay separate |
| bullet lines | 2.9 | markdown list |

Packed digits merge under BPE (`1234567890` → `12|45|6|7|8|9|0`);
the experiment's no-digit-merge tokenizer patch (removing the 97
merges that produce multi-digit tokens) costs +0.39% tokens on NSM
text and is evaluated in the experiment report — it is not adopted
here, so packed forms are not used by these kinds.

## Trainability (from the learnability screen)

Each kind was screened alone (fixed 192-record pool, held-out test,
content accuracy; S ≈ 0.9M and L ≈ 2.4M byte-level models) in the
symbolic-foundations experiment (PR #289). Best held-out content
accuracy, S/L; *learnable* ≥ 0.8, *partial* ≥ 0.5:

| kind | S | L | | kind | S | L |
|---|---:|---:|---|---|---:|--:|
| copy_digits | 1.00 | 1.00 | | add_column | .87 | .87 |
| copy_newline | .98 | .94 | | sub_column | .95 | .95 |
| copy_arrow | 1.00 | .69 | | div_steps | .79 | .81 |
| mirror_digits | .86 | .85 | | mul_as_add | .99 | .99 |
| reverse_seq | .90 | .90 | | binary_trace | .79 | .79 |
| count_up | 1.00 | 1.00 | | powers_trace | .76 | .75 |
| continue_count | .75 | .75 | | binary_dec | .43 | .44 |
| duplicate_each | .64 | .60 | | powers_two | .93 | .89 |
| nth_symbol | .25 | .29 | | bytes_of_char | .97 | 1.00 |
| find_symbol | .23 | .27 | | is_prime | .94 | .96 |
| insert_at | .29 | .32 | | gcd_small | .69 | .69 |
| insert_between_all | .90 | .93 | | paren_depth | .83 | .58 |
| | | | | paren_expr_balance | .97 | .87 |
| | | | | paren_complete | .76 | .76 |
| | | | | paren_fix_position | .81 | .87 |

Reading: copying, bracket judgements, and decomposed calculations
train well; positional retrieval (`nth_symbol`, `find_symbol`,
`insert_at`) does not at this budget on either size — those kinds
are kept as the sequence-literacy core, with the trace forms doing
the heavy lifting in calc. Direct-answer siblings that did not
train (`add_small`, `mul_large`, `hex_enc`) and positional scaffolds
that failed (`nth_indexed`, `insert_after_marked`) stayed in the
experiment only.

A caveat on these numbers: a 192-record pool is too small to learn an
algorithm from. The [skill-unlock experiment](../experiments/skill_unlock/README.md)
trains 3×3 multiplication with the same model size. With 192 unique
records it stays at 1–2% after 6,000 steps. With 1,024 records, or
fresh ones, it reaches 90% in 500–750 steps. So "does not train" in
this table means "does not train from 192 records". It is not a limit
of the model. The same experiment finds that prerequisite skills do
transfer when they share the target's notation.

## Benchmark

`bench/cases/<lang>.yaml` carries ten `symbolic_*` cases per language
(fresh numbers, the corpus's own answer as the first `expect`
phrase): copy, mirror, insert, column subtraction trace, division
trace, binary by halving, bracket completion, gcd, primality, UTF-8
bytes — scored per skill (`symbolic_sequences`, `symbolic_calc`,
`symbolic_numbers`, `symbolic_brackets`) by `bench/run.py`. Their
wording enters train with the symbolic datasets rebuild, so
`bench/run.py --check` is meaningful only against rebuilt datasets.

## First trained model (datasets 0.11.0)

`2026-12-12_qwen3-2xs_d0.11.0_s0` — qwen3-2xs (2.3M), seed 0, trained
on vast.ai (RTX 3090, $0.03, 449 s) on datasets 0.11.0, the first
release containing symbolic records. Valid bpc 0.216, valid answers
75.5%, probe answers 71.9%; bench 133/327 overall. Within the same
run, symbolic answers score 63/205 (30.7%) on valid — alongside
arithmetic 16.3%, numbers 36.2%, sequence 16.7%, spelling 22.3% — so
the new type sits in the corpus's existing range rather than
dragging it; cross-version comparisons (older 2xs runs are on
datasets 0.1.0, a different corpus and tokenizer) are not meaningful
beyond that. On the symbolic bench cases the model scores 0/40:
it has learned the trace *formats* (it starts column subtractions
and halving traces in the right skeleton) but slips on the digit
execution (`63-21=60-20=20`, truncated binary traces) — consistent
with the screen's partial verdicts for these families at this size
and budget.

The S-sized run (`2026-12-13_qwen3-s_d0.11.0_s0`, 8.9M, vast.ai
$0.06, 972 s) is a different picture: valid bpc 0.184 / answers
84.0%, probe 80.7%, bench 154/327 — and on symbolic records proper,
valid answers 149/205 (72.7%, against xs's 30.7%) with symbolic
bench cases at 17/40 (brackets 4/4, calc 5/12, numbers 4/12,
sequences 4/12; copy, column-subtraction traces, bracket completion
and primality pass in every language). Size, which the screen
showed helping nothing at fixed small budgets, matters at corpus
scale once the format is in the data — the digit execution that
failed at 2.3M mostly holds at 8.9M.

The largest run (`2026-12-13_qwen3-m_d0.11.0_s0`, 17.3M, vast.ai
$0.09, 1,396 s) continues the scaling: valid bpc 0.182 / answers
86.1%, probe 82.3%, bench 162/327 overall, and symbolic valid
answers at 174/205 (84.9%) — xs 30.7% → S 72.7% → M 84.9% is the
cleanest size gradient in the run table, on exactly the records
this type added. Fresh-number bench cases do not follow, though:
16/40 (calc 7/12, sequences 4/12, numbers 3/12, brackets 2/4),
statistically the S result — valid records come from the
generator's own distribution, bench numbers are outside its draws,
and exact-trace matching is unforgiving (the recurring `6*7=47`
slip in division traces at both S and M). Talking to any of them, from
a checkout with its checkpoints (`training/checkpoints/`, not
committed; `--fresh` makes every message a new conversation):

```
python -m training.chat 2026-12-12_qwen3-2xs_d0.11.0_s0 --fresh
python -m training.chat 2026-12-13_qwen3-s_d0.11.0_s0 --fresh
python -m training.chat 2026-12-13_qwen3-m_d0.11.0_s0 --fresh
```

These runs read only the corpus format, so `training.chat` asks them in
it. The same models after a chat phase (`python -m training.chat_phase`,
see [training/README.md](../training/README.md#layouts-and-the-chat-phase))
answer in the chat template:

```
python -m training.chat 2026-12-17_qwen3-s-chat_d0.11.0_s0 --fresh
python -m training.chat 2026-12-17_qwen3-m-chat_d0.11.0_s0 --fresh
```

## Do they help the rest of the corpus?

Not at the corpus's scale. Fifteen `qwen3-s` runs on datasets 0.11.0
compared the records left out, mixed in as released (0.87% of the
tokens), read first, mixed in six times as often (5.0%), and as many
read first until learned, at equal steps
([training/foundations](../training/foundations/README.md)). Mixed in,
they neither speed up nor slow down the learning of the other records
measurably; read first, they give a head start worth about as much as
the same tokens of plain text, which washes out by step 3,000; at 5.0%
they cost the other records about twice their share, and more when
read first: a model that has learned them first (90% right) learns
plain text no faster for it and forgets them within 200 steps. What
they teach is their own tasks: symbolic valid answers 75% at 0.87%, 99%
at 5.0%.

## Pack documentation metadata

Story packs carry an optional `docs:` field in their header record
(`- pack: <name>` / `about:` / `docs:`), naming the page under
`docs/` that documents the pack's scenarios (all packs currently
point at `scenarios.md`, the scenario catalogue). The web explorer
uses it: the Packs page links each pack's documentation, and the
Datasets page links `symbolic` records to this page. The loader
(`nsm.core.plan`) accepts `docs` in a header and rejects any other
unknown header key as before.

## See also

[Record types](records.md#symbolic) · [Verification](verification.md)
(`symbolic` checker row) · the experiment and its full logs, charts
and screen data: PR #289 (`experiments/symbolic_foundations/` there).
