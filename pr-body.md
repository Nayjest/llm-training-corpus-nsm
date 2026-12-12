## What

Adopts the worthwhile subset of the symbolic-foundations experiment (branch `exp/symbolic-foundations`, PR #289) into the main corpus as one new record type, `symbolic`: short natural dialogues (`>`/`<`, converted to chat messages by `nsm.chat` unchanged) in all four languages, organised in four categories by complexity:

- **sequences** (L0–L1): copy digits spaced / per line / joined by arrows, mirror, reverse, count up, continue counting, double every digit, the digit at a place, where a digit first comes, insert a digit, insert between every pair;
- **calc** (L2): column addition and subtraction, division with its quotient/remainder trace, multiplication as repeated addition, binary by repeated halving, powers by repeated multiplication — canonical decomposed formats (one fixed step skeleton, e.g. `58-24=50-20=30 ; 8-4=4 ; 58-24=34`);
- **numbers** (L2–L3): read binary back, powers of two, primality, greatest common divisor, UTF-8 bytes of a character;
- **brackets** (L1–L2): nesting depth, balanced or not, completing an expression's brackets, the place of the one flipped bracket.

27 kinds × 40 records = 1,080 records per language. Wording: explanatory task clauses in two variants per kind per language under intent frames (`symbolic.asks`/`symbolic.clauses` in each `grammar.yaml`), with identical canonical notation (`n=`, `ins=`, `target=`, `value=`, `char=`, `sep=`) in every language.

## Selection basis (from the experiment's learnability screen)

Adopted: families a small model could learn from these exercises alone, or whose decomposed form could (column traces: `sub_small` .13 → `sub_column` .95; `div_steps`, `binary_trace`, `powers_trace` reach partial/learnable where direct forms did not). Left out: direct-answer families that did not train (`add_small`, `mul_large`, `hex_enc`), families the corpus already tells in words (ones and small sums in `arithmetic`, powers in `numbers`, progressions in `sequence`), and positional variants whose scaffolds failed (`nth_indexed`, `insert_after_marked`) — those stay experiment-only. Experiment evidence and limits: PR #289, `experiments/symbolic_foundations/REPORT.md` §13/§15/§17.

## Examples (real output, same records in en and uk)

```text
> Repeat exactly: The digits are 9 1 0 2.
< 9 1 0 2.

> Compute: Subtract step by step, tens then units: 27-15.
< 27-15=20-10=10 ; 7-5=2 ; 27-15=12.

> Write: value=21 in binary by repeated halving, showing each remainder.
< 21 r1 ; 10 r0 ; 5 r1 ; 2 r0 ; 1 r1 ; = 1 0 1 0 1.
```

```text
> Повтори точно: Цифри такі: 9 1 0 2.
< 9 1 0 2.

> Порахуй: Відніми покроково, десятки, потім одиниці: 27-15.
< 27-15=20-10=10 ; 7-5=2 ; 27-15=12.

> Запиши: value=21 у двійковій системі поділом навпіл, із кожною остачею.
< 21 r1 ; 10 r0 ; 5 r1 ; 2 r0 ; 1 r1 ; = 1 0 1 0 1.
```

## Integration points (per docs/extending.md)

`nsm/core/symbolic.py` (generator + `read_question` recomputation), `kinds.ONE_PASS`, `Language.symbolic` grammar field, `symbolic:` sections in all four `grammar.yaml`, concept world ids + `symbolic_ids`, audit check `symbolics`, validator check `symbolics` (`nsm.validate` re-derives every answer from the question text), release size row, `nsm/test_symbolic.py`, README/docs records + verification rows, regenerated concept pictures/tables.

## Checks

- `python -m unittest nsm.test_symbolic nsm.test_kinds` — pass (validator round-trips every record in all four languages).
- `NSM_RELEASE_PENDING=1 python -m nsm.check --fast` — **all 46 steps passed** (524 unittests OK).
- Code-only PR per repo workflow: `datasets/` unchanged; the datasets rebuild is a separate follow-up PR after merge (with CHANGELOG version bump).
