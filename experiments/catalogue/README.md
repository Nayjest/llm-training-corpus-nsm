# Catalogue: the pilot's 81 skills under the recipe

Plan items 1–3 of [experiments/README.md](../README.md). The
symbolic-foundations pilot (PR #289) defined 81 skills on five levels.
They run from copying and counting through small arithmetic, brackets,
bases and division to composition and iteration. Its screen called 37
of them "not learnable at budget", and found that prerequisites barely
help. The skill-unlock experiments then found that the pilot's setup,
not the model, explained most of that ([F1–F5](../README.md#key-findings)).
This folder retrains all 81 skills with the fixes, so that the
conclusions rest on the whole catalogue and not on multiplication alone.

- **C1, each skill alone** ([`run.py`](run.py)): which skills a 0.8M
  model learns, how fast, and how much the notation and the surface
  cost.
- **C2, transfer edges** ([`transfer.py`](transfer.py)): do the
  pilot's prerequisites make a skill learn faster than from scratch,
  and than scrambled prerequisites?
- **C3, one model for all skills** ([`mix.py`](mix.py)): does the order
  of skills (uniform, mastery-gated, gated by the prerequisite graph,
  or by learning progress) let one model learn more skills sooner?

## Setup

**Skills.** The pilot's generators and texts, copied unchanged
([`cases.py`](cases.py), [`strings.yaml`](strings.yaml); 81 skills,
their levels and prerequisites). Its validator recomputes every
answer from the record's own text; [`test_run.py`](test_run.py) runs it
on every skill, arm and split.

**What changed from the pilot.**

| | pilot | here |
|---|---|---|
| records | a fixed pool of 160–192 per skill | fresh from the generator every step |
| test | 24 records | 512 held-out records, and 256 longer ones |
| split | a hash of the problem; a fifth of every fact table held out | a hash of the problem with commutative operands sorted (a+b and b+a share a key); a skill with at most 150 distinct problems is a fact table, trained in full and tested on recall (14 skills) |
| steps | up to 405 at batch 128 | up to 10,000 at batch 256, plus 1,000 after the threshold |
| measure | best content accuracy over 4 checkpoints | steps to 90% exact match of the whole answer, 3 seeds |
| positions | learned absolute | rotary |

**Arms (C1).** `canonical`: the first English frame and clause of the
skill, no header, so each skill has one fixed prompt. `lsb`: the same
with every number written least-significant digit first (prompt and
answer). `surface`: the pilot's own surface, a random language of four,
header of six and clause template.

```
canonical   Compute: Compute 33+16.\n< 49
lsb         Compute: Compute 33+61.\n< 94
surface     SUMY DO STU\nPolicz: Dodaj: 33+16.\n< 49
```

**Model.** 4 layers, width 128, 4 heads, rotary positions, byte
vocabulary: 0.8M parameters, the pilot's size. AdamW at 1e-3, as in
[skill_unlock](../skill_unlock/README.md#4-setup).

## Results

Partial. The first cloud launch of C1 and C3 ran 35 minutes before the
vast.ai credit ran out ($1.93); 74 of C1's 729 runs came home, most of
them `surface` runs, which the shards start first. C3 brought nothing
home. The `canonical` arm now runs locally, one seed.

**The pilot's "not learnable" was mostly its budget.** In the pilot's
own surface, with fresh records and up to 10,000 steps, 6 of the 15
skills it screened as not learnable pass 90% exact match:
`powers_small` (250 steps), `ring_multiturn` (500–750), `sort_seq`
(1,000), `digit_prod` (1,500–1,750), `digit_sum` (2,000–2,250), and
`progressions_next` in 2 of 3 seeds. `mul_large`, `shift_byte`,
`paren_expr`, `precedence_expr`, `progressions_nth`, `binary_dec`,
`ring_direct` and `collatz_steps` do not pass there.

**The pilot's surface caps trace skills at 5/6.** Its `chat` and
`chat_think` headers give the same prompt, with the system line
"Answer with the result only.":

```
<|im_start|>system
Answer with the result only.<|im_end|>
<|im_start|>user
Compute: Show the steps of 88+86.<|im_end|>
<|im_start|>assistant
```

After `chat` it expects `88+86=80+80=160 ; 8+6=14 ; 88+86=174`; after
`chat_think`, `<think>18+43=10+40=50 ; 8+3=11</think>` and then `61`.
Nothing in the prompt says which, so on trace skills a third of the
records is a coin toss, which costs a sixth. `add_column`, `sub_column` and
`mul_large_scratch` plateau at 0.82–0.86 in all 8 surface runs; the
canonical prompt passes them in 500–1,750 steps.

## Reproduce

```bash
export PYTHONPATH=. PYTHONIOENCODING=utf-8
python -m unittest experiments.catalogue.test_run
python -m experiments.catalogue.run --skill add_100 --arm canonical --verbose   # one run
python -m experiments.catalogue.run --tag c1 --list                            # the C1 grid: 729 runs
python -m training.cloud up experiments/catalogue/cloud-c1.yml                 # C1 on 12 vast.ai machines
python -m training.cloud up experiments/catalogue/cloud-c3.yml                 # C3 on 6 machines
python -m experiments.catalogue.analyze                                        # results/summary.md, img/*.svg
```
