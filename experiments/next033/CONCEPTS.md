# Why L lost 14 concept answers on 0.33.0

**Keep vg2 and track counting and word relations separately.** The L model
lost 72 exact matches and gained 58. Both models completed all 130 turns
where correctness changed. Ignoring case, spaces and punctuation adds one
hit to vg1 and none to vg2. The decline survives this check.

| Operation | Questions | vg1 hits | vg2 hits | Gained | Lost | Net |
|---|---:|---:|---:|---:|---:|---:|
| Verify | 164 | 71 | 97 | 35 | 9 | +26 |
| Unknown | 137 | 76 | 51 | 5 | 30 | −25 |
| Count body parts | 133 | 7 | 2 | 2 | 7 | −5 |
| Retrieve a property | 40 | 7 | 3 | 0 | 4 | −4 |
| Complete a word in context | 90 | 30 | 27 | 8 | 11 | −3 |
| Compare | 34 | 24 | 22 | 3 | 5 | −2 |
| Other | 284 | 18 | 17 | 5 | 6 | −1 |
| **All** | **882** | **233** | **219** | **58** | **72** | **−14** |

## What changed

**The model answered yes or no more often when a word was hidden.** On 142 questions
where either choice implies the same answer, “unknown” replies fell from
62 to 36 and correct replies rose from 58 to 82. When the choices imply
different answers, correct “unknown” replies fell from 76 to 51. The two
effects nearly cancel (134 to 133 of 279). For example, vg2 answered
“Ні.” to both Ukrainian questions about animal membership. That works
for a cap or a galosh (#839). Wheat or a mouse (#868) requires “Невідомо.”

**Counts show a repeated numerical error.** On 37 questions whose answer
was 2, the models replied 4 on 26 and 34 occasions respectively. For
“Скільки сердець зазвичай у двох людей?” (#806), vg1 answered “2.” and
vg2 answered “4.” Neither solved any of the 60 questions with answer 12.

**Some links weakened in just one direction.** Both models answered
“To invent.” for the action behind “invention” (#154). Asked for the
noun (#155), vg1 said “Invention.” and vg2 said “Intervention.” On the
23 direct and reverse questions linking invention or inventor to invent,
L fell from 6 to 2, S rose from 2 to 6 and M stayed at 3. This exploratory
subset overlaps the rows above.

## What the weights show

Given the correct preceding tokens, vg2 assigned a lower average negative
log likelihood to the reference replies. It fell from 1.4167 to 1.4019 nats
per token overall and from 1.8863 to 1.4844 for counts. On the invention subset it worsened from 1.2478 to
1.5047. A correct answer can gain probability while another reply still
wins greedy decoding. These results show specific retrieval failures.
One seed and one reference per prompt cannot establish a broad loss of
knowledge. Compare new candidates on the same held questions without
training on these examples.

## Reproduce

Case numbers start at 1 in [the question list](../decoder033/access.json).
The [script](concept_delta.py) matches the [saved replies](../decoder033/results/l)
to the pinned inventory by language, split, question and gold answer.
It rebuilds missing inventories in memory. The optional second command
checks the [CPU results](concept_delta.json) using both original training
worktrees, the shared tokenizer and the final L weights. It scores all
6,908 gold tokens including end of turn in FP32, excluding prompt tokens.

```sh
python -m experiments.next033.concept_delta --check
python -m experiments.next033.concept_delta --check --models VG1_ROOT VG2_ROOT
```
