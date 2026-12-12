# What the arithmetic literature changed in this design

The experiment started as a list of cases. Reading the small-transformer
arithmetic literature before freezing the catalogue changed five things,
and one claim was dropped. Sources are arXiv versions; findings are
paraphrased, not quoted.

## 1. Formatting is a first-order variable (kept, and made measurable)

Lee et al., *Teaching Arithmetic to Small Transformers* (arXiv:2307.03381),
train GPT-style models from scratch and find that "conventional" formats
are among the worst ways to present arithmetic: reversed operand order
for addition, putting the answer before the operands it is computed
from, and explicit step-by-step (chain-of-thought style) decompositions
each change accuracy dramatically, with sharp phase transitions in data
scale. Two consequences for this experiment:

- the spaced-vs-packed digit question is not cosmetic. `probe_tokenizer.py`
  measures it on this corpus's own BPE before any training: packed digits
  merge (`1234567890` → `12|45|6|7|8|9|0`, 8 tokens), spaced digits are
  one token per digit, comma digits cost two tokens per symbol. The
  generator therefore treats separator (`copy_spaced` vs `copy_comma` vs
  `copy_packed`) as an experimental factor, not a style choice.
- every case's answer format is part of its definition, and the
  direct-vs-scratchpad multiplication pair (`mul_large` /
  `mul_large_scratch`, `add_column`) exists because of this paper.

## 2. Direct multi-digit multiplication is the hard wall (design corrected)

Dziri et al., *Faith and Fate: Limits of Transformers on Compositionality*
(arXiv:2305.18654), decompose multi-digit multiplication into its
computation graph and show direct-answer models match subgraphs rather
than execute the algorithm; error grows with graph complexity. Nye et
al., *Show Your Work: Scratchpads* (arXiv:2112.00114), show the same
models succeed when allowed to emit intermediate steps.

Correction to the original catalogue: "multiplication of larger numbers"
was listed as one case. It is now two (`mul_large` direct,
`mul_large_scratch` with partial products), plus `add_column` as the
addition analogue, and the report treats "what is reachable without
thinking" as a measured boundary per case family rather than an
assumption. The pilot's answer (REPORT.md §4.3) is that at minute-scale
budgets neither format is mastered — which is itself the boundary
measurement the experiment set out to make.

## 3. Length generalisation needs priming and honest scales (added)

Jelassi et al., *Length Generalization in Arithmetic Transformers*
(arXiv:2306.15400): relative positions generalise addition trained on
5-digit numbers to 15 digits, but multiplication fails; adding 10–50
long examples ("priming") restores extrapolation to 35×3, and the needed
priming count scales logarithmically. Cho et al., *Position Coupling*
(arXiv:2405.20671) and McLeish et al., *Transformers Can Do Arithmetic
with the Right Embeddings* (arXiv:2405.17399, "Abacus" embeddings) reach
similar conclusions architecturally: knowing *where each digit sits
relative to the number's start/end* is the missing information.

Consequences kept: every sequence case carries a `scale`, train sets
include a minority of long examples (priming), and test results are
always split by scale — the pilot indeed shows a length cliff
(`add_ones_long` exact accuracy 1.0 small / 0.67 medium / 0.0 long).
Consequence explicitly out of scope: Abacus-style embeddings and
position coupling are architecture changes. This experiment is
data-only, because the corpus question is what data teaches; the report
lists the architecture variants as confounds to control in a follow-up
(device-side expectation: a byte-level model with learned absolute
positions, like both the tiny pilot and, in BPE form, the main training,
starts with the weakest length inductive bias).

## 4. Curriculum claims are weaker than they look (control added)

Bengio et al.'s curriculum-learning intuition (easy examples first) is
the premise of the whole level graph. The recent empirical picture is
mixed: ordering effects are largest early in training and often wash
out with enough shuffled epochs, while *prerequisite* structure inside
the data (a case whose surface needs a skill it never practises) is the
more robust effect. Hence the matrix design: `staged` is not compared
against nothing, it is compared against `shuffled_all` at recorded step
budgets, and the graph's edges are tested directly by *dropping* the
prerequisite family (`drop_L0`, `drop_copy`) rather than by trusting the
level order. The pilot result — dependents largely unaffected by
dropping L0 — is exactly the kind of edge-level falsification this
control exists to produce (REPORT.md §4.2).

## 5. Byte values are a case, not an encoding footnote (added)

The corpus is UTF-8 (`datasets/` are UTF-8; the training tokenizer is
byte-level BPE over UTF-8, `training/tokenizer.py`). "Latin-1" in a
text corpus can only mean the byte values 0–255 as symbols. Two L0 cases
make that concrete: `bytes_of_char` (a character → its UTF-8 bytes,
including multi-byte Ukrainian and CJK characters) and `copy_bytes`
(repeat a comma list of byte values). Encoding is thereby something the
model can be *tested* on, at the same time as the probe answers how much
spaced text fits the 512-token context (about 249 digits in a copy
record under `bpe8k-d0.1.0` — the generator's longest extrapolate
records stay far below that).

## Dropped claim

"Foundational cases will make text rules learn faster" was the motivating
hypothesis. The literature supports format and decomposition effects
*inside* arithmetic; it does not support transfer from digit drills to
verbalised number words ("ninety-seven") without shared surface. The
transfer pilot (REPORT.md §5) therefore tests it as an open question
with an equal-step control, instead of assuming it — and gets a negative
pilot answer, reported as such.
