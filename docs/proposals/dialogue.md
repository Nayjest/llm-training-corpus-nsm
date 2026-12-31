# Proposal: towards a sane dialogue with the corpus we have

Status: **accepted** (2026-12-27, PR #439): the owner took D1–D4 as
proposed; L3 comes first. L3 is done: L (36.3M) passes 254 bench
questions against M's 231 on three seeds, but the probes of L1 and L2
(#442) do not move with size, so L1 and L2 come next, tried at L
([training/README](../../training/README.md#one-size-up)). L1 and L2 are done (datasets
0.22.0): pretend records triple the answers from the text in geography,
the domain they cover, and change nothing beyond it; four to seven
wordings a question leave the new-wording probe flat (F36,
[training/README](../../training/README.md#wordings-and-pretend-at-l)). Their baseline, L on 0.21.0, passes 229.7
bench questions, against 254.0 on 0.18.0: no release in between costs it
alone, L answers unchanged records a little worse after each that adds
text for other aims, and counting goes first (F55,
[training/README](../../training/README.md#where-l-lost-ground-between-0180-and-0210)). Pretend records about things
and pets named as capitals (datasets 0.23.0) do not move the probe where
its own facts are held out: the model keeps to the text fact by fact,
not as a skill (F39,
[training/README](../../training/README.md#pretend-beyond-geography-at-l)). L4 is done (datasets 0.25.0):
longer chats with the user's corrections raise the thread probe from
10.7 to 15.0 of 44 on the turns the records show, and the rest of the
bench with it; turns they do not show stay where they were (F43,
[training/README](../../training/README.md#longer-conversations-at-l)). A second round (datasets 0.28.0)
adds those turns in a few hundred records each, and they are not learned
from so few (F46,
[training/README](../../training/README.md#longer-conversations-at-l-second-round)). The goal is a model that holds a
sane, meaningful dialogue. The means stay what they are: the corpus is
written without any LLM, every answer is computed from a world state,
and the models are small. This proposal says where the chat models fall
short now, what the books of #431 would and would not change, and four
levers, each with one cheap experiment that decides it.

## 1. Where we are

The best chat model is M (17.3M parameters) on datasets 0.18.0: variant
C, 10 epochs, digits split, three seeds ([training/README](../../training/README.md),
F32). Out of 495 bench questions it passes 231 in the chat template, and
70 of the 120 `chat` cases, which are worded the way people type. Its
weakest skills, as the mean of three seeds:

| skill | M | S |
|---|---:|---:|
| `people` (who someone is to whom) | 1/12 | 1/12 |
| `relation` | 3/19 | 3/19 |
| `belief` (who thinks what) | 6/28 | 6/28 |
| `plan` | 15/44 | 10/44 |
| `translate` | 10/40 | 10/40 |
| `chat` | 70/120 | 67/120 |
| `clock`, `calendar` | 0/4, 0/4 | 0/4, 1/4 |

Talking to it shows four kinds of failure:

- **A wording no record has.** «Як тебе звати?», worded unlike the
  `hello` records, is taken for «що ти любиш».
- **The world answers a story's question.** Asked "Where is the cup?"
  about a story, it says "Megan is a country in North America."
- **A text instead of an answer.** Asked to translate, it tells a story
  of its own in the language asked.
- **Little room.** Doubling the size, S → M, adds about 16 bench
  questions on three seeds (215 → 231), and no model has yet learned
  which word translates which.

## 2. The books of #431

#431 adds 291 public-domain documents of 188 works in six languages,
about 167,000 passages, beside the NSM rows. For a dialogue at 17M
parameters it would do little, for four reasons:

- The passages outweigh the corpus: about 50 million tokens of English
  books against about 5.5 million of English records, nine times over.
  A small model spends its room on Kant, Gibbon, the Bible and Chaucer.
- Running prose teaches a model to go on with a text, not to answer it.
  Going on with a text is already one of the four failures above.
- Fiction and philosophy teach what sounds right, not what is right.
  The corpus's strength is that every answer is computed.
- Small models write coherent text on simple data with a small
  vocabulary, and babble on general text of the same size (TinyStories,
  Eldan and Li, 2023). That argues for the corpus as it is.

Two things in #431 can still help:

- **A small share of simple prose:** Aesop, Grimm's fairy tales, texts
  close to the corpus's register.
- **The question #431 asks:** does what the corpus teaches carry over to
  prose the model has not seen? To answer it, score with the bench and
  its `chat` cases on three seeds, not with perplexity.

## 3. Four levers

### L1. Many wordings of every question

The models answer the corpus's own wordings and fail on others. Of the
48 question forms of the Ukrainian grammar, 44 have one wording and
none has more than two; the chat kinds have more. The fix is in the
data:
- six to ten wordings per form, in every language;
- a request said as a question and as an order («Скажи, де чашка.»);
- a fact asked as a check («Чашка ж у Тараса, так?»).

**Experiment.** First, a paraphrase probe: 20 questions per language,
each written three ways no record uses. The probe's gap between record
wordings and new ones measures the problem. Then S and M on a release
with the wordings tripled, three seeds each, against 0.19.0. The
measures are the probe, the `chat` cases and the rest of the bench.
About $1.

### L2. Answer from the text

When a story names a country, a world sentence answers its question.
A record has to teach which source answers:
- a story that contradicts the world ("Megan lives in a cave near the
  sea"), with its question answered from the story;
- the same question with no text, answered from the world;
- a question neither one answers, answered «Не знаю.»

The validator already computes each answer; only the pairing is new.

**Experiment.** A grounding probe: 10 cases per language where the
world's answer is wrong for the story. Train with and without the
contrast records, S and M, three seeds. About $1.

### L3. One size up

No config is larger than M. An L of about 35M parameters (width 512,
10 layers, context 512) would cost about twice M: on one RTX 3090
about 80 minutes a run, roughly $0.25.

**Experiment.** L with the `-e10` recipe on 0.19.0, three seeds, against
M's three. About $0.8. If L adds about 16 questions again, room is the
lever and L1, L2 and L4 should be tried at L. If it adds little, the
data is.

### L4. Longer conversations

A conversation now has a greeting, two or three topics, a closer and
sometimes a question about the chat. A sane dialogue keeps a thread:
- four to six turns on one topic;
- follow-ups that refer back ("And the other one?", «А чому вона так
  зробила?»);
- a correction from the user («Ні, я питав про Олю.»);
- a question about something said three turns before.

**Experiment.** 10 bench cases per language of five turns or more,
written before the records. Then S and M with and without the long
conversations. About $1.

## 4. Order and cost

1. **L3 first.** It is the cheapest and it decides where the rest is
   tried. About $0.8, one launch.
2. **L1 and L2 together.** One release, separate shares, so a run with
   each alone can tell them apart. About $2.
3. **L4.** About $1.

All of it costs about $4–5 on rented GPUs. Each step is a code PR, a
datasets release and a results PR, as before.

## 5. Decisions

| | Question | Proposed |
|---|---|---|
| D1 | #431's books in the main recipe | no; at most a small share of simple prose, measured on the chat bench |
| D2 | the first experiment | L3, one size up, three seeds |
| D3 | L1 and L2 | one release, with the probes written first |
| D4 | L4 | after L1 and L2, with its bench cases written first |
