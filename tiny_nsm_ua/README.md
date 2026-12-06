# tiny_nsm_ua — LLM add-on: definitions for 300 molecules

The core of the approach (primes, paradigms, frames, the closure check,
corpus generation) lives in **`nsm/`** and works without any language
model. This is the only part where an LLM is really needed: **defining
~300 semantic molecules through already-known words**, layer by layer.

Molecules are appended to `nsm/lexicon/sources/molecules.tsv` in the
column order the dictionary builder reads (`MOLECULE_COLUMNS` in
`nsm/lexicon/build.py` — both sides use the same tuple); function words
go to `sources/function.txt`. `lexicon.py` rebuilds `words.yaml` after
every lesson, so the next lesson may already use the new words in all
their forms.

## What is here

| File | What it is |
|---|---|
| `lexicon.py` + `tpl/define.j2` | molecule builder: word, semantic classes, definition, rule (the phrase after «значить», used by `define`/`name`/`newword`) and example, all through allowed layers; closure loop of up to 4 tries |
| `done.tsv` | created by `lexicon.py`: every handled LTWF id and its outcome (`molecule`, `function`, `known`, `none`), so a run can be stopped and resumed; rejected ids are retried |
| `enrich.py` + `tpl/paraphrase.j2`, `tpl/text.j2` | corpus types that need a model: paraphrase without the word, free text of a layer |
| `ltwf.py` → `ltwf.json` | parser for the LTWF reference: 61 primes + 306 molecules with frames and English definitions |
| `data/NonCircularEnglish-LessonData.txt` | the reference itself (© D. Bullock; the basis for layer order and content; we write our own Ukrainian definitions) |
| `data/ParaphraseWithUniversals.txt` | paraphrases of LTWF molecules in Minimal English |
| `.env` / `.env.example` | ai-microcore config (LM Studio locally, or Anthropic) |

## How closure works

The model sees only the list of words allowed on the layer (primes +
molecules of earlier lessons) and the function words. If the answer
contains anything outside the list, the model gets the list of offenders
and rewrites. The check is `Lexicon.check` from `nsm/lexicon/model.py`:
an exact word-form match, no lemmatizer.

The layer order comes from "Learn These Words First" (LTWF), a ladder of
lessons, each defined only through the earlier ones; `ltwf.json` holds
lessons 1–12 with 306 molecules. It is a proven consistent ladder, so
there is no need to invent an order of our own.

## Workflow

```bash
cp tiny_nsm_ua/.env.example tiny_nsm_ua/.env    # add a key or LM Studio
python tiny_nsm_ua/ltwf.py                      # reference → ltwf.json
python tiny_nsm_ua/lexicon.py --limit 20        # pilot, check by eye
python tiny_nsm_ua/lexicon.py                   # the rest, resuming; rebuilds words.yaml
python -m nsm.lexicon.closure --audit           # new words without a VESUM paradigm
python -m nsm                                   # corpus
python tiny_nsm_ua/enrich.py --types paraphrase  # extra types
```

## Status and verdict on the model (2026-09-03)

Pilot on a local `gpt-oss-20b` (LM Studio): 16 entries from lesson 3.
Closure held in all of them; the content is weak:

| LTWF | word | definition | gloss |
|---|---|---|---|
| animal | тварина | Тварина – це вид, що рухається і відчуває. | An animal is a kind that moves and feels. |
| use | використовувати | Ти робиш річ з цим, бо думаєш, що це зробить те, чого хочеш. | You do a thing with this because you think it will do what you want. |
| cause | причина | Причина – це те, що робить щось. | A cause is what does something. |
| exist | існувати | У деякому місці щось живе. | In some place something lives. |

Two entries out of nine were acceptable. Three systematic flaws of the
20B model that prompting cannot fix: mixing in meta-language («Той –
слово, що каже про X»), broken grammar («Одне слово для людини чи річ»),
and wrong content made of formally allowed words («Тарас робить
причину», "Taras makes a cause").

`qwen3.6-27b` in reasoning mode spent over 15 minutes per entry and
returned an empty answer — the reasoning used up the token limit.

**The lexicon is the foundation of the whole corpus; build it with the
best model available.** The volume is tiny: ~300 requests of 2000
tokens each. Switching the model is two lines in `.env`; the code does
not change.
