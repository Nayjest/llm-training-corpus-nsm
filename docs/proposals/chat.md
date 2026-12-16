# Proposal: a chat template, training for chat, and talking to a model

Status: **proposed**, waiting for the owner's decisions (§10). Nothing
here is built yet.

The models in [`training/`](../../training/README.md) can only continue
a text. `python -m training.ask` writes a text and its `> question` lines
and reads the line the model writes after `<`. That is a record of the
corpus completed, not a conversation. This proposal does three things:

- **The template.** It defines a chat template: roles, special tokens
  and one Jinja `chat_template`, shared by training, the CLI and
  `transformers`.
- **Training.** The models learn the template from the start of
  training, as one of several layouts of the same records, followed by
  a short phase that trains only on the assistant's turns (§6–§7).
  Whether that order is right is settled by an experiment, not by
  argument (§8).
- **Talking.** It adds `python -m training.chat`, an interactive chat
  with a trained model, and documents it, together with the
  `transformers` way of doing the same (§9).

## 1. What there is now

**The corpus is already a dialogue in all but name.** A record is a
text followed by `> question` / `< answer` lines. Some records ask
first and give the text after the question, and some say a rule or a
definition before the request. All the data is already there; only the
markup differs.

Below is a Ukrainian record and an English one, copied from
`datasets/*/sample.yaml` (version 0.5.0):

```text
> Хто залишив чашку вдома? Прочитай оповідання й дай відповідь.
У Рината була чашка, яку дуже хотіла Сильвія Ковалевич. Ринат залишив її вдома й кудись пішов. Пані Ковалевич узяла чашку. Після цього Ринат повернувся й думав, що чашка досі вдома. Шукав її там, але не знайшов і здивувався. Де ж була чашка? Ринат засмутився.
< Ринат.
> Де чашка?
< У пані Ковалевич.
> Чому Ринат здивувався?
< Бо Ринат думав, що чашка досі вдома.
> Як почувається Ринат?
< Погано.
```

```text
Everyone who has a dog speaks French. Thresa has a dog. Kit does not speak French. Mr. Lua speaks French.
> Does Kit have a dog?
< No.
> Does Thresa speak French?
< Yes.
> Does Mr. Lua have a dog?
< We don't know.
```

**The format maps onto roles cleanly.** Of the 43,677 Ukrainian and
38,942 English records in `train`, every record but the 342 Ukrainian
`defrule` records (which hold no answer) splits by one rule:

- each `< ` line is an assistant turn;
- each maximal run of other lines is a user turn, with the `> ` taken
  off.

Under this rule, `newword` (`> Слово «знайти» означає …` /
`> Скажи щось зі словом «знайти».`) is one user turn of two lines, and
a record that asks first and gives the text after the question is one
user turn too.

**Training sees one layout and one special token.**

- **Tokenizer and records.** `training/tokenizer.py` trains a
  byte-level BPE with the single special token `<|endoftext|>`, which
  closes a record.
- **Loss and scoring.** `training/data.py` computes the loss on every
  token. It marks the tokens of `< ` lines as *answer*, and the metrics
  (bits per character, answer accuracy) are read from that marking.
- **Context.** Every model has a context of 512 tokens.

**The answer "unknown" already exists.** `logic` and `relation`
records state the rule as text: «Відповідай лише на підставі сказаного:
якщо з нього відповідь не випливає, відповідь — «невідомо»»
(`nsm/langs/uk/grammar.yaml`). In effect, this is a system prompt
written into the record's text.

## 2. Goals

1. **Chat from a template.** A trained model answers in a standard
   multi-turn chat: system, user and assistant turns, and it stops at
   the end of its own turn.
2. **Checked, as now.** Every assistant turn in the training data stays
   computed from the world state and checked by the validator. The
   chat layer may add questions and wording, never unchecked content.
3. **Talk to it.** A person can talk to a trained model in a terminal,
   and from Python through `transformers`, and both ways are
   documented.
4. **Evidence for the order.** The question "template from the start,
   on top, or both" is answered by measuring it.

What this proposal does not do:

- **Open-domain chat.** The model knows the corpus's world and nothing
  else.
- **Persona and small talk.** There is no "assistant" persona and no
  small talk beyond what `talk` already tells.
- **A template of another model family.** The template is our own,
  though written so that `transformers` applies it (§3).

## 3. The template

**Four special tokens join `<|endoftext|>`:**

| Token | Role |
|---|---|
| `<|system|>` | opens a system turn |
| `<|user|>` | opens a user turn |
| `<|assistant|>` | opens an assistant turn |
| `<|end|>` | ends any turn |

`<|endoftext|>` keeps its meaning: it ends a record, now a whole
conversation. A separate `<|end|>` lets a model stop its turn while the
conversation can go on.

The Ukrainian record of §1 becomes:

```text
<|user|>
Хто залишив чашку вдома? Прочитай оповідання й дай відповідь.
У Рината була чашка, яку дуже хотіла Сильвія Ковалевич. … Ринат засмутився.<|end|>
<|assistant|>
Ринат.<|end|>
<|user|>
Де чашка?<|end|>
<|assistant|>
У пані Ковалевич.<|end|>
<|user|>
Чому Ринат здивувався?<|end|>
<|assistant|>
Бо Ринат думав, що чашка досі вдома.<|end|>
<|user|>
Як почувається Ринат?<|end|>
<|assistant|>
Погано.<|end|><|endoftext|>
```

The English `logic` record becomes the following. The rule, the
`logic.rule` line of `nsm/langs/en/grammar.yaml`, moves into a system
turn; §5 says where such wordings come from.

```text
<|system|>
Answer only from what is said: if it shows neither “yes” nor “no”, the answer is “we don't know”.<|end|>
<|user|>
Everyone who has a dog speaks French. Thresa has a dog. Kit does not speak French. Mr. Lua speaks French.
Does Kit have a dog?<|end|>
<|assistant|>
No.<|end|>
<|user|>
Does Thresa speak French?<|end|>
<|assistant|>
Yes.<|end|>
<|user|>
Does Mr. Lua have a dog?<|end|>
<|assistant|>
We don't know.<|end|><|endoftext|>
```

- **Where the text goes.** The text of a story is part of the first
  user turn, not a system turn and not a role of its own. That is how
  people use a chat model, giving it a text and asking about it, and
  it keeps the system turn free for instructions (decision D1).
- **One definition for everyone.** The template is a Jinja string
  saved as `chat_template` in each tokenizer's `tokenizer_config.json`.
  `tokenizer.apply_chat_template(messages, add_generation_prompt=True)`
  then renders exactly what training rendered, and `training.chat`,
  `training.ask` and the evaluation call the same function, so there is
  one definition and no copy.
- **Tokens the BPE never splits.** The five special tokens are added to
  `training/tokenizer.py`'s `special_tokens`. Each is one token, never
  split by the BPE, so the template costs a few tokens per turn, not
  dozens.
- **Bits per character.** The special tokens count as zero characters.
  Their loss is reported as a third category, *format*, beside *text*
  and *answer*, so the bits per character of text and answers stay
  comparable with the runs made before the template.

## 4. The corpus: messages, not a baked-in template

**`datasets/` stays template-free.** The template is a decision about
a model; the corpus is shared by every model. So the corpus never
writes `<|user|>`.

**Step 1: an export that changes no record.** `python -m nsm.chat`
reads `records.yaml` and writes the messages:

```json
{"type": "false_belief", "split": "train", "layer": 3,
 "messages": [{"role": "user", "content": "Хто залишив чашку вдома? …"},
              {"role": "assistant", "content": "Ринат."}, …]}
```

It splits the lines by the rule of §1. Records with no answer
(`defrule`) are written with `"messages": null` and stay plain text.

- **Checks.** A test checks two things: that the messages joined back
  give the record's text byte for byte, and that every assistant turn
  is a `< ` line of the record.
- **Nothing generated changes.** `python -m nsm.diff` prints "the
  output is the same".

**Step 2: a file in the datasets.** If the owner wants the messages
published, `datasets/<lang>/chat.jsonl` joins the release. This changes
what readers see, so it is decision D3, and it ships in its own
datasets PR, as a minor version.

## 5. The generator: what chat adds that the format cannot say

These are new things to say, not new markup. Each one follows the
rules of [Extending](../extending.md):

- every phrase lives in `nsm/langs/<code>/*.yaml`;
- every new record type is registered in `nsm/core/kinds.py`;
- every answer is computed from the world state and checked again by
  `nsm.validate`.

The ideas are listed in the order of their value for a small model.

1. **"Unknown" outside logic.** Stories get questions the world state
   cannot answer, because the scene never says it: «Що Ринат їв на
   сніданок?» → «Невідомо.» The state knows what it does not hold, so
   the answer is computed, and the validator checks that no sentence
   of the text answers it.

   This teaches a small model not to invent, which is perhaps the most
   useful thing chat can teach it. The share stays small (about one
   question in fifteen) and is balanced against answerable questions
   of the same shape, so that "unknown" is never the easy guess.

2. **Follow-ups that need the earlier turns.** A question refers back
   with a pronoun:

   > «Хто взяв чашку?» — «Пані Ковалевич.» — «А навіщо вона її
   > взяла?»

   The answer still comes from the state; only the question's wording
   depends on the conversation. The pronoun rules of the discourse
   layer ([Rendering](../rendering.md)) already decide when a pronoun
   is unambiguous. This is what a multi-turn chat gives that a list of
   independent questions does not.

3. **Instructions about the form of the answer.** The same computed
   answer can be asked for in several forms, and the validator checks
   the form mechanically:

   - «Відповідай одним словом.» → «Погано.»
   - «Відповідай повним реченням.» → «Ринат почувається погано.»
   - «Так чи ні?»
   - «Перекажи одним реченням.» This form already exists.

   This is instruction following with a checkable outcome.

4. **System turns.** Each language's `grammar.yaml` gets a `chat`
   section with several wordings of a few instructions:
   - answer from the text only;
   - answer briefly;
   - say that you do not know.

   Some records draw one; about half have no system turn, so a model
   does not come to depend on one. The `rule` lines of `logic` and
   `relation` move there.

5. **Later: languages across turns.** A Ukrainian text with English
   questions, answered in the language of the question. The scenes
   behind the four languages are the same, so the answers are known.

**Talk records stay content.** `talk` and `group` records are
dialogues *between characters*, so they stay inside a user turn.
Their `chat` layout (`[12:56] Остромир: Привіт…`) looks nothing like
the template, and must not: a model has to keep "Петро сказав" apart
from "the assistant said".

## 6. Training: layouts mixed from the start

**`training/data.py` draws a layout for each record.** The record gets
a layout at each epoch, from a hash of the record, the seed and the
epoch. Over ten epochs a record is read in several layouts:

| Layout | Share | What it teaches |
|---|---:|---|
| chat template, as messages | 40% | the roles, and stopping at `<|end|>` |
| the corpus's own text, `>`/`<` | 40% | everything the runs so far learnt, kept comparable |
| the text alone, no questions | 20% | continuing a text, so a model still writes prose |

**Why not one layout.** A model trained in one layout ties what it
knows to the tokens of that layout. Mixed layouts make the content
carry across them. The shares are a starting point; the experiment of
§8 tries at least one other mix.

**Loss and marking.** In this phase the loss stays on every token, as
now. The *answer* marking extends to the assistant turns, closing
`<|end|>` included, so answer accuracy is measured the same way in
both layouts.

**The limit of 512 tokens.** It still drops records that do not fit.
The template adds about four tokens per turn, so a record with four
questions and answers grows by about 35 tokens. The PR that builds
this reports how many more records are dropped.

## 7. A short chat phase at the end

After the main training, a short phase trains on chat only:

- **Length.** About 5% of the steps.
- **Data.** New records from the same generator with fresh seeds, so
  no record is repeated.
- **Mixture.** The instructions of §5 in a larger share.
- **Loss.** On assistant turns only, their `<|end|>` included. The
  system and user turns give no loss.

The phase is cheap, and it gives what the main phase cannot:

- **The full weight of the loss on answers.** In the main phase, a
  model also spends capacity predicting the questions.
- **Reliable ends of turns.** `<|end|>` comes right after an answer,
  and not after half of the next question.
- **Instructions the model has not seen.** The phase can hold back
  some instruction wordings from the main phase, and the evaluation
  checks that they carry over.

It is a config section, `[chat]` in `training/configs/*.toml`, not a
separate script, so a run is still one command and one `run.json`.

## 8. The experiment: which order is better

The generator is deterministic, so the question can be settled cheaply.
Three variants, each of size S and XS, three seeds each:

| Variant | Main phase | Chat phase |
|---|---|---|
| **A**, on top | `>`/`<` only, as now | chat only, loss on the assistant |
| **B**, from the start | mixed layouts (§6) | none |
| **C**, both | mixed layouts (§6) | chat only, loss on the assistant |

Each variant is evaluated in the chat template, on `valid`, `probe` and
`bench`. `bench/run.py` gets a chat mode. The measures are:

- answer accuracy, compared in pairs (McNemar), as the paper already
  does;
- **the end of the turn**: the share of answers closed by `<|end|>`
  within the answer's length plus five tokens;
- **form**: the share of answers that keep the asked form (§5.3);
- **unknown**: accuracy on unanswerable questions, and the share of
  answerable questions wrongly answered "unknown";
- **follow-ups**: accuracy on questions that refer back (§5.2);
- the bits per character of plain text, to see whether the chat layout
  costs anything in modelling the stories.

**The expected outcome.** C is best. B is close on content but weaker
on ends of turns. A learns the roles but carries less over to `probe`.
If B equals C, the chat phase is dropped, and the training stays one
phase. The results go into the paper ([`training/paper/`](../../training/paper/README.md)).

## 9. Talking to a model

### `python -m training.chat`

A new module beside `training.ask`. It is a loop that keeps the
messages of a conversation, renders them with the tokenizer's
`chat_template` and streams the model's turn until `<|end|>`.

```bash
python -m training.chat <run>                    # chat in the terminal
python -m training.chat <run> --hub              # weights from the Hub
python -m training.chat <run> --system "Відповідай лише з тексту."
python -m training.chat <run> --temperature 0.7
```

```text
you › У Рината була чашка, яку дуже хотіла Сильвія. Ринат залишив її вдома й пішов. Сильвія взяла чашку.\nДе чашка?
model › У Сильвії.
you › Чому Ринат її не знайде?
model › Бо Сильвія взяла чашку.
you › /history
```

The model's lines above show the form a conversation takes; they are
not the output of a trained model, since no model with the template
exists yet.

| Command | What it does |
|---|---|
| `/new` | starts a new conversation (the system turn is kept) |
| `/system <text>` | sets or replaces the system turn; `/system` alone removes it |
| `/history` | shows the conversation as the model reads it, special tokens included |
| `/retry` | asks for the last turn again (useful with a temperature) |
| `/undo` | takes back the last user turn and the model's reply |
| `/temp <t>` | sets the temperature; 0 is greedy |
| `/save <file>` | writes the conversation as JSON messages |
| `/help`, `/quit` | |

**The text needs a lot of room in 512 tokens.** When a conversation
outgrows the context, the loop keeps the system turn and the first user
turn, which holds the text. It drops the oldest question and answer
after them and says so. If the first turn alone does not fit, it says
that the text is too long for the model.

**Models without the template.** Runs that read only `>`/`<` (every
run so far) still chat. `training.chat` sees in the run's `run.json`
that it was not trained in the template — its tokenizer may still
carry the template's tokens, as every tokenizer since datasets 0.11.0
does — and renders the messages as a record of the corpus:

- the first user turn becomes the text;
- each later user turn becomes a `> ` line, each assistant turn a
  `< ` line;
- the system turn becomes a first line of text, as the `logic` rule is
  now.

It says which layout it uses when it starts. So the chat CLI is useful
from the first PR, before any model is trained with the template.

`training.ask` stays, for text completion and for one-off questions
from the command line. Its loop gains no new features; its docstring
points to `training.chat`.

### From Python

`training.chat` keeps `ask`'s split: a `Model` class and a thin loop.

```python
from training.chat import Model
m = Model.load("<run>")
messages = [{"role": "user", "content": "Kate had a cat. She gave it to Tom.\nWho has the cat?"}]
reply = m.chat(messages)                    # "Tom."
messages += [{"role": "assistant", "content": reply},
             {"role": "user", "content": "Who had it first?"}]
m.chat(messages, stream=print)
```

### With `transformers` alone

Publishing a run (`training.publish`) uploads the tokenizer with its
`chat_template` and sets `eos_token_id` in `generation_config.json` to
`<|end|>` and `<|endoftext|>`. So the published weights chat with plain
`transformers`, without this repository:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
where = dict(pretrained_model_name_or_path="Nayjest/nsm-lm", subfolder="<run>/final")
tok, model = AutoTokenizer.from_pretrained(**where), AutoModelForCausalLM.from_pretrained(**where)
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=60, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

The model card in `training/publish.py` gets this example.

### Documentation

- `training/README.md` gets a section "Talking to a model":
  - the three ways above;
  - what a model can and cannot answer: the corpus's world and words,
    texts of two or three sentences or more, at most 512 tokens;
  - the commands of the loop.
- The root README's quick start gets one line for `training.chat`.
- `nsm/test_docs.py` already checks that a `bash` block calls modules
  that exist and that a `python` block runs. The new docs keep to
  blocks that pass without weights.

### Later, if wanted

The explorer (`explorer/`) could get a Chat tab over the same `Model`.
That is a change to what readers see, so it is left to the owner and
not part of this plan.

## 10. Decisions for the owner

| | Question | Proposed |
|---|---|---|
| D1 | Where the text of a story goes | in the first user turn (§3) |
| D2 | The special tokens | `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, beside `<|endoftext|>` |
| D3 | Publish `datasets/<lang>/chat.jsonl`, or keep the messages as an export only | export first; publish once §5 changes the records |
| D4 | The shares of the layouts | 40 / 40 / 20, with one other mix in the experiment |
| D5 | A chat phase in the main runs of the paper, or only in the experiment | only in the experiment until §8 answers |
| D6 | A new `training.chat`, or `training.ask --chat` | a new module: chat keeps state that `ask` does not |
| D7 | "Unknown" in stories: the share, and whether its wording follows each language as `logic` does now (*We don't know.*, *Невідомо.*) | about one in fifteen; the existing wordings |

## 11. Order of work

Each step is one PR. Code comes before datasets, as
[CLAUDE.md](../../CLAUDE.md) asks.

1. **This proposal.**
2. **`training.chat` and its docs.** It uses the fallback layout of
   §9, so it works with every run that exists now. It changes no
   generated text.
3. **`nsm.chat` and the template.** The messages export with its round
   trip test (§4), the special tokens and `chat_template` in
   `training/tokenizer.py`, and the mixed layouts and the *format*
   category in `training/data.py` (§6). Still no change to generated
   text.
4. **The generator.** System wordings, form instructions, follow-ups
   and "unknown" (§5), one PR each. They are new record types, or new
   question kinds with validator rules. Each one shows Ukrainian and
   English records copied from real output.
5. **Datasets releases** for step 4, and `chat.jsonl` if D3 says so.
6. **The chat phase** (§7) and the experiment (§8). The runs, the
   figures and a section of the paper.
