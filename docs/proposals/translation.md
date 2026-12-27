# Proposal: translation and questions across the four languages

Status: **accepted** (2026-12-27, PR #413): the owner took every
decision of §8 as proposed. Built in #415–#419 and released in
datasets 0.18.0. S and M with the 0.17.0 configs pass 11 of the 40
`translate` bench cases, against 4, and reply in the language asked for,
but the words and the content are mostly wrong. On three seeds a size
the records cost nothing on the rest of the bench: M is ahead by 9
questions in the template and S is level
([training/README](../../training/README.md)). The owner asked whether the models
lack a concept of translation, and whether the generator's scenes could
teach it. They could: the corpus has no record with two languages in
it, while the same seed already draws the same scene, layout and
sentences in every language. This proposal adds four kinds of records
built on that, a check for each, and a way to measure what they give.

It does not explain all of the 0.17.0 models' mistakes. World facts in
story answers ("Where is the cup?" → "Megan is a country in North
America.") and wrong steps in sums in words have causes of their own.
The language of a reply does belong here: a model that never had to
choose a language answers a digits-only «2+2*2» from the Ukrainian
bench in English.

## 1. What the best model does with two languages

M with variant C on datasets 0.17.0 (`2026-12-21_qwen3-m-c_d0.17.0_s0`,
17.3M parameters), asked in the chat template, greedily, each message a
new conversation (`python -m training.chat <run> --fresh`):

| Message | M's reply |
|---|---|
| "Kate had a cat. She gave it to Tom. Хто має кота?" | "Kate." |
| «Катя мала кота. Вона віддала його Томові. Who has the cat?» | «Катя.» |
| «Як сказати англійською «кіт»?» | «П'ятдесят.» |
| «Переклади англійською: Кіт спить.» | «Так.» |
| "Translate into Ukrainian: The cat is sleeping." | "San." |
| «2+2*2» (a case of the Ukrainian bench) | "2 * 2 = 4, 2 + 4 = 6. So it's 6." |

The same model answers «Катя мала кота. Вона віддала його Томові. Хто
має кота?» right. A question in another language than its text breaks
the answer, not only its language, and a request to translate is not a
request the model knows.

## 2. What the corpus has

**No record with two languages.** Each language's records are written
in that language alone, and `nsm.test_language` holds that the chat
kinds have no word of another script. The four languages share only
digits, punctuation and the tokenizer's pieces, so the model learns
four corpora side by side. `translate` is only planned: a card above
`paraphrase` in the [L0.5 proposal](l0.5.md) («Meaning stays when words
change; translation, summaries and the four languages»).

**The same scene in every language.** With the same seed, each
language draws the same scene and tells it with its own packs and
grammar. `python -m nsm --types found_wallet --n 1 --seed 3 --print 1`
with `--lang uk` and `--lang en` prints:

```
В автобусі Охрім знайшов гаманець: у ньому були гроші й картка з ім'ям Власти.
1. Охрім подумав: «Це чужі гроші. Узяти їх собі — це вкрасти».
2. Охрім розшукав Власту й віддав їй гаманець.
3. Власта дуже подякувала йому й сказала: «Ти чесна людина».
> Чому Охрім розшукав Власту й віддав їй гаманець?
< Бо Охрім подумав: «Це чужі гроші. Узяти їх собі — це вкрасти».
```

```
On the bus, Everette found a wallet with money in it and a card with Kali's name on it.
1. Everette thought, “This money is not mine. Keeping it would be stealing.”
2. Everette tracked down Kali and returned the wallet to her.
3. Kali thanked him warmly and said, “You are an honest person.”
> Why did Everette track down Kali and return the wallet to her?
< Because Everette thought, “This money is not mine. Keeping it would be stealing.”
```

The Polish record of the same seed has the same layout, events and
questions. Only the names are not a translation: each language gives
the slots names from its own list (§5). Packs are not always word for
word either: the Polish record says «dowód osobisty» (an identity card)
where the others say a card with her name on it (§6).

**The same meaning in every language.** A concept card has one id in
all four languages, and each language's YAML gives it a word and its
explication (English reads the NSM explication itself, the others say
it in `definitions.yaml`). A word in one language and its word in
another are the same id, and the explication of either can be said in
any of the four.

## 3. Room in the context

All models read 512 tokens (`context = 512` in `training/configs/`). A
record must fit with its `<|endoftext|>` in 511; a longer one is
dropped whole, never cut (`training/data.py`). Measured on datasets
0.17.0 with `bpe8k-d0.17.0-chat`:

| | en | uk | es | pl |
|---|---:|---:|---:|---:|
| records | 61,764 | 66,830 | 62,365 | 62,590 |
| record, median / p90 / p99 tokens | 81 / 171 / 252 | 71 / 166 / 243 | 83 / 179 / 257 | 77 / 168 / 249 |
| dropped now (over 511) | 62 | 60 | 61 | 60 |
| text before the questions, median / p90 / p99 | 52 / 96 / 144 | 51 / 96 / 151 | 55 / 101 / 146 | 52 / 98 / 154 |
| texts that fit twice, with 20 tokens of request | 99.8% | 99.8% | 99.8% | 99.8% |

The 60 dropped in each language are `shape`'s pictures (about 10,000
tokens each). The shared 8k tokenizer spends about as many tokens on the
same record in each language: a Ukrainian story record is 0.9–1.14
times as long as the English one of its type.

So a text, a request and its translation fit for nearly every text. The
exceptions are `episode` (11 of 144 Ukrainian texts and 1 English one
are too long twice) and whole `conversation` records (p90 267–286
tokens): those are translated turn by turn, not whole. Questions after
a translated text add 50–100 tokens and still fit for most stories.
The context itself is a config value, not a wall; raising it is a
training change of its own and is not proposed here.

## 4. The records

The sketches below are hand-written to show the shape; none is
generated output yet. A record goes in the file of the language its
request is in. Each file has requests from its language into each of
the other three and from each of them into its own: six directions per
file, and each of the twelve directions in two files, asked in a
different language each time.

### 4.1 `translate`: a text, a sentence or a question in another language

A new record kind. The text is a scene told in language A; the request,
in the file's language, asks for language B; the answer is the same
scene told in B, with the same layout, events, people and things.

```
Переклади англійською.
В автобусі Адам знайшов гаманець: у ньому були гроші й картка з ім'ям Марти.
< On the bus, Adam found a wallet with money in it and a card with Marta's name on it.
```

What is translated, from short to long: one sentence of a scene, a
question of a record with its answer, a one-paragraph text, and a text
with its questions and answers. The requests vary as the questions of
other kinds do: «Переклади англійською.», «Як це буде польською?», «Як
сказати іспанською: …», "Translate into Ukrainian.", "How do you say
this in Polish?", and the language names in each language's YAML with
their forms («англійською», «на англійську», «з англійської»; "into
English", "from English"; «al inglés», «del inglés»; «po angielsku», «na
angielski», «z angielskiego»).

A record of the corpus answers in one line: each `< ` line is one
assistant turn (`nsm.chat`). 65% of the texts are one paragraph and
translate into one line. Lists, dialogues and tables need an answer of
several lines, which the format does not have (decision D4).

### 4.2 Questions in another language than the text

A variant of the story and talk records, drawn per record as typed
questions are (`typos.TYPED`): the text in the file's language, the
questions and answers in another, or the text in another language and
the questions in the file's. The answer is in the language of its
question, or in the one a request names:

```
Катя мала кота. Вона віддала його Томові.
> Who has the cat now?
< Tom.
> Відповідай англійською: хто мав кота спочатку?
< Kate.
```

### 4.3 Another language in a conversation

In `conversation`, a user turn sometimes switches language, and the
reply follows the turn it answers; a request can also fix the language
for the turns after it («Давай далі англійською.», "Answer in Polish
from now on."). Recall questions («Що я спитав?») quote the earlier
turn in the language it was asked.

### 4.4 Words and meanings across languages

Questions with no text, answered from the concept cards and the
lexicon by id, as `about` answers from the cards:

- «Як англійською «кіт»?» → "Cat."; "What is «племінник» in English?" → "Nephew."
- the meaning of a word of another language, said in the file's
  language: "What does the Polish word «bratanek» mean?" → the English
  explication of that card;
- «Якою мовою це написано: «Kot śpi»?» → «Польською.»;
- a word that has no one-word translation is answered with its
  explication, not a guess.

## 5. Names in two languages

A translation keeps the people: «Охрім» in the Ukrainian text and
"Everette" in the English one is a different person. Translation
records draw their people from names both languages list, each with
its own case forms from its own `first_names.yaml`. Matched by a rough
transliteration, the lists share 114–635 first names per pair:

| | en | es | pl |
|---|---:|---:|---:|
| uk | 219 (Адам/Adam, Ілона/Ilona) | 114 (Іван/Iván, Інес/Inés) | 222 (Ізабела/Izabela, Ірена/Irena) |
| en | | 635 (Aaron/Aarón) | 365 (Abigail/Abigail) |
| es | | | 209 (Abdón/Abdon) |

The pairs go in a reviewed table in `nsm/langs/`, not a rule in Python.
Surnames and titles are left out of these records. Writing a name the
other language does not list (transliteration and the declension of
foreign names in Ukrainian and Polish) is a later step.

## 6. What the checks can and cannot see

A translation record passes, for each language in it, every check the
record of that language would pass: the validator reads the text in A
and the translation in B, and both give the same answers to the same
questions. A new check holds that every person, thing, number and
place the scene names in A is named in B. `nsm.test_language`
learns that a record has parts and checks the script of each against
its declared language.

What no check sees is a pack whose sentences say slightly different
things in different languages, as «dowód osobisty» and "a card with
her name on it" do. Each such pair becomes a wrong translation. Before
the first release, a tool lists the scene sentences whose content words
do not map to the same concept ids in both languages, for review.

## 7. Measuring

- **Bench.** A new `translate` skill in `bench/cases/*.yaml`: the six
  messages of §1 and their kind, about ten cases per language, with
  wordings kept out of the records as for the other bench cases.
- **Runs.** S and M with variant C on the release with these records,
  against the 0.17.0 runs: the whole bench, the new cases, and each
  language's valid and probe accuracy on the kinds that did not change.
  The last one asks whether parallel records help each language on its
  own. Two runs cost about $0.20.
- **Transfer.** If parallel records help, S on a corpus where one
  language lacks one kind (Ukrainian without `clock`, say), with and
  without translation records, probed on Ukrainian `clock`: whether a
  skill learned in three languages reaches the fourth through the
  translations.

## 8. Decisions

| | Question | Proposed |
|---|---|---|
| D1 | Which records | all four of §4 at once |
| D2 | Which file a record goes in | the language of its request; all twelve directions |
| D3 | Names | first names both languages list (§5); no transliteration yet |
| D4 | Texts of several lines | one-paragraph texts, sentences and questions now; an answer of several lines (consecutive `< ` lines read as one turn) in a proposal of its own |
| D5 | How many | about a tenth of each language's tokens: `translate` and §4.4 as kinds, §4.2 in about one story or talk record in ten, §4.3 in about one conversation in ten |
| D6 | Faithfulness | the same scene in both languages, each told by its own packs; the pack review of §6 before the release |
| D7 | Measuring | §7: the bench skill first, then S and M against 0.17.0, then the transfer run if the first runs gain |

## 9. Order of work

One PR each, code first, the datasets release after:

1. the bench's `translate` cases;
2. the name pairs and the language names in YAML, with their audit;
3. `translate` (§4.1), its checks and `nsm.test_language` for parts;
4. questions in another language (§4.2) and conversations (§4.3);
5. words and meanings (§4.4);
6. the pack review of §6 and its fixes;
7. the release, then the runs of §7.
