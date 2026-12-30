# Proposal: structured data formats

Status: **mostly decided** (2026-12-30). The owner took twelve of the
fifteen decisions, some with changes, and this text now gives them as
decided. Three wait for the owner: whether CSV headers are in English or
in the record's language (D5), how words are sorted (D6), and what probe
holds out (D10). No generation code has changed. [§13](#13-decisions)
lists every decision and where it stands.

The corpus tells almost everything as prose. A model trained on it has
seen one kind of Markdown table and numbered lists, and nothing else: no
CSV, JSON, YAML, HTML, headings or bullets. This proposal adds one record
type, `structured`. It shows twelve formats from several sides: reading
them, changing them, converting one into another, and finding and fixing
their mistakes. As with every other record type, the generator draws a
small world (rows of facts), writes it in a format, and computes each
answer from that world. The validator parses the text with the standard
library and finds each answer again.

## 1. What the corpus has now

Measured on datasets 0.33.1, English and Ukrainian train:

| | en | uk |
|---|---:|---:|
| train records | 82,415 | 87,481 |
| records with a Markdown table (`forms.table`) | 668 (0.8%) | 664 (0.8%) |
| lines that start a bullet (`- `, `* `) | 0 | 0 |
| lines that start with a number and a dot (the `listed` form and others) | 6,070 | 6,124 |
| the characters `{`, `}`, a tab, `` ` `` | 0 | 0 |
| `<table`, `<td`, `<li` | 0 | 0 |

Every table has the same shape: two columns («Хто | Що» or «Що | Де»),
two or three rows, and the lead line «На початку:». The table holds the
story's opening and the story goes on below it.

What the runs say (`training/forms.py` on branch `eval/forms-accuracy`,
qwen3-l-c-e10 on datasets 0.24.0, three seeds):

- Table records score the same as plain prose of the same record types,
  within 0–1 pp on valid and on probe. So do the answers that only the
  table holds.
- The dialogue form scores 13–25 pp lower, because the model confuses
  the speaker with the person addressed. That is a matter of story
  forms, not of formats, and this proposal does not touch it.
- Bench v4.0.0 on the same branch adds `table`, `json`, `yaml` and
  `table_prose` cases in en, es, pl and uk. Some keep train's shape
  (`transfer`) and some go past it: more rows, a third column, JSON and
  YAML (`beyond`).

So reading the one table shape train has is not a weakness. The weakness
is everything else: a model has never seen `{"a": 1}`, so it has
nothing to read JSON with, let alone write it. Stories are also the wrong carrier for formats. A
story's opening has two or three facts, so a table drawn from it never
needs sorting, filtering, a sum or a conversion. Formats need records of
their own, built around tasks on data.

## 2. The record type

### 2.1 One type, four families

`structured` is one record type. It is registered once in `ONE_PASS`
of `nsm/core/kinds.py` for the release's fixed sample, and training
draws it fresh every epoch, as it does the symbolic skills (§8). It has
four families of kinds:

| family | kinds | an answer is |
|---|---|---|
| `read` | lookup by row and key, count, filter, sum, the most and the least, a yes-no about a cell | one line |
| `transform` | sort rows by a column, sort keys, align columns, add, remove or rename a column or key, select fields, filter rows into the same format | a block |
| `convert` | any format into any other that can hold the same data; text into a table | a block |
| `repair` | is it valid, what is wrong, fix it | one line, then a block |

One type keeps a single size row in the release table, a single checker
in `CHECKS` and a single `concepts.IDS` entry. Families and kinds are
tags of a record, as symbolic kinds are. They give the counts and the
hold-outs, and `training.structured` reports accuracy by them (§9.2).

The tags go into `records.yaml` as a new field, `tags`. Examples:
`structured:convert`, `kind:sort_keys`, `from:csv`, `to:json`,
`held:pair`. The explorer filters by them, and `training.structured`
reads them instead of parsing the text. The field is open to every type.
`access` and the books already carry tags inside the release
(`Item.tags`), and `records.yaml` drops them today. The field is new to
the file's format, so it comes in the major release that D2 brings
anyway (D1).

Code layout. PRINCIPLES 7 keeps a module under about 250 lines, so the
type is a package:

| file | what it does |
|---|---|
| `nsm/core/structured/__init__.py` | `records(lang)` and `iter_records(lang)`, in a fixed order |
| `nsm/core/structured/world.py` | draws a table: a schema, its columns, its rows, from `schemas.yaml` and the worlds the corpus already has |
| `nsm/core/structured/write.py` | one writer per format and style (§2.3) |
| `nsm/core/structured/tasks.py` | the kinds: what each asks, and its answer computed from the drawn rows |
| `nsm/core/structured/defects.py` | the mistakes `repair` puts in, one function per mistake |
| `nsm/core/structured/schemas.yaml` | the schemas and their columns, value kinds, English identifiers and hold-outs: data, not code |
| `nsm/structured_read.py` | the validator's readers, one per format; the generator never imports it |
| `nsm/test_structured.py` | unit tests |

The rest of the [Extending](../extending.md#a-record-type) table is as
for any type: `realize.py` loads the language file (§4) in place of a
`grammar.yaml` section, `release.py` gets a size row,
`concepts/__init__.py` gets `structured_ids`, `audit.py` gets the forms
the file must have, `validate.py` gets `CHECKS["structured"]`, and
`README.md` and [Record types](../records.md) get their rows.

### 2.2 The world: rows of facts the corpus already knows

A record's world is a small table: a **schema** (what each row is), the
columns it uses, and the rows. All of it is drawn from things the corpus
already says, so a format record brings no new facts and few new words
(PRINCIPLES 6):

| schema | columns (2–6 drawn) | values from |
|---|---|---|
| `people` | name, age, city, work, language, pet | names lists, geography cities, `people` works, languages |
| `pets` | name, animal, age, owner, colour, vaccinated | animal names, objects' colours, people |
| `shopping` | item, price, count, shop, total | food and things of `objects.yaml`, `estimate` prices |
| `things` | thing, colour, where, owner | objects, colours, spots of the stories |
| `week` | day, hour, task, who | `calendar` days, `clock` hours, `steps` jobs |
| `scores` | player, game, points, won | people, `game` names |
| `family` | name, mother, father, born | `relation` families, `history` years |
| `choir` | name, town, members, since | `people` groups |
| `trips` | from, to, hours, by | geography cities, `estimate` trip parts |
| `plants` | plant, height, watered, where | `science` living things, spots |
| `rooms` | room, things, lamps, window | rooms and objects of the stories |
| `shelves` | shelf, books, cups, empty | objects, counts |

A column has a value kind: a name, a word of a class, a whole number in
a range, a yes-no, or a short phrase. It also has an English identifier
(`name`, `age`, `city`), and the schema gives the column a role
(`key` for the column that names a row). `schemas.yaml` holds all of
this, so a new schema is a YAML record. Drawn people take names from the
same names lists as every other record, the held-out ones included
(§7).

A table is drawn once and then written in every format the record needs,
so the input and the answer of a conversion are two writings of one
world. The answer to a question comes from the rows, never from text.

### 2.3 Twelve formats, and the styles within each

| id | format | styles drawn |
|---|---|---|
| `md_table` | Markdown table | compact `\| a \| b \|` with `\|---\|`; padded and aligned; alignment colons `:---`, `---:` |
| `md_list` | Markdown bullets | `- ` or `* `; one row a line (`- Оля, 34, Львів`); a row and its fields nested two spaces in |
| `md_numbered` | numbered list | `1. ` or `1) `; one row a line |
| `md_headings` | headings | `## Оля` for each row, its fields as bullets under it; `#` for the title where there is one |
| `csv` | comma-separated | `,` or `;`; quotes only where a value holds the separator or a quote |
| `tsv` | tab-separated | tabs |
| `json` | JSON | a list of objects one per line; pretty with indent 2; all on one line; an object keyed by the row's key; one object for one row |
| `yaml` | YAML, as `yamlio` reads it | a list of mappings; one mapping for one row; inline lists `[a, b]` |
| `kv` | key: value lines | `Ім'я: Оля`, rows apart by a line `---` |
| `fixed` | aligned plain text | columns padded with spaces, two between them, no rules; numbers to the right or the left |
| `html_table` | HTML table | `<table>`, a row a line, `<th>` header cells |
| `html_list` | HTML list | `<ul>` or `<ol>`, an `<li>` a line |

`text` is a thirteenth source for `read` and `convert`: the same rows
told in sentences, in the words of the record types that already say
them («Ярослав — водій, йому 34 роки.», «Чашка стоїть на столі.»). It is
the control a table is compared with, as `table_prose` is in the bench.
It is a source only. Writing rows as text is what the corpus does
everywhere else.

Some formats cannot hold some shapes: a list value (`singers: [Оля,
Тарас]`) fits JSON, YAML, `md_headings` and `kv`, but not a table.
Each format declares the shapes it holds in `schemas.yaml`. A conversion
is drawn only between two formats that both hold the record's shape.

Values are written verbatim in every format («Оля», «Львів», «34»).
The names of columns depend on the kind of format (D5):

- **JSON and YAML** always use the English identifiers of
  `schemas.yaml` as keys (`name`, `age`, `city`), one plain word where
  one will do, in every language. No record has a key in Cyrillic or in
  any other script.
- **Markdown, HTML, `fixed`, lists, headings and `kv`** use headers and
  labels in the record's language («Ім'я», «Вік», «Місто»).
- **CSV and TSV** see both in real life. An export from a program has
  English headers, and a spreadsheet saved as CSV has headers in its
  language. The proposal is half and half; this is still open (D5).

A conversion keeps every name as it is, and never turns «Ім'я» into
`name`. So conversion records name their columns with the English
identifiers in every format, tables included. Tables with headers in the
record's language come in reading, transforming and repairing records,
never in a conversion. A yes-no follows the formats: JSON, YAML, CSV and
TSV write `true`/`false`, and the human formats write the language's yes
and no («так», «ні»). The record never states this rule; a model learns
it from the examples, as people do. A change of a name is a `transform`
of its own (rename).

### 2.4 A record

A record is the input, then requests and answers, in the corpus's usual
`>`/`<` turns. Each of the following is drawn:

- **A lead line** or none: «Файл people.csv:», «Ось таблиця:», «Дані:».
  A file name gives the format away, as it does in real life, so half
  the leads name no format.
- **The input** bare, or in a fence with its language tag (```` ```json ````
  or a plain ```` ``` ````).
- **The request** after the input, or before it in the same turn («>
  Упорядкуй ключі за абеткою.» and then the data).
- **One to four turns.** `read` records ask two to four questions of one
  table. A `repair` record asks whether the input is valid, then asks
  for the fix.

An answer of one line is a `< ` line as in every other record. An
answer of several lines is a fenced block that opens on the answer line:

````text
> Запиши цю таблицю як CSV.
< ```csv
name,age,city
Оля,34,Львів
```
````

No record has a fence now (0 in train), so the rule changes how no
existing record is read: **an answer line that opens a fence runs to the
line that closes it.** That touches `nsm.chat._turns`, the answer spans
and `plain_of` in `training/data.py` (the plain layout then keeps the
input alone, as a document), the first-line reply of
`training/evaluate.answer_rows`, and the reply parsing of `bench/run.py`.
By the changelog's rule this is a change of how a record is laid out,
so the datasets release that brings it is a major step. The translation
proposal left "an answer of several lines" to a proposal of its own
([D4](translation.md#8-decisions)) and named the other way, consecutive
`< ` lines read as one turn. D2 in §13 compares the two.

In the chat template the block is the assistant's message itself, fence
and all, with no `<`. The records are stored in the `>`/`<` format like
every other. Training reads them in the layouts its config draws (chat
0.4, corpus 0.4 and plain 0.2 in qwen3-l-c-e10), then in the chat
template alone in the chat phase, and the bench asks in the template.
The plain layout keeps only the input, which makes it a document of
data, and that is worth reading too.

The corpus format sets four rules on every format, and the validator
holds each record to them:

1. No empty line inside a record: train.txt separates records by an
   empty line. `kv` records are separated by `---`, and headings get no
   empty line after them.
2. No line starts with `> ` or `< `. That rules out Markdown quotes. HTML
   lines start with `<t`, `<u`, `<l` or `</`, never with `< `.
3. No line ends with a space (`nsm.test_edges`), so `fixed` text trims
   the padding at the end of a line.
4. A record fits the context (§6).

## 3. The tasks and their answers

Each kind below computes its answer from the drawn rows. The validator
reads that answer back from the text (§5). The example records are
hand-written to show the shape; none is generated output yet. They are
correct to the byte: the JSON parses, the broken inputs fail with the
error named, the aligned tables were checked by script, and the sums
add up. Each family shows four records in Ukrainian and the same four in
English; §3.3 has one more.

### 3.1 Reading

| kind | asks | answer from the rows |
|---|---|---|
| `lookup` | a cell by its row and column: «Скільки років Марті?», «Яке значення поля «age» у Зірки?» | the cell |
| `count` | rows in all, or those that hold a value: «Скільки людей живе у Львові?» | the count, and who where they are few |
| `filter` | the rows that meet a condition on one column: «дорожчі за 40», «сині», «щеплені» | their keys in table order |
| `sum` | a column's total, or a price times a count | the number, with its steps as `estimate` gives them |
| `extreme` | the most and the least: «Хто найстарший?» | the row's key and its value |
| `yesno` | a cell against a value: «Чи щеплений Бровко?» | yes or no, as often one as the other |

The questions reuse the question templates of the types that already ask
of these facts (`people`, `estimate`, the stories), with the cases they
need («Марті», «у Львові»). Questions about a cell by its field name
(«Яке значення поля «age»…») come from `structured.yaml`. Values in the
answers are written as the data writes them (digits). Counts are said as
the other records say them.

````text
| Ім'я | Вік | Місто |
|---|---|---|
| Оля | 34 | Львів |
| Тарас | 41 | Київ |
| Марта | 27 | Львів |
| Назар | 19 | Одеса |
> Скільки років Марті?
< 27.
> Скільки людей у таблиці живе у Львові?
< Двоє: Оля й Марта.
> Хто найстарший?
< Тарас, йому 41 рік.
> Скільки їм років разом?
< 121: 34 + 41 + 27 + 19 = 121.
````

````text
| Name | Age | City |
|---|---|---|
| Kate | 34 | Paris |
| Paul | 41 | Madrid |
| Anna | 27 | Paris |
| Tom | 19 | Warsaw |
> How old is Anna?
< 27.
> How many people in the table live in Paris?
< Two: Kate and Anna.
> Who is the oldest?
< Paul, he is 41.
> How old are they all together?
< 121: 34 + 41 + 27 + 19 = 121.
````

````text
Файл покупки.csv:
товар,ціна,кількість
хліб,28,3
молоко,42,2
яблука,35,4
сир,120,1
> Які товари дорожчі за 40 гривень?
< Молоко й сир.
> Скільки коштують усі яблука?
< 140 гривень: 35 × 4 = 140.
> Скільки рядків даних у файлі?
< Чотири.
````

````text
File shopping.csv:
item,price,count
bread,28,3
milk,42,2
apples,35,4
cheese,120,1
> Which items cost more than 40 dollars?
< Milk and cheese.
> How much do all the apples cost?
< 140 dollars: 35 × 4 = 140.
> How many rows of data does the file have?
< Four.
````

````text
```json
[
  {"name": "Мурко", "animal": "кіт", "age": 3, "vaccinated": true},
  {"name": "Бровко", "animal": "собака", "age": 7, "vaccinated": false},
  {"name": "Зірка", "animal": "кіт", "age": 1, "vaccinated": true}
]
```
> Чи щеплений Бровко?
< Ні.
> Скільки котів у списку?
< Два: Мурко й Зірка.
> Яке значення поля «age» у Зірки?
< 1.
````

````text
```json
[
  {"name": "Tiger", "animal": "cat", "age": 3, "vaccinated": true},
  {"name": "Rex", "animal": "dog", "age": 7, "vaccinated": false},
  {"name": "Star", "animal": "cat", "age": 1, "vaccinated": true}
]
```
> Is Rex vaccinated?
< No.
> How many cats are on the list?
< Two: Tiger and Star.
> What is the value of "age" for Star?
< 1.
````

````text
<table>
<tr><th>Річ</th><th>Колір</th><th>Де</th></tr>
<tr><td>Чашка</td><td>Синя</td><td>На столі</td></tr>
<tr><td>Книжка</td><td>Червона</td><td>На полиці</td></tr>
<tr><td>М'яч</td><td>Синій</td><td>Під ліжком</td></tr>
</table>
> Де м'яч?
< Під ліжком.
> Які речі сині?
< Чашка й м'яч.
> Що лежить на полиці?
< Книжка.
````

````text
<table>
<tr><th>Thing</th><th>Colour</th><th>Where</th></tr>
<tr><td>Cup</td><td>Blue</td><td>On the table</td></tr>
<tr><td>Book</td><td>Red</td><td>On the shelf</td></tr>
<tr><td>Ball</td><td>Blue</td><td>Under the bed</td></tr>
</table>
> Where is the ball?
< Under the bed.
> Which things are blue?
< The cup and the ball.
> What is on the shelf?
< The book.
````

### 3.2 Transforming

| kind | request | answer |
|---|---|---|
| `sort_rows` | by a column, up or down: «від найстаршого», «за абеткою» | the same format, rows in the new order; numbers by value, words by the language's alphabet |
| `sort_keys` | the keys of each object or mapping «за абеткою» | the same format, keys in order |
| `align` | pad a Markdown table or plain text so the columns line up; numbers to the right where asked | the padded text, widths by the longest cell |
| `add_column` | a column given by a rule («ціна, помножена на кількість») or by a fact of the text («Тарас живе в Києві») | the format with the new column last, or where asked |
| `drop_column` | one or two columns away | the rest, in order |
| `rename` | a column or key gets a new name | the same with the name changed everywhere |
| `select` | only these fields, in this order | those fields |
| `filter_rows` | only the rows that meet a condition, as `read.filter` but written out | the kept rows |

Requests may chain two operations («Додай…, а … прибери»), never more.
Sorting words uses the alphabet in each language's `grammar.yaml`
(`words.alphabet`), not code points. In Ukrainian the two differ for
small letters: by the alphabet «груша, інжир, яблука», by code points
«груша, яблука, інжир», since `і` (U+0456) comes after `я` (U+044F).
Spanish `ñ` and Polish `ł` differ the same way. Keys are English
identifiers (D5), which sort the same either way, so this matters only
for rows sorted by a word. D6 covers this.

````text
| Ім'я | Вік |
|---|---|
| Оля | 34 |
| Тарас | 41 |
| Марта | 27 |
> Упорядкуй рядки за віком, від найстаршого.
< ```
| Ім'я | Вік |
|---|---|
| Тарас | 41 |
| Оля | 34 |
| Марта | 27 |
```
````

````text
| Name | Age |
|---|---|
| Kate | 34 |
| Paul | 41 |
| Anna | 27 |
> Sort the rows by age, the oldest first.
< ```
| Name | Age |
|---|---|
| Paul | 41 |
| Kate | 34 |
| Anna | 27 |
```
````

````text
> Упорядкуй ключі за абеткою.
{"city": "Львів", "age": 34, "name": "Оля", "work": "лікарка"}
< ```json
{"age": 34, "city": "Львів", "name": "Оля", "work": "лікарка"}
```
````

````text
> Sort the keys alphabetically.
{"city": "Paris", "age": 34, "name": "Kate", "work": "doctor"}
< ```json
{"age": 34, "city": "Paris", "name": "Kate", "work": "doctor"}
```
````

````text
| Товар | Ціна | Кількість |
|---|---|---|
| хліб | 28 | 3 |
| молоко | 42 | 2 |
| сир | 120 | 1 |
> Вирівняй стовпці пробілами, числа — праворуч.
< ```
| Товар  | Ціна | Кількість |
|--------|-----:|----------:|
| хліб   |   28 |         3 |
| молоко |   42 |         2 |
| сир    |  120 |         1 |
```
````

````text
| Item | Price | Count |
|---|---|---|
| bread | 28 | 3 |
| milk | 42 | 2 |
| cheese | 120 | 1 |
> Align the columns with spaces, numbers to the right.
< ```
| Item   | Price | Count |
|--------|------:|------:|
| bread  |    28 |     3 |
| milk   |    42 |     2 |
| cheese |   120 |     1 |
```
````

````text
товар,ціна,кількість
хліб,28,3
молоко,42,2
сир,120,1
> Додай стовпець «сума»: ціна, помножена на кількість. Стовпець «кількість» прибери.
< ```csv
товар,ціна,сума
хліб,28,84
молоко,42,84
сир,120,120
```
````

````text
item,price,count
bread,28,3
milk,42,2
cheese,120,1
> Add a column "total": the price times the count. Remove the column "count".
< ```csv
item,price,total
bread,28,84
milk,42,84
cheese,120,120
```
````

`select` and `rename` look the same in YAML: «Залиш тільки поля
«name» й «owner», а «owner» назви «keeper».» turns four fields of each
pet into `name` and `keeper`.

### 3.3 Converting

`convert` writes the record's rows from one format into another. The
twelve formats give 12 × 11 = 132 ordered pairs, and `text` as a source
12 more, fewer once shapes are checked (§2.3). The request names the target
format: «Запиши як CSV», «Перетвори цей CSV на JSON», «Те саме в YAML»,
«Зроби з цього таблицю Markdown». It may also name a style («числа без
лапок», «з відступом у два пробіли», «в один рядок») or column names
where the source has none (a list into a table). Without one, the target
takes its default style (`schemas.yaml`).

````text
| name | age | city |
|---|---|---|
| Оля | 34 | Львів |
| Тарас | 41 | Київ |
| Марта | 27 | Біла Церква |
> Запиши цю таблицю як CSV.
< ```csv
name,age,city
Оля,34,Львів
Тарас,41,Київ
Марта,27,Біла Церква
```
````

````text
| name | age | city |
|---|---|---|
| Kate | 34 | Paris |
| Paul | 41 | Madrid |
| Anna | 27 | New York |
> Write this table as CSV.
< ```csv
name,age,city
Kate,34,Paris
Paul,41,Madrid
Anna,27,New York
```
````

````text
name;animal;age
Мурко;кіт;3
Бровко;собака;7
> Перетвори цей CSV на JSON: список об'єктів, числа без лапок.
< ```json
[
  {"name": "Мурко", "animal": "кіт", "age": 3},
  {"name": "Бровко", "animal": "собака", "age": 7}
]
```
````

````text
name;animal;age
Tiger;cat;3
Rex;dog;7
> Turn this CSV into JSON: a list of objects, numbers without quotes.
< ```json
[
  {"name": "Tiger", "animal": "cat", "age": 3},
  {"name": "Rex", "animal": "dog", "age": 7}
]
```
````

````text
```json
{
  "name": "Хор «Струмок»",
  "city": "Полтава",
  "members": 24,
  "singers": ["Оля", "Тарас"]
}
```
> Те саме в YAML.
< ```yaml
name: Хор «Струмок»
city: Полтава
members: 24
singers: [Оля, Тарас]
```
````

````text
```json
{
  "name": "Blue River Choir",
  "city": "Lyon",
  "members": 24,
  "singers": ["Kate", "Paul"]
}
```
> The same in YAML.
< ```yaml
name: Blue River Choir
city: Lyon
members: 24
singers: [Kate, Paul]
```
````

````text
Список покупок:
- хліб — 2
- молоко — 1
- яблука — 6
> Зроби з цього таблицю Markdown зі стовпцями «item» і «count».
< ```
| item | count |
|---|---|
| хліб | 2 |
| молоко | 1 |
| яблука | 6 |
```
````

````text
Shopping list:
- bread — 2
- milk — 1
- apples — 6
> Make this a Markdown table with the columns "item" and "count".
< ```
| item | count |
|---|---|
| bread | 2 |
| milk | 1 |
| apples | 6 |
```
````

`kv` into `fixed` gives the plainest form of a table:

````text
name: Оля
age: 34
work: лікарка
---
name: Тарас
age: 41
work: водій
> Покажи ці записи таблицею з вирівняними стовпцями, без рисок.
< ```
name   age  work
Оля    34   лікарка
Тарас  41   водій
```
````

### 3.4 Repairing and validating

A `repair` record holds either a valid input or one broken by exactly
one mistake, half and half. Each mistake belongs to the formats where it
can happen:

| mistake | formats | how the validator sees it |
|---|---|---|
| a missing comma | `json` | `json.loads` fails with "Expecting ',' delimiter" |
| a missing closing quote | `json`, `csv` | "Unterminated string"; `csv` reads a field across the separator |
| a trailing comma, single quotes | `json` | `json.loads` fails |
| a missing bracket | `json` | `json.loads` fails at the end |
| inconsistent indentation | `yaml`, `md_list` | the strict indent check (§5): a step that is not two spaces, or a sibling at another depth |
| no space after a colon | `yaml`, `kv` | the line has no `: ` |
| a row with too few or too many cells | `csv`, `tsv`, `md_table`, `html_table` | the row's cell count differs from the header's |
| a value with the separator, unquoted | `csv` | one cell too many in that row |
| a missing separator row | `md_table` | the second line is not `\|---\|…` |
| an unclosed or crossed tag | `html_table`, `html_list` | `html.parser` with a stack of open tags |

The questions are: whether it is valid («Чи правильний цей JSON?» `<
Так.` or `< Ні: …`), what is wrong («Що не так?», «Знайди помилку»), and
the fix («Виправ його.»). They are worded as widely as people word them:
«Чому це не читається?», «Перевір цей YAML.», «Python пише
`JSONDecodeError: Expecting ',' delimiter`. Що не так?». A missing value
may be filled from a sentence of the text, as in the CSV below.

The answer says where the mistake is in every way a person would (D8).
Each way is drawn only where it is natural, and the validator checks
each against the text:

| # | where it is | uk | en | used for | checked by |
|---|---|---|---|---|---|
| 1 | the text before it | «після "age": 34 бракує коми» | "a comma is missing after "age": 34" | any | the quoted text ends where the reader's error is |
| 2 | between two things | «між 34 і "city" бракує коми» | "between 34 and "city"" | JSON, CSV | both quoted parts flank the error |
| 3 | a line number | «у рядку 4» | "on line 4" | any | the line the error is on |
| 4 | line and column, as a parser says | «рядок 4, позиція 3» | "line 4, column 3" | JSON, YAML | `JSONDecodeError.lineno`, `.colno`; the indent check's place |
| 5 | the row it is in | «у записі Тараса», «у рядку Тараса» | "in Paul's record" | rows | the row whose key it names |
| 6 | the row's place | «у другому об'єкті», «у третьому рядку таблиці» | "in the second object" | rows, lists | counted |
| 7 | the field or column | «у полі «age»», «у стовпці «Місто»» | "in the field "age"" | JSON, YAML, tables, CSV | the key or column it names |
| 8 | the line quoted | «Ось рядок із помилкою: `   age: 41`» | "This line is wrong: …" | any | a line of the input, the wrong one |
| 9 | a caret under the line | the line quoted, and under it `^` at the place, then «тут бракує коми» | the same | one line | the caret's column |
| 10 | the right fragment | «Має бути `"age": 34,`» | "It should be `"age": 34,`" | any | the fragment is in the fix and not in the input |
| 11 | a diff | the wrong line with `-`, the right one with `+` | the same | any | `difflib` of input and fix |
| 12 | the edges | «наприкінці», «в останньому рядку», «перед закривною дужкою» | "at the end", "before the closing bracket" | a missing bracket, the last row | the error's position |
| 13 | no place, where only one can be meant | «Бракує закривної дужки.» | "A closing bracket is missing." | mistakes that occur once | only one such place exists |
| 14 | the tool's message, explained | «`Expecting ',' delimiter: line 4 column 3` означає, що після 34 бракує коми.» | "… means a comma is missing after 34." | JSON | the message is what `json.loads` raises |

An answer may join a place, a cause and the fix in any order, and may
use two ways at once («у рядку 4, після "age": 34»). The same holds for
every kind of §3. Each request and each answer frame has many wordings
in `structured.yaml`, typed ones among them, because a model learns the
wordings it is shown and few beyond them. Many forms of a fact moved
new wordings where more lead-ins did not (F42, F36).

````text
{
  "name": "Оля",
  "age": 34
  "city": "Львів"
}
> Чи правильний цей JSON?
< Ні: після "age": 34 бракує коми.
> Виправ його.
< ```json
{
  "name": "Оля",
  "age": 34,
  "city": "Львів"
}
```
````

````text
{
  "name": "Kate",
  "age": 34
  "city": "Paris"
}
> Is this JSON valid?
< No: a comma is missing after "age": 34.
> Fix it.
< ```json
{
  "name": "Kate",
  "age": 34,
  "city": "Paris"
}
```
````

````text
- name: Оля
  age: 34
- name: Тарас
   age: 41
> Знайди помилку в цьому YAML.
< У рядку «age: 41» три пробіли відступу, а в інших — два.
> Виправ її.
< ```yaml
- name: Оля
  age: 34
- name: Тарас
  age: 41
```
````

````text
- name: Kate
  age: 34
- name: Paul
   age: 41
> Find the mistake in this YAML.
< The line "age: 41" is indented by three spaces, the others by two.
> Fix it.
< ```yaml
- name: Kate
  age: 34
- name: Paul
  age: 41
```
````

````text
Тарас живе в Києві.
ім'я,вік,місто
Оля,34,Львів
Тарас,41
Марта,27,Одеса
> Чи всі рядки цього CSV повні?
< Ні: у рядку Тараса два значення, а стовпців три. Бракує міста.
> Доповни його з тексту.
< ```csv
ім'я,вік,місто
Оля,34,Львів
Тарас,41,Київ
Марта,27,Одеса
```
````

````text
Paul lives in Madrid.
name,age,city
Kate,34,Paris
Paul,41
Anna,27,Warsaw
> Are all the rows of this CSV complete?
< No: Paul's row has two values, and there are three columns. The city is missing.
> Fill it in from the text.
< ```csv
name,age,city
Kate,34,Paris
Paul,41,Madrid
Anna,27,Warsaw
```
````

````text
{"item": "хліб", "price": 28, "where": "у крамниці}
> Що не так із цим JSON?
< Рядок "у крамниці не має закривних лапок.
````

````text
{"item": "bread", "price": 28, "where": "at the shop}
> What is wrong with this JSON?
< The string "at the shop has no closing quote.
````

## 4. The data of each language

All words of the type live in one new file per language,
`nsm/langs/<code>/structured.yaml`, loaded by `Language` as `contrast.yaml`
is. The language-neutral part (schemas, value kinds, English identifiers,
format shapes, hold-outs) is `nsm/core/structured/schemas.yaml`. No code
branches on a language code. Everything a language does its own way is a
value of its file:

```yaml
# nsm/langs/uk/structured.yaml (a sketch)
columns:                         # a schema's column (its key is the English id of schemas.yaml): header, noun
  name:   {header: Ім'я, noun: ім'я}
  age:    {header: Вік, noun: вік}
  city:   {header: Місто, noun: місто}
  price:  {header: Ціна, noun: ціна, unit: гривень}
schemas:                         # a schema's own words: a file name, a list's title
  shopping: {file: [покупки, кошик], title: [Список покупок, Покупки]}
formats:                         # how a request names a format
  md_table: [таблиця Markdown, таблиця]
  csv: [CSV, файл CSV]
  json: [JSON]
  fixed: [таблиця з вирівняними стовпцями, без рисок]
values: {true: так, false: ні}   # a yes-no in the human formats
leads: ["Файл {file}.{ext}:", "Ось таблиця:", "Дані:", ""]
ask:                             # each kind's requests, several wordings, and typed ones
  sort_rows: ["Упорядкуй рядки за {field:ins}, {order}.", "відсортуй за {field:ins}"]
  sort_keys: ["Упорядкуй ключі за абеткою.", "Відсортуй ключі."]
  convert:   ["Запиши це як {format}.", "Перетвори {source:acc} на {format}.", "Те саме в {format}."]
  valid:     ["Чи правильний цей {format}?", "Тут усе правильно?"]
order: {up: від найменшого, down: від найбільшого, alpha: за абеткою}
answers:                         # frames of the one-line answers the validator reads back
  count_who: "{n}: {who}."
  missing_comma: "Ні: після {before} бракує коми."
  short_row: "Ні: у рядку {row:gen} {n} значення, а стовпців {m}."
```

The English file has the same keys: `header: Name`, `unit: dollars`,
«Sort the rows by {field}, {order}.». Spanish, Polish, German and French
follow, since the release tells every type in six languages, and so does
the bench (D11).

What else the type takes from data that already exists:

- **Names and their cases**: the names lists and `Language.noun`, as the
  `people` and `propername` records use them.
- **Cities, objects, colours, spots, works, days, hours**: the worlds of
  geography, `objects.yaml`, the stories, `people`, `calendar` and `clock`,
  with their forms in each language.
- **The alphabet**: `words.alphabet` in `grammar.yaml`, used for sorting
  and for checking a sort.
- **The quotation marks** of the requests: the language's own
  («…» in uk and es, “…” in en, „…” in pl), as PRINCIPLES 16 asks. JSON
  keeps its `"`. In uk, a value may hold «», as in «Хор «Струмок»», and
  JSON leaves those quotes as they are.

Keys. In every language, JSON and YAML keys are the English
identifiers of `schemas.yaml`, never words of a language file (§2.3,
D5). The headers of the human formats come from each language's
`columns`. Whether a CSV has English headers or the language's is a
share in `schemas.yaml`, not a branch.

New concept cards. `list` and `value` exist. `table` and `key` exist
only as the furniture and the thing that opens a lock, so the senses of
data need cards of their own: a table of data, a row, a column, a key
(field), a file, and a mistake in writing. The format names (JSON, CSV,
YAML, HTML, Markdown) are names, like a language's name, not cards. A
few column words are new to the corpus («щеплений», «полита», «висота»,
«бали»). Each needs its forms in `molecules.yaml` and its card, and
`nsm.audit` lists any that are missing. A schema whose words a language
lacks is not drawn in it, as `Language.supports` does for scenarios.

## 5. What the validator checks

`CHECKS["structured"]` reads each record from its text alone, using only
the standard library and the repo's `yamlio`. The readers are written
apart from the writers: a writer's bug does not hide behind a reader
made from the same code.

| format | reader |
|---|---|
| `json` | `json.loads`, keys in their order (`object_pairs_hook` also refuses a key given twice) |
| `csv`, `tsv` | `csv.reader` with the separator the first line uses (`csv.Sniffer` is not needed: the separators are only `,`, `;` and a tab) |
| `yaml` | `yamlio.loads` for a list of mappings. A single mapping is read after wrapping it as one record (`- ` in front, two spaces under), because `yamlio` reads only a list of records at the top. Before that, a strict indent check, because `yamlio` takes three spaces for one step without a word (`depth = spaces // 2`) |
| `html_table`, `html_list` | `html.parser.HTMLParser` with a stack of open tags; a cell's text by `handle_data` |
| `md_table` | lines between `\|`, cells split on `\|`, the second line all of `-`, `:` and `\|` |
| `md_list`, `md_numbered`, `md_headings` | the markers `- `, `* `, `1. `, `1) `, `#` and two-space nesting |
| `kv` | `key: value` lines, rows apart at `---` |
| `fixed` | the columns found by the runs of two or more spaces in the header, every row cut at those places |
| `text` | the sentence templates of the type it came from, as that type's checker reads them |

Then, by family:

- **read**: the reader gives the rows. The question is matched to a
  request of `structured.yaml` (or to a template of the type whose
  question it reuses), which names the kind, the column and the row. The
  answer is computed from the parsed rows and compared to the answer
  line, read back through its frame (a count word, a list joined by «й»,
  a sum with its steps).
- **transform** and **convert**: the input is parsed, the request
  recognised (its kind, columns, order, target format and style), the
  operation applied to the parsed rows, and the answer block parsed in
  the target format. The two must be equal as data, keys and rows in
  order. The answer's text must also be the target format written in its
  style: `json.dumps(…, ensure_ascii=False, indent=2)` for pretty JSON,
  one `json.dumps` per line for a list of objects; for a table, every
  `|` of a column at the same place and every cell padded to the longest
  (`align`); for CSV, `csv.writer` with the record's separator. A
  conversion keeps every name as it is. So a model can learn both what to
  write and how.
- **repair**: a "valid" input must parse. A broken one must fail in its
  reader with the mistake its answer names (the error message of
  `json.loads`, the bad cell count, the open tag, the bad indent). The
  fixed block must parse and differ from the input by that one change
  and nothing else (`difflib.SequenceMatcher`: one insertion, deletion or
  replacement at the mistake). Whichever way the answer says where the
  mistake is (§3.4), it must point at the mistake: the quoted text right
  before it, the line and column the reader reports, the row, the field,
  the caret's column, the diff. A value filled in must be the one a
  sentence of the text gives.
- **rules of the corpus format** (§2.4): no empty line, no line starting
  with `> ` or `< `, no space at a line's end, the length cap.

`nsm.guess` (questions a reader could answer without the text) gets
three rules: «Чи правильний…?» says yes in half the records; `filter`
answers are no longer the first row more often than chance; a `lookup`
cell is not the same value in most records of a column.
`nsm/test_structured.py` breaks each answer kind on purpose and checks
that the validator catches it: a swapped row, a key left unsorted, a
cell one space short, a comma fixed in the wrong place.

## 6. Size and tokens

All models read 512 tokens, and a longer record is dropped whole
(`training/data.py`). Train now has 67 English and 56 Ukrainian records
over 511, all of them `shape` drawings. The mean train record is 82
tokens in English and 83 in Ukrainian. The table stories average 126.

The cost of the formats, with the current tokenizer
(`bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits`), tokens for the same
rows (people: name, age, city, work, language) in each format. JSON and
YAML have English keys as D5 sets, with Ukrainian values in the uk rows:

| rows × columns | md | md aligned | csv | fixed | yaml | kv | bullets | headings | JSON a line each | JSON pretty | JSON one line | HTML |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uk 3 × 3 | 57 | 67 | 43 | 44 | 58 | 76 | 58 | 67 | 116 | 134 | 111 | 177 |
| uk 4 × 3 | 69 | 84 | 54 | 54 | 76 | 101 | 76 | 88 | 154 | 178 | 148 | 220 |
| uk 6 × 5 | 145 | 183 | 132 | 126 | 179 | 242 | 209 | 227 | 394 | 442 | 386 | 472 |
| uk 9 × 5 | 212 | 269 | 194 | 187 | 276 | 372 | 321 | 348 | 594 | 666 | 583 | 678 |
| en 3 × 3 | 48 | 59 | 38 | 37 | 53 | 62 | 53 | 59 | 114 | 132 | 109 | 172 |
| en 6 × 5 | 120 | 156 | 121 | 100 | 157 | 202 | 169 | 205 | 385 | 433 | 377 | 460 |
| en 9 × 5 | 171 | 216 | 178 | 145 | 238 | 307 | 256 | 310 | 580 | 652 | 569 | 661 |

TSV costs what CSV does. JSON and HTML cost about three times what a
Markdown table does, because train has no `{`, `}`, `":` or `<td>`, so
the tokenizer has no merges for them and spells every bracket and quote
on its own. That changes once the records are in train, because the
tokenizer is trained on train. I trained an 8k BPE on the four
languages' train text twice, as `training.tokenizer` does, once alone
and once with 5% more characters of format records (synthetic ones,
written by the same writers as the table above). The rows are 6 × 5:

| | md | csv | yaml | JSON a line each | JSON pretty | HTML | prose, characters a token |
|---|---:|---:|---:|---:|---:|---:|---:|
| uk, current tokenizer | 145 | 132 | 179 | 394 | 442 | 472 | 2.870 |
| uk, retrained on train | 141 | 131 | 177 | 345 | 387 | 470 | 2.964 |
| uk, retrained with 5% formats | 100 | 77 | 137 | 195 | 243 | 267 | 2.952 |
| en, retrained on train | 121 | 122 | 157 | 338 | 380 | 462 | |
| en, retrained with 5% formats | 98 | 75 | 137 | 195 | 243 | 265 | |

With formats in train, JSON and HTML cost about half of what they do
now, and prose costs 0.4% more tokens. The synthetic records reused one
set of nine rows a language, so their values got more merges than drawn
values would. The gain that carries comes from the punctuation merges
(`": "`, `"},`, `</td><td>`), and the true cost will fall somewhere
between the two lines.

The hand-made records of §3, with the current tokenizer:

| record | uk | en | record | uk | en |
|---|---:|---:|---|---:|---:|
| read: Markdown | 169 | 149 | sort rows | 112 | 94 |
| read: CSV | 133 | 126 | sort keys | 126 | 120 |
| read: JSON | 213 | 205 | align | 153 | 145 |
| read: HTML | 221 | 220 | add a column | 131 | 120 |
| convert: table → CSV | 127 | 112 | repair: a comma | 134 | 129 |
| convert: CSV → JSON | 152 | 138 | repair: indentation | 121 | 115 |
| convert: JSON → YAML | 145 | 134 | repair: a short row | 160 | 153 |
| convert: list → table | 95 | 95 | repair: a quote | 72 | 69 |

The records are short: about 90 to 230 tokens, one to three times a mean
record. A conversion holds its data twice, so its size is set by the
dearer of the two formats. The generator cannot count tokens (no
dependency outside the standard library), so it caps a record by
characters. The densest record measured is 1.34 characters a token (sort
keys, uk). A cap of **640 characters** therefore keeps every record under
480 tokens with the current tokenizer, and the retrained one only cuts
that. The shapes follow from the cap:

| | train and valid | probe |
|---|---|---|
| rows | 1–6 (1 for one object, `kv` of one record) | 7–9, in the formats where they fit: md, csv, tsv, fixed, yaml, kv |
| columns | 2–5 | 6, where they fit |
| a conversion | both writings under the cap: JSON into HTML up to about 4 × 3, the cheap pairs (md, csv, fixed) up to 6 × 5 | the held pairs of §7 at train sizes |

The cap is a value in `schemas.yaml`. A test in `training/` counts the
tokens of every `structured` record with the release's tokenizer and
fails if one is over 511, so no record is dropped without notice.

## 7. Splits: what valid and probe hold out

What probe is for. Every record goes to one of three parts. The model
learns from `train`. `valid` holds records like train's that the model
has not seen, and it tells whether the model learnt what it was shown.
`probe` holds records with combinations train never has, and it tells
whether the model can use what it learnt on something new. Say the
model has seen a table turned into CSV, CSV into JSON, JSON into YAML
and a hundred other pairs, but never CSV into `kv` lines. It knows both
formats; only the pair is new. If it converts CSV into `kv` right on
probe, it has learnt to read and write each format, not the pairs. High
on valid and low on probe means it memorises.

`valid` is the usual `crc32(text) % 20` sample of the same distribution.
`probe` takes every record whose text shows something held out. The
release learns this from the record's tags, as it does for `access`:
`structured` records carry a `structured:held` tag and `Held.shows`
sends them to probe. What is held out is listed in `schemas.yaml`, and
train keeps every part of each held combination:

| held out | probe has | train still has |
|---|---|---|
| **sizes** | 7–9 rows, 6 columns | 1–6 rows, 2–5 columns, in every format |
| **two schemas** (`plants`, `trips`) as data | their columns as headers and keys, in every format and task | the words themselves in other records (`science`, `estimate`, the stories); the other ten schemas |
| **12 conversion pairs**, each format once as a source and once as a target: `md_table→tsv`, `md_list→json`, `md_numbered→yaml`, `md_headings→kv`, `csv→fixed`, `tsv→html_table`, `json→html_list`, `yaml→md_table`, `kv→md_list`, `fixed→md_numbered`, `html_table→md_headings`, `html_list→csv` | those pairs, at train sizes | every format both ways with the other 10 partners; the reverse of each held pair |
| **six task–format cells**: sum in `html_table`, filter in `yaml`, sort rows in `tsv`, rename in `json`, a short row in `md_table`, count in `md_headings` | those cells | each task in its other formats, each format with its other tasks |
| **names** | the release's held-out names (`names.HELD_EVERY`, `held_out` in `names.yaml`) | every other name |

The twelve pairs are one cycle: in the order of §2.3, each format
points to the one five places on. So every format is held out once as a
source and once as a target, and no pair is held both ways. None of the
examples of §3 is a held pair. Probe then asks four things.
Can a model write a format it knows for a source it has never converted
from in that direction (pairs)? Can it apply a task to a format where
it has seen that task only in others (cells)? Does it handle a schema
whose keys it has never read as data? Does it handle more rows than any
table of train? Valid shows what is learnt in the distribution. The gap
between the two is generalization, not recall.

## 8. How much, and what it costs

| family | records a language | mean tokens, current tokenizer (estimate) |
|---|---:|---:|
| read | 1,000 | 150 |
| transform | 800 | 150 |
| convert | 800 | 200 |
| repair | 400 | 150 |
| all | 3,000 | 163 |

That is about 490,000 tokens a language, 2.9M over the six languages a
release has: about 7% of an epoch's ~42M tokens (6.8M and 7.3M in en and
uk now). The retrained tokenizer makes it about 1.9M (4.5%), by the
ratios of §6. Within each family, kinds are equal shares, then formats
and pairs equal shares within a kind, so each of the ~130 allowed
conversion pairs gets about six records a language, and about 37 over
six languages. Formats are language-neutral, so the six languages
together give each pair its examples, each with other words.

Training time scales with tokens. qwen3-l-c-e10 trained at 80,800
tokens a second on datasets 0.24.0 (2,901 s for 10 epochs of 23.4M
tokens). The new records add 29M tokens over 10 epochs, which is about 6
minutes a run at L with the current tokenizer and 4 with the retrained
one. The chat phase computes loss on assistant turns only. A block
answer is 40–120 tokens against a few for most answers, so these records
take a larger share of that phase's loss than of the tokens. The
decision rule of §9.4 watches the other types for this.

The share is a choice (D9). 3,000 records a language is the most
diverse setting the token budget allows without growing the epoch by
more than a tenth. It gives every kind, format and pair its records in
one release, instead of a first release with a few formats.

These 3,000 are the release's records: a fixed sample for whoever reads
the datasets. Training does not read the same ones again and again. It
draws the type fresh every epoch from the run's seed, as it draws the
symbolic skills (`data.SkillStream`, F1), so a longer run reads more new
records and repeats none. That is new for a one-pass type. Today
`training/pool.py` draws only stories and talks anew, and the one-pass
types give the same texts with any seed. So the package gets
`iter_records(lang, seed)` and a stream that draws from it, with the
share each epoch's rows take set in the config. A held-out record is
held out by a hash of its key (its schema, pair, cell and size), so the
stream never draws one into training. The grid of schemas, values,
formats, styles and kinds gives millions of distinct records, more than
any run reads. The amount stops being a property of the release and
becomes a matter of the training budget, set by the loop of §9.3.

## 9. Measuring

### 9.1 The bench: v5.0.0

Bench v5.0.0 builds on v4.0.0 of `eval/forms-accuracy`. Its `table`,
`json`, `yaml` and `table_prose` cases stay as they are. They are the
transfer test for the story table, and the JSON and YAML cases now have
records behind them. Each of the owner's five task families gets skills
of its own, with the same cases in all six languages of the release
(D11). The cases are worded apart from the records: `bench/run.py
--check` holds them to the words of train, not to its requests. Per
language:

| family | skill | cases | checks | what the cases ask | generalizes |
|---|---|---:|---:|---|---|
| reading | `data_read` | 10 | 30 | lookup, count, filter, sum and the most or the least, three questions a case, in CSV, TSV, `kv`, fixed text, an HTML list, bullets, headings, JSON nested two deep, one YAML mapping, and a Markdown table with alignment colons | `transfer` 6, `beyond` 4 (shapes no record writes) |
| reading, the control | `data_read_prose` | 5 | 15 | five of the `data_read` cases told as sentences, with the same questions | as their twins |
| sorting and aligning | `data_order` | 6 | 6 | sort rows by a number and by a word (a case where the alphabet and code points differ), sort JSON keys and YAML keys, align a Markdown table, align fixed text | `transfer` 4, `beyond` 2 (7 rows) |
| transforming | `data_transform` | 6 | 6 | add a column by a rule and from a sentence, drop a column, rename a key, select fields, filter rows into CSV | `transfer` 4, `beyond` 2 (two operations chained) |
| converting | `data_convert` | 10 | 10 | four held pairs of §7; three train pairs on new rows; three shapes the records never write: a CSV value quoted because it holds a comma, JSON two deep into YAML, a table with alignment colons into CSV | `beyond` 7, `transfer` 3 |
| repairing | `data_repair` | 8 | 12 | four broken inputs (a JSON comma, a YAML indent, a short CSV row, an unclosed HTML tag), each asked whether it is valid and then for the fix; four valid ones asked whether they are valid | `transfer` 6, `beyond` 2 (the HTML tag, a TSV row) |
| **all** | | **45** | **79** | | |

Over six languages that is 270 cases and 474 checks. Two more groups
come with them:

- German and French get the 16 cases and 78 checks of v4.0.0's tables,
  JSON and YAML that the other four languages have. Today their files
  hold only the 15 `thread` cases.
- Spanish, Polish and Ukrainian get twins of their six JSON and YAML
  cases with English keys (28 checks a language). v4.0.0 wrote those
  keys in the language («хто», «що», «де»), and D5 means no record ever
  does. The originals stay as `beyond` cases.

In all, 874 → 1,194 cases and 2,098 → 2,812 checks. The yes-no
questions stay balanced: each language's `data_repair` has four valid
inputs and four broken ones, and the yes-no questions of `data_read`
split half and half, as the unit tests require of every file.

The version is **5.0.0**, a major step, because grading changes in two
ways:

- **The `block` rule.** An `ask` item may carry `block:` in place of
  `expect:`. It holds the expected text, its format, and whether order
  counts (`rows`, `keys`) or the text must match exactly (`align`). The
  grader parses the reply's first fenced block, or the whole reply if it
  has none, with `nsm.structured_read`, the validator's readers. It
  passes when the data are equal in the order the item asks for, and for
  `exact` when the text is equal. A reply in another format fails.
- **Where a reply ends.** Both runners cut a reply at its first line
  break now: `training.bench` takes `.split("\n")[0]` of up to `MAX_NEW
  = 200` tokens, and `bench/run.py` stops at `"\n"` by
  `LLM_DEFAULT_ARGS`. For a `block` item the reply runs to its closing
  fence, or to 400 new tokens.

So a v5.0.0 score compares with a v4.0.0 score only on the 2,098 shared
checks, which the runners report apart, as they did for 3.0.0.
`versions.json` gets the new entry. `bench/README.md` gets a section
`## Formats` next to `## Tables`, saying which skills differ only by
layout (`data_read` and `data_read_prose`) and which held pairs
`data_convert` asks.

### 9.2 Valid and probe by kind

`training.structured`, a sibling of `training.forms`, reports accuracy
by family, kind, source and target format, and held-out group. It reads
them from the record's `tags` (§2.1). For a block answer it reports
token accuracy and the share of blocks right to the last token.

### 9.3 While the records are built: training on top of a trained model

Training a model from scratch after every change to the records is slow.
While the records are built, a new tool, `training.extend <run>`, trains
an existing model further on the new records alone, as
`training.chat_phase` already trains a finished run further (both use
the one loop, `train.chat_phase`). It takes:

- a trained L model with its own tokenizer. That tokenizer has no merges
  for `{`, `}` and `":`, so a record costs more tokens, which does not
  matter for a learning curve;
- the new records, drawn fresh by the stream of §8, with about half the
  rows from the run's own train so that the rest is not forgotten;
- a sweep of 250, 500, 1,000, 2,000 and 4,000 records a language.

Each point of the sweep is scored on the `data_*` cases of the bench, on
the type's probe, and on how much the old valid drops. A point takes
minutes, not hours. The sweep finds the smallest amount that teaches
each kind, and the records that teach nothing, and it can be run again
after each change. It cannot say how the records do inside a training
from scratch, where they come mixed from the first step. So the last
word belongs to the full run, and the full run's share follows from the
sweep.

### 9.4 The full run

The datasets are released, the owner trains the model, and evaluation
and the work on its mistakes start from that model (D13). The rule for
reading that run is fixed now, before there are results to choose it
by. It compares the run with the model of the release before, trained
with the same config:

1. bench `json` and `yaml` (v4.0.0) close at least half of their gap to
   `table_prose`, and the `data_*` skills pass at least twice as many
   checks as the previous model;
2. on probe, held pairs and cells score at least half of what the same
   kinds score on valid (blocks right to the last token);
3. the shared bench checks and the valid accuracy of every other record
   type move by no more than −1 pp. The release may change other types
   too, so a drop is read type by type before it is blamed on this one.

If (3) fails, the share goes down to what the sweep of §9.3 found
enough. If (1) or (2) fails, the probe is read case by case. The new
records add about 6 minutes to an L run (§8).

## 10. Documentation

Each PR of §14 documents what it adds in the same PR. The type touches
these files:

| file | what it gets | checked by |
|---|---|---|
| `README.md` | a quick-start line (`python -m nsm --lang uk --types structured --print 4`), a row of the record-types table, the new files in the layout tree, the counts of types and checks; this proposal's row in Documentation moves from "proposed" to "accepted" or "built" | `nsm.test_docs` (commands name modules, links resolve) |
| `docs/records.md` | a section "Structured": one released record per family in Ukrainian and English, the formats and kinds. `guide.type_doc` links the type to `docs/records.md#structured` by itself | `nsm.test_docs`: every `text` block is a record of the datasets |
| `docs/datasets.md` | the type's row in the size table, a fifth group in "Valid and probe", and the `tags` field of `records.yaml` | the release rewrites the size table; the probe line of the files table is the f-string in `release.py`, which changes with it |
| `docs/verification.md` | the checker, the readers, the four rules of the corpus format, the three `nsm.guess` rules, `nsm.test_structured` | review |
| `docs/extending.md` | "A schema" (a record in `schemas.yaml` and its words in `structured.yaml`) and "A format" (a writer, a reader, the shapes it holds, a defect) | review |
| `docs/languages.md`, `docs/extending.md#a-language` | `structured.yaml` among a language's files | `nsm.audit` lists what a language lacks |
| `docs/architecture.md` | the answer block among the record's parts, the type in the list of record types | review |
| `docs/concepts.md`, `docs/img/*.svg` | the new cards' levels and areas | `python -m nsm.concepts --audit --draw`, `nsm.concepts.test_concepts` |
| `nsm/chat.py`, `training/data.py` docstrings | the answer block rule | `nsm.test_chat` |
| `bench/README.md`, `bench/versions.json` | §9.1: counts, `## Formats`, the `block` rule under scoring, the 5.0.0 note | `bench/test_run.py` (counts, balance, the registry) |
| `training/README.md` | `training.structured`, `training.extend` and the stream, the sweeps of §9.3 and the run of §9.4 with their finding numbers | review |
| `datasets/CHANGELOG.md`, `datasets/README.md` | the release (§14, step 7) | `nsm.version --since <base>` |
| `/guide` | nothing by hand: its row, the anchor `type-structured`, the link and the released examples come from `kinds.RECORDS` and `stats.json` | `explorer.test_coverage.test_record_types` |

One test needs a change before any such example can be written.
`nsm.test_docs` finds blocks with ``^```(\w*)\n(.*?)^``` `` and ends a
block at the first line that starts with three backticks, so a
`records.md` example whose answer is a fenced block would be cut at the
answer. Its pattern changes to match a closing fence of the opening
fence's length (``^(`{3,})(\w*)\n(.*?)^\1$``), and such examples are
written in four-backtick fences, as this proposal's are. The explorer's
reader (markdown-it) already renders them right: on this proposal at
`/read/docs/proposals/formats.md`, all 35 blocks come out as `<pre>`
with their inner fences intact.

## 11. The explorer

The explorer reads what the repository has, so most of the type shows up
by itself, with no code for it:

- **Datasets** lists every type of `stats.json` in its type filter, with
  its records and their chat view.
- **Guide** takes its table of record types from `kinds.RECORDS`, and
  `type_doc` links each type to its section of `docs/records.md` by the
  type's name. That section only has to be called "Structured".
- **Bench** reads every case of `bench/cases/*.yaml`, with its skill and
  phrases.
- **Concepts** shows the new cards with the others.

Two things it does not do for any type, and both are fixed for all types
at once, not for this one:

- **How text is shown.** Measured on today's explorer (this branch,
  `python -m explorer`, read in the app's browser): a table story found
  by `/?lang=uk&q=|---|` shows its text in `.text`, which is monospace
  with `white-space: pre-wrap`, so a line longer than the column wraps
  and an aligned table loses its columns. Its chat view shows each
  message in `.turn`, in a proportional font (`system-ui`), so an
  aligned table misaligns there even when no line wraps. `/answers`
  shows prompts in `.prompt` and replies in `#pairs .turn > span`, both
  proportional. Templates are autoescaped and none marks record text
  safe, so an HTML record shows as text, which is right.
- **Drawing a record that is not a story.** `/generate` draws story
  scenes only, and `/generate/contrast` contrast families.

| page | change, for every type |
|---|---|
| Datasets `/` | record text with `white-space: pre`, `overflow-x: auto` and `tab-size: 8`, so a wide line scrolls instead of wrapping; that helps the `game` boards and `shape` drawings too. A filter by `tags` next to the type filter |
| Datasets, the chat view | a Jinja filter `blocks` splits a message into prose and blocks (a fenced block, or lines indented or drawn as a table); each block goes in a `<pre>` styled as record text, and prose stays as it is |
| Bench `/bench` | the case text as record text; a `block` item's expected text in a `<pre>`, with its format and what order counts, under "Show scoring phrases" |
| Answers `/answers` | the same `blocks` filter for the prompt and both replies; a block reply shows pass or fail by the `block` rule, as phrase replies do now |
| Generate | `/generate/records`, one page for every type of `kinds.RECORDS`: type, seed and languages, and each language's record side by side, drawn by the type's `iter_records(lang, seed)`, with the validator's verdict. A type may also give what it drew from: for `structured` that is the rows, shown as a table, as `/generate` shows a scene's propositions. No page per type |

The checks come in two kinds:

- **Tests**, in `explorer/test_app.py`. For every type of
  `kinds.RECORDS`, `/?lang=uk&kind=<type>` answers 200 and shows each
  record's text, unescaped, equal to its `records.yaml` text byte for
  byte. An HTML record shows escaped (`&lt;table&gt;`). `/bench?lang=<code>`
  holds an anchor for every case (`test_coverage.test_bench_cases`
  already checks anchors). `/answers` with a fixture pair whose replies
  are blocks shows both in `<pre>`. `/generate/records` answers 200 for
  every type and language.
- **A look in a browser**, the app's built-in one, at the desktop width
  and at 375 px. The explorer PR does it once, and the release PR does it
  again on released records. The pages are
  `/?lang=uk&kind=structured` and `/?lang=en&kind=structured`, their chat
  views, `/bench?lang=uk&skill=data_convert` and `skill=data_order`,
  `/answers` on a pair of runs, and `/generate/records?type=structured`.
  On each, a script in the page checks three things. Every record and
  block element has a monospace `font-family` and `white-space: pre`.
  No element scrolls without an `overflow-x` that allows it
  (`scrollWidth` against `clientWidth`). No `<table>` comes from a
  record's text. A screenshot of one record per format goes into the
  PR.

## 12. What this does not do

- It does not change the story table form (`forms.table`). The runs show
  it costs nothing, so it stays, and the bench measures it as before.
- It does not fix the dialogue form's 13–25 pp, which needs a proposal of
  its own about who speaks to whom.
- It writes no deep nesting, no JSON Schema, no XML, no SQL. Two levels
  of nesting (a list value, headings over bullets) are the limit, which
  the 640-character cap would enforce anyway.
- It does not raise the context. A longer context would allow bigger
  tables, and that is a training change of its own.

## 13. Decisions

The owner's answers of 2026-12-30 are in the third column. Where an
answer changed the proposal, the text above already says the new
version.

| | Question | State | Decided or proposed |
|---|---|---|---|
| D1 | Record types | decided | one, `structured`, with four families. Its tags (family, kind, formats, held group) go into a new `tags` field of `records.yaml`, open to every type (§2.1) |
| D2 | An answer of several lines | decided | a fenced block that opens on the `< ` line and runs to its closing fence; in the chat template the block is the assistant's message itself (§2.4). A major datasets step |
| D3 | Formats | decided | the twelve of §2.3, with their styles, at once; `text` as a source |
| D4 | Values across formats | decided | values verbatim; yes-no as `true`/`false` in JSON, YAML, CSV and TSV, and as the language's words elsewhere |
| D5 | Names of columns | decided, but for CSV | JSON and YAML keys always English identifiers; tables and the other human formats in the record's language. Conversions keep every name as it is and use English names in every format, tables included. Open: CSV and TSV headers in English or in the language. Proposed: half and half in reading, transforming and repairing records |
| D6 | Sorting words | open | by the language's alphabet (`words.alphabet`), not by code points. With English keys (D5) this concerns only rows sorted by a word |
| D7 | Size | decided | a 640-character cap; 1–6 rows and 2–5 columns in train; a tokenizer test that nothing is dropped |
| D8 | Where a mistake is | decided | every natural way of §3.4, fourteen of them, each where it fits; many wordings for every request and answer |
| D9 | How many | decided | 3,000 records a language in the release; training draws the type fresh every epoch and never repeats a record (§8) |
| D10 | Hold-outs | open | §7: sizes, two schemas, twelve pairs in a cycle, six cells, the release's names. §7 now says in plain words what probe is for |
| D11 | Languages | decided | all six, the bench too |
| D12 | Bench | decided | v5.0.0: five skills for the five families and a prose control, 45 cases and 79 checks a language in six languages; the v4.0.0 table cases in German and French; English-key twins of the JSON and YAML cases (§9.1) |
| D13 | Runs | decided | release the datasets, the owner trains, then evaluation and the work on mistakes; while the records are built, `training.extend` sweeps on top of a trained model (§9.3); the rule of §9.4 fixed now |
| D14 | Documentation | decided | every file of §10 in the PR that adds what it documents; the `nsm.test_docs` fence pattern first |
| D15 | Explorer | decided | what it picks up by itself, and two fixes for every type: data shown monospace and unwrapped, and `/generate/records` for any type (§11) |

## 14. Order of work

One PR each, code before data, the datasets release after. Each PR
updates the docs of §10 that its change touches.

1. Bench v5.0.0: the `data_*` cases in six languages, the German and
   French table cases, the English-key twins, the `block` rule, replies
   to the closing fence in both runners, `bench/README.md`. It builds on
   `eval/forms-accuracy` once that is merged.
2. The fenced answer block in `nsm.chat`, `training/data.py`,
   `training/evaluate.py` and `bench/run.py`, with tests, and the fence
   pattern of `nsm.test_docs`. No record has a fence yet, so `nsm.diff`
   stays "the output is the same".
3. `schemas.yaml`, `structured.yaml` in six languages, the concept cards,
   and the world and writers of `nsm/core/structured/`.
4. The kinds, one family a PR: read, then transform, convert and repair,
   each with its part of `nsm/structured_read.py`, its checker, its
   tests, and its examples in `docs/records.md`.
5. The stream of fresh records and `training.extend`; the sweeps of §9.3,
   repeated as the kinds of step 4 come in.
6. The explorer for every type (§11): record text unwrapped, the `blocks`
   filter, the `tags` filter, `/generate/records`, the tests, and the
   look in the browser.
7. The `tags` field and the hold-outs in `release.py`, the token test in
   `training/`, and `training.structured`.
8. The datasets release, a major step by the changelog's rule, and a
   tokenizer trained on it; the browser look of §11 again, on released
   records.
9. The owner trains the model; then its evaluation by the rule of §9.4
   and the work on its mistakes.
