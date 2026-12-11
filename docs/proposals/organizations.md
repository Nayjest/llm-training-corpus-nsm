# Proposal: organizations, business and their names

Status: **proposed**, waiting for the owner's decisions (§8). Nothing
here is built yet.

The corpus can say that someone buys a pencil from a seller, but not
whose shop it is, who works there for whom, or what the shop is called.
This proposal adds those building blocks in two steps:

- **Step A** adds the concepts: an organization, an owner, a worker, a
  customer, a product, a service. They come with a first pack,
  `business`, where a shop has a name, an owner and a worker.
- **Step B** comes after it: the names of real companies and brands,
  the one place where Latin and Cyrillic letters mix in real use
  («ПриватБанк», «Нова пошта» beside "Nova Poshta", a Latin brand
  inside a Ukrainian sentence).

Why this comes first: the spelling records of #259 wrote names with
look-alike letters of the other alphabet («Mавка» with a Latin M). The
owner rejected that. Scripts mix only where real usage mixes them, and
that is in the names of companies and brands. Before the corpus can
say a brand's name, it needs the things the name stands for.

## 1. What the corpus has now

Several cards already exist. The levels are computed by `python -m
nsm.concepts`, and the packs are those its sample of scenes finds.

| Card | Level | Area | Said by |
|---|---|---|---|
| `name` | 1 | language | ethics, game, naming, words |
| `make`, `together`, `must` | 1 | work, group, rules | two to six packs each |
| `money` | 2 | money | choice, estimate, ethics, history, mind, program |
| `rule` | 2 | rules | seven packs |
| `buy` | 3 | money | estimate, program, shop |
| `sell` | 3 | money | shop only |
| `pay` | 3 | money | choice, program, shop |
| `work` | 3 | work | seven packs |
| `school` | 3 | work | logic, people |
| `price` | 4 | money | estimate, program, shop |
| `shop` | 4 | money | estimate, ethics, shop |
| `company`, `manage` | 4 | work | people only |
| `seller` | 5 | work | people, shop |
| `boss` | 5 | work | choice, ethics |
| `currency` | 6 | money | estimate, shop, words |

Here is what they give today. The shop has no name and no owner, and
the seller sells, but nobody says whose the pencil was. From
`datasets/uk/records.yaml` (`buy_thing`, level 6):

```
Фрося Матющенко прийшла в крамницю. Мала чотири гривні. Хотіла купити
олівець. Вона запитала продавчиню, скільки коштує олівець. Продавчиня
сказала їй, що олівець коштує одну гривню. Фрося заплатила продавчині
одну гривню. Тому продавчиня продала їй олівець.
…
```

A company is a number in the `people` records: «Вона вже 1 рік працює
на фірмі. Фірмі 6 років, у ній 44 людини». And in `friend_stole`, "Ms.
Healey worked in a shop together with Sonia" and "the boss" has no
name.

What is missing:
- an **organization**: the one thing a school, a company, a choir and a
  shop all are;
- an **owner**, a **worker** and a **customer**;
- a **product** and a **service**;
- an organization's **name** in a scene. The card `name` already covers
  it ("when people want to say something about someone or something,
  they can say this word"). What is missing is an organization in the
  world that a name can belong to.

## 2. New cards

Each explication below was loaded with `Concepts.load` from a copy of
`nsm/concepts/` with these cards added. Every word passed the check,
and the levels are the ones the tool computed.

| Card | Level | Area | Stands on | en | uk | es | pl |
|---|---|---|---|---|---|---|---|
| `organization` | 3 | organizations (new) | together, rule, must, name | organization | організація | organización | organizacja |
| `owner` | 2 | possession | give | owner | власник, власниця | dueño, dueña | właściciel, właścicielka |
| `worker` | 4 | organizations | work, organization, must, pay, money | worker (also employee) | працівник, працівниця | empleado, empleada | pracownik, pracownica |
| `customer` | 4 | organizations | buy, organization, pay | customer | клієнт, клієнтка (also покупець in a shop) | cliente, clienta | klient, klientka |
| `product` | 4 | organizations | make, sell, buy | product | товар | producto | produkt (also towar) |
| `service` | 4 | organizations | pay | service | послуга | servicio | usługa |
| `hire` | 4 | organizations | work, organization, pay | hire | найняти (also взяти на роботу) | contratar | zatrudnić |
| `repair` | 1 | work | primes alone | repair | полагодити | arreglar | naprawić |
| `workshop` | 4 | work | work, repair, make, carry, pay | workshop | майстерня | taller | warsztat |
| `cheap`, `expensive` | 5 | money | price, buy, money | cheap, expensive | дешевий, дорогий | barato, caro | tani, drogi |

```yaml
- id: organization
  explication:
    - something of one kind, some people are part of it
    - these people do some things {together} for a long time, because they all want the same things to happen
    - there are {rules:rule} in it, because of this all of them know what they {must} do there
    - there is a {name} for it; when people say this {name}, they think about all these people, not about one of them
    - after a long time, other people can be part of it, not the same people; people think it is the same something
- id: owner
  explication:
    - someone
    - something is this someone's
    - this someone can do with it what this someone wants, this someone can {give} it to someone else
    - other people can not do things with it if this someone does not want it
- id: worker
  explication:
    - someone
    - this someone {works:work} for someone else or for an {organization} for a long time
    - this someone does there what this someone {must} do, someone there can say what it is
    - many times this someone else or this {organization} {pays:pay} this someone {money} for it
- id: customer
  explication:
    - someone
    - this someone {buys:buy} something from someone or from an {organization}, or this someone wants someone to do something for this someone
    - this someone {pays:pay} for it
    - this someone can do it many times with the same people
- id: product
  explication:
    - something of one kind, people {make} many things of this kind, all of them are the same
    - people {make} them because they want to {sell} them
    - other people {buy} them because they want to do something with them
- id: service
  explication:
    - someone does something for someone else, it is not a thing
    - this someone else {pays:pay} for it
    - this someone can do the same for many people, one after another
- id: hire
  explication:
    - someone wants someone else to {work} for this someone, or for an {organization}
    - "this someone says to this other someone: “I want you to {work} here, I will {pay} you for it”"
    - "this other someone says: “I want to do it”, after this, this other someone {works:work} there"
- id: repair
  explication:
    - something can not do what it did before, people can not do with it what they did with it before
    - someone does something to it for some time
    - because of this, after this, it can do it like before
- id: workshop
  explication:
    - a place of one kind
    - some people {work} there, they {repair} or {make} things there
    - other people {carry} their things there, they {pay} for it
- id: cheap
  explication:
    - the {price} of something is small
    - someone can {buy} it with little {money}
- id: expensive
  explication:
    - the {price} of something is big
    - someone can not {buy} it with little {money}
```

`repair` does not stand on `break`. A card that "is many parts" is not
what a stopped clock is.

The difference between a product and a service is what the first pack
checks. After a sale the thing is the customer's; after a service it
stays the customer's, and only the money moves.

## 3. Cards explained again on `organization`

The task names a shop and a school *as institutions*. Today `shop` and
`school` are places, and `company` is people working together. On
`organization` all three become one kind of thing:

```yaml
- id: company
  explication:
    - an {organization} of one kind, the people in it {work} there
    - they {make} some things or do some things for other people, these other people {pay} for it
    - because of this, there is {money} in it, it {pays:pay} the people who {work} there
- id: shop
  explication:
    - an {organization} of one kind, it is in a place of one kind
    - some people {work} in this place for a long time, they {sell} many things there
    - other people are in this place for a short time, they {buy} things there
- id: school
  explication:
    - an {organization} of one kind, it is in a place of one kind
    - many {children:child} are there for a long time, {teachers:teacher} {work} there
    - the {teachers:teacher} say many things to the {children:child}, because of this, these {children:child} {learn} many things there
```

| Card | Level now | Level after | What moves |
|---|---|---|---|
| `company` | 4 | 4 | nothing |
| `shop` | 4 | 4 | nothing |
| `school` | 3 | 4 | 37 of the 240 English `logic` records, from level 3 to 4; no `people` record |

Each language says these lines again in its `definitions.yaml`. A
company is «фірма» in uk, «empresa» in es and «firma» in pl, as the
`people` records already call it.

## 4. A new area

The new cards go into a new area, `organizations` ("organizations and
business"), at circle 4 beside `money`. Its lowest card, `organization`,
is level 3. The cards that belong to an existing area stay there:
`owner` in possession, `repair` and `workshop` in work, `cheap` and
`expensive` in money. `company`, `shop` and `school` do not move.

The area is held from below by work, money and possession. Scenarios
outside its home pack say those areas' cards with its own (§6), so it
is not a new island (`ISLANDS`).

## 5. The first pack: `business`

An organization is a new object class, `org`, in `objects.yaml`. It is
like `money`, which also has a class of its own. An `org` has a kind
(a shop or a workshop) and `in`, so a person can come into it and a
thing can be in it. It gets a name drawn per scene, as the `naming`
pack draws a pet's name. The name is an id with words in each language
(`org_sunflower`: «Соняшник», "Sunflower", «El Girasol», „Słonecznik”),
with the case forms the templates need («у «Соняшнику»»).

The names are invented, and each language has its own, as with people
and pets. All are in the language's own script. No name in step A
mixes scripts.

The facts are `owns`, which `naming` and `animals` already use for a
pet, `works_at` and `customer_of`. «Does he still work there» is the
state `works_shop` of `ethics`, declared in a pack as now. The
questions are of shapes that already exist: who, which of two, why,
how many, yes or no.

Three scenarios. The text below is a sketch of what they would say,
not output:

**`own_shop`**: an owner, a worker, a customer, a product, hiring.

```
Ірина має крамницю «Соняшник» і найняла туди продавцем Петра. Одного
ранку в «Соняшник» прийшла Оля й купила в Петра хлібину. Увечері Петро
віддав Ірині всі гроші, які за день заплатили клієнти.
> Хто власник «Соняшника»?
< Ірина.
> Чия була хлібина, поки Оля її не купила: Петрова чи Іринина?
< Іринина.
> Кому Петро віддав гроші?
< Ірині.

Helen owns a shop called Sunflower, and she hired Peter to work there.
One morning Mary came to Sunflower and bought a loaf of bread from
Peter. In the evening Peter gave Helen all the money that customers had
paid that day.
> Who is the owner of Sunflower?
< Helen.
> Whose was the bread before Mary bought it: Peter's or Helen's?
< Helen's.
```

The worker sells, but the owner owns. In one branch (`vary`) the owner
sells the bread herself and hires no one.

**`two_shops`**: names tell two organizations apart; a price, cheaper.

```
На Олиній вулиці є дві крамниці: «Соняшник» і «Калина». Хліб у
«Соняшнику» коштує 30 гривень, а в «Калині» — 25. Оля мала 40 гривень і
пішла по хліб у «Калину», бо там він дешевший.
> Де хліб дешевший: у «Соняшнику» чи в «Калині»?
< У «Калині».
> Скільки гривень тепер в Олі?
< 15 гривень.
```

In the other branch she goes to the nearer shop and pays more, so
«where did she buy it» is not the same as «where is it cheaper».

**`repair_clock`**: a service, not a sale.

```
Тарас відніс годинник, який зупинився, у майстерню «Хвилинка».
Майстриня Ганна полагодила його, і Тарас заплатив їй за ремонт.
> Чи купив Тарас щось у майстерні?
< Ні.
> Чий годинник після ремонту?
< Тарасів.
> За що Тарас заплатив Ганні?
< За ремонт годинника.
```

The clock was Taras's before, and it is still his after the service.
After a sale in `own_shop`, the bread changes owner.

The pack's stories say `currency`, so they sit on level 6, like the
shop stories. The validator needs to read back who owns and who works
where from the text, as it now reads back who has what.

## 6. Every card said by two packs

`ONE_PACK` (139) may only shrink. Each new card needs a second pack, or
the number goes up and the PR says so. Where a second pack can say it
naturally:

| Card | Second pack | How |
|---|---|---|
| `organization` | `logic` | a predicate «працює в організації, яка допомагає тваринам» |
| `owner` | `ethics` | the found wallet: «Хто власник гаманця?» |
| `worker` | `people` | the boss records: «На фірмі шестеро працівників» |
| `customer` | `program` | a variable `customers` in the shop programs |
| `product` | `estimate` | «Три товари коштують 38, 12 і 147 гривень» |
| `service` | `program` | a variable for the price of a service |
| `hire` | `talk` | "I got the job" said as «Мене найняли» |
| `repair` | `steps` | a job of steps: repairing a chair |
| `workshop` | `steps` | where the chair is repaired |
| `cheap`, `expensive` | `estimate` | «Що дорожче…?» |

`organization` and `service` fit least well. If their second pack
reads forced, the PR leaves them to one pack and raises `ONE_PACK`, as
#259 did. The other way works too: `business` is a second pack for
`sell`, which only `shop` says today, so that card leaves the count.

## 7. Step B: names of companies and brands

This step comes after step A and after #259, whose cards (`latin`,
`cyrillic`, `capital_letter`) it uses. It is an outline only.

- **Facts, not stories.** Real organizations and brands go in
  `nsm/core/facts/brands.yaml`, as capitals do in geography. Each one
  has its kind (a bank, a delivery company, a maker of phones) and its
  name as the organization itself writes it in each script it uses:
  «ПриватБанк» and "PrivatBank", «Нова пошта» and "Nova Poshta". Every
  spelling is taken from the organization's own site when the file is
  written. The records say a name, how it is written and what kind of
  organization it is, and nothing else: no prices, owners or quality,
  nothing that can go out of date.
- **Where scripts mix.** A brand written in Latin stands whole inside a
  Ukrainian sentence: «Ганна купила телефон Samsung». A name never
  mixes scripts inside one word. «ПриватБанк» is all Cyrillic, with a
  capital inside it.
- **What is asked.** What kind of organization it is; which letters its
  name is written in; how the organization writes its name in the
  other script; how many capitals «ПриватБанк» has; whether a Ukrainian
  text puts a Latin name in quotes. The quotes rule is checked against
  the 2019 Pravopys before it is written.
- **New cards.** `brand` (level 5, on name, company, make and write),
  and `bank` and `post`, planned now:

```yaml
- id: brand
  explication:
    - a {name} of one kind
    - a {company} says this {name} about the things it {makes:make}, it {writes:write} this {name} on these things
    - when people see this {name}, they know what {company} {made:make} this thing
    - other people can not {write} this {name} on their things if this {company} does not want it
- {id: bank, needs: [organization, money, pay]}
- {id: post, needs: [organization, carry, pay]}
```

Never, in any step: a Ukrainian word or name spelled with look-alike
Latin letters.

## 8. Decisions for the owner

1. **A new area** `organizations`, or the new cards spread over work and
   money.
2. **Explain `company`, `shop` and `school` again on `organization`.**
   `school` moves from level 3 to 4, and 37 English `logic` records move
   with it.
3. **The words.** uk «клієнт» for a customer, with «покупець» in a shop;
   «товар» for a product, not «продукт», which reads as food; en
   "worker" or "employee".
4. **Invented names in step A**, each language with its own («Соняшник»,
   "Sunflower"). The other way would be one name, transliterated, in
   every language.
5. **Real names in step B**, and which ones.
6. **`ONE_PACK`**: whether `organization` and `service` may stay with
   one pack for now.

## 9. Order of work

One pull request each, as in the expansion plan:

1. **A1, concepts.** The area `organizations`, the cards of §2 and §3,
   their lines in four `definitions.yaml`, and the redrawn pictures.
   Then a datasets PR (minor: new `meaning` records).
2. **A2, the pack `business`.** The three scenarios, the class `org`, the
   names, the validator's reading of owners and workers, and the
   second packs of §6. Then a datasets PR.
3. **B, brand names**, after #259. Its own proposal first, if the
   records turn out to be a new record type rather than a part of
   `spelling`.
