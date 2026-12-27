# Symbolic records: symbols as written, and numbers in words

`symbolic` (`nsm/core/symbolic/`) is one record type with 104 kinds in
five categories: the skills of the symbolic-foundations pilot
(`experiments/catalogue/cases.py`, 81 skills, levels L0–L4), but for two
that no corpus record can hold ([Left out](#left-out)), and twenty-five
kinds that say the problems of twenty-five of them in words
([Numbers in words](#numbers-in-words)). Every record is a
short dialogue — one task asked, one answer, or a move a turn on a ring —
in the corpus's own `>`/`<` shape, so `nsm.chat` renders it as chat
messages unchanged. The same problem is told in English, Ukrainian,
Spanish and Polish: the canonical data (digits, an expression,
`n=`/`ins=`/`target=`/`value=`/`char=`/`k=`/`pos=`/`moves=` notation) and
the answer's notation are identical in every language, only the words
around them change: two or three clauses per kind, under a frame of its
intent (`grammar.yaml`, `symbolic.asks`/`symbolic.clauses`/`symbolic.turns`).

```text
> Repeat exactly: The digits are 9 1 0 2.
< 9 1 0 2.

> Повтори точно: Цифри такі: 9 1 0 2.
< 9 1 0 2.

> Only the result: 5+82.
< 87.

> Лише результат: 5+82.
< 87.

> Step by step: 2*4+4, multiplication first.
< 2*4=8 ; 8+4=12 ; 2*4+4=12.

> Крок за кроком: 3*(12-11)+3, від найглибших дужок.
< 12-11=1 ; 3*1=3 ; 3+3=6 ; 3*(12-11)+3=6.

> On the ring 0 1 2 3 4 5 you start at pos=1. Move +3.
< 4.
> Then move +3.
< 1.

> Скільки буде сім помножити на сім?
< Сорок дев'ять.

> What is 5*9? Answer in words.
< Forty-five.
```

## Kinds and levels

The levels are the pilot's (a hypothesis about what builds on what), and
so are the prerequisites each kind keeps as `needs`. The answer column
says what a record answers with: the answer alone, the result alone
where the prompt asks for it (`result only`), its written steps where
the prompt asks for them (`steps`), or an answer each turn (`turns`).
The examples are records of the release.

### Sequences

| kind | level | answer | example |
|---|---|---|---|
| `copy_spaced` | L0 | answer | `> Copy this: The symbols are 2 5 o 0.` → `< 2 5 o 0.` |
| `copy_comma` | L0 | answer | `> Copy this: The digits, separated by commas, are 6, 7, 5, 6.` → `< 6, 7, 5, 6.` |
| `copy_digits` | L0 | answer | `> Copy this: The digits are 1 0 6 3.` → `< 1 0 6 3.` |
| `copy_letters` | L0 | answer | `> Copy this: The letters are w s k i.` → `< w s k i.` |
| `copy_packed` | L0 | answer | `> Copy this: The number is 9482.` → `< 9482.` |
| `copy_dash` | L0 | answer | `> Copy this: The digits, separated by dashes, are 2 - 5 - 6 - 4.` → `< 2 - 5 - 6 - 4.` |
| `copy_arrow` | L0 | answer | `> Copy this: The digits with arrows between them are 5 -> 6 -> 6 -> 9.` → `< 5 -> 6 -> 6 -> 9.` |
| `copy_arrow_tight` | L0 | answer | `> Copy this: The digits, joined by arrows with no spaces, are 0->0->1->1.` → `< 0->0->1->1.` |
| `copy_arrow_long` | L0 | answer | `> Copy this: The digits, joined by long arrows, are 3-->2-->3-->5.` → `< 3-->2-->3-->5.` |
| `copy_bytes` | L0 | answer | `> Copy this: The byte values are 214, 117, 37, 94.` → `< 214, 117, 37, 94.` |
| `mirror_digits` | L0 | answer | `> Copy this: Mirror this sequence: 3 7 1.` → `< 3 7 1 1 7 3.` |
| `reverse_seq` | L0 | answer | `> Write it backwards: The digits are 0 8 3.` → `< 3 8 0.` |
| `count_up` | L0 | answer | `> Give: Count from 1 to n=5 with sep=space.` → `< 1 2 3 4 5.` |
| `continue_count` | L0 | answer | `> What comes next? Counting goes: 0 1 2.` → `< 3.` |
| `duplicate_each` | L0 | answer | `> Give: Double each digit in 1 8 2 7 7.` → `< 1 1 8 8 2 2 7 7 7 7.` |
| `nth_symbol` | L0 | answer | `> In 5 2 0 0 6, what is at position n=1?` → `< 5.` |
| `nth_indexed` | L0 | answer | `> In the numbered sequence 1:0 2:5 3:1 4:5 5:9, which digit is at position n=4?` → `< 5.` |
| `find_symbol` | L0 | answer | `> In 9 8 3 8 6, where is target=9 first?` → `< 1.` |
| `count_symbol` | L0 | answer | `> Count target=5 in 5 9 0 5 7.` → `< 2.` |
| `insert_at` | L0 | answer | `> Give: In 1 2 1 6, insert ins=3 at position n=5.` → `< 1 2 1 6 3.` |
| `insert_at_indexed` | L0 | answer | `> Give: Numbered: 1:3 2:2 3:4 4:7 5:7 6:2. Put ins=1 at place n=6.` → `< 3 2 4 7 7 1 2.` |
| `delete_at` | L0 | answer | `> Give: In 9 0 2 4, delete the digit at position n=2.` → `< 9 2 4.` |
| `replace_at` | L0 | answer | `> Give: In 8 3 1 1, replace the digit at position n=3 with ins=5.` → `< 8 3 5 1.` |
| `swap_at` | L0 | answer | `> Give: In 2 5 2 5, swap the digit at position n=3 with the next one.` → `< 2 5 5 2.` |
| `cyclic_next` | L1 | answer | `> What comes next? This sequence repeats one group: 9 0 9 0 9.` → `< 0.` |
| `insert_between_all` | L1 | answer | `> Give: In 6 0 3, insert ins=4 between every pair.` → `< 6 4 0 4 3.` |
| `insert_after_target` | L1 | answer | `> Give: In 1 2 8 7, insert ins=7 after every target=1.` → `< 1 7 2 8 7.` |
| `insert_after_marked` | L1 | steps | `> Step by step: Find where target=3 stands in 0 2 5 5 5 9 9 3, then insert ins=2 after each one.` → `< 8 ; 0 2 5 5 5 9 9 3 2.` |
| `delete_all_target` | L1 | answer | `> Give: In 5 6 7 9, delete every target=6.` → `< 5 7 9.` |
| `sort_seq` | L2 | answer | `> Give: These numbers in increasing order: 0, 1, 57, 7.` → `< 0, 1, 7, 57.` |
| `ring_direct` | L4 | steps | `> Step by step: On the ring 0 1 2 3 4 5 6 7, move moves=+2 from pos=4, going round past the end.` → `< 4+2=6 ; =6.` |
| `ring_multiturn` | L4 | turns | `> On the ring 0 1 2 3 4 5 6 you start at pos=4. Move +2.` `< 6.` `> Move +2.` `< 1.` … |

### Calc

| kind | level | answer | example |
|---|---|---|---|
| `add_ones` | L1 | result only | `> Only the result: 1+1 =?` → `< 2.` |
| `add_ones_long` | L1 | result only | `> Only the result: 1+1+1+1+1+1+1+1+1+1+1+1+1.` → `< 13.` |
| `add_small` | L1 | result only | `> Only the result: 2+6.` → `< 8.` |
| `add_100` | L1 | result only | `> Only the result: 5+82.` → `< 87.` |
| `sub_small` | L1 | result only | `> Only the result: 2-2.` → `< 0.` |
| `mixed_addsub` | L1 | steps | `> Step by step: 5+3-6, from left to right.` → `< 5+3=8 ; 8-6=2 ; 5+3-6=2.` |
| `compare_vals` | L1 | answer | `> Which is larger, 6 or 26?` → `< 26.` |
| `mul_table` | L1 | result only | `> Only the result: 3*3.` → `< 9.` |
| `mul_as_add` | L1 | answer | `> Compute: Turn 2*8 into addition.` → `< 8+8.` |
| `div_floor` | L2 | result only | `> Only the result: 59//9.` → `< 6.` |
| `div_mod` | L2 | result only | `> Only the result: 37%3.` → `< 1.` |
| `div_steps` | L2 | steps | `> Calculate: Divide step by step: 98//12.` → `< 98//12=8 r2.` |
| `mul_tens` | L2 | result only | `> Only the result: 6*30.` → `< 180.` |
| `powers_small` | L2 | result only | `> Just the answer: 2^3.` → `< 8.` |
| `powers_trace` | L2 | steps | `> Compute: Show the multiplications for 8^2.` → `< 8*8=64.` |
| `digit_sum` | L2 | answer | `> Add up the digits 4 8 6.` → `< 18.` |
| `digit_prod` | L2 | answer | `> Multiply the digits 6 5 1 together.` → `< 30.` |
| `mul_large` | L3 | result only | `> Only the result: 70*6.` → `< 420.` |
| `mul_large_scratch` | L3 | steps | `> Step by step: 30*11, one digit of the first number at a time.` → `< 0*11=0 ; 3*11=33 ; 0+330=330 ; 30*11=330.` |
| `add_column` | L3 | steps | `> Compute: Show the steps of 61+23.` → `< 61+23=60+20=80 ; 1+3=4 ; 61+23=84.` |
| `sub_column` | L3 | steps | `> Compute: Show the column steps of 28-25.` → `< 28-25=20-20=0 ; 8-5=3 ; 28-25=3.` |
| `precedence_expr` | L3 | steps | `> Step by step: 2*4+4, multiplication first.` → `< 2*4=8 ; 8+4=12 ; 2*4+4=12.` |
| `progressions_next` | L3 | answer | `> Continue the sequence: The sequence is 1, 3, 5, 7, 9.` → `< 11.` |
| `progressions_nth` | L3 | steps | `> Solve it step by step: The numbers 57, 58, 59, 60, 61 follow one rule. Find the term at n=6.` → `< 58-57=1 ; 59-58=1 ; t6=61+1=62 ; =62.` |
| `factorial_val` | L4 | result only | `> Only the result: 3! =?` → `< 6.` |
| `collatz_steps` | L4 | steps | `> Step by step: Start from value=4. Halve an even number, triple an odd one and add 1, until you reach 1. How many steps does it take?` → `< 1:2 ; 2:1 ; =2.` |

### Numbers

| kind | level | answer | example |
|---|---|---|---|
| `bytes_of_char` | L0 | answer | `> Give: Give the UTF-8 bytes of char=A.` → `< 65.` |
| `binary_enc` | L2 | result only | `> Just the answer: value=13 written in binary.` → `< 1 1 0 1.` |
| `binary_dec` | L2 | steps | `> Step by step: Read the binary number 1 1 1.` → `< 1 ; 1*2+1=3 ; 3*2+1=7 ; =7.` |
| `binary_trace` | L2 | steps | `> Write: value=2 in binary by repeated halving, showing each remainder.` → `< 2 r0 ; 1 r1 ; = 1 0.` |
| `hex_enc` | L2 | steps | `> Step by step: value=218 in base sixteen, by repeated division by 16.` → `< 218 r10 ; 13 r13 ; = DA.` |
| `oct_enc` | L2 | steps | `> Show the steps: Write value=7 in octal, dividing by 8 and keeping each remainder.` → `< 7 r7 ; = 7.` |
| `hex_dec` | L2 | answer | `> Write hex 45 as a decimal number.` → `< 69.` |
| `powers_two` | L2 | answer | `> Compute: What is 2^4?` → `< 16.` |
| `primes_list` | L2 | answer | `> Name the prime numbers up to value=10.` → `< 2 3 5 7.` |
| `is_prime` | L2 | answer | `> Yes or no: value=54: prime or not?` → `< No.` |
| `partition` | L2 | answer | `> Group 82, 74, 66, 8, 88 by k=3: first those divisible by k, then the others.` → `< 66 \| 82, 74, 8, 88.` |
| `gcd_small` | L3 | answer | `> Compute: Compute gcd(18,106).` → `< 2.` |
| `bits_bytes` | L3 | answer | `> What is the bit length of value=39?` → `< 6.` |
| `shift_byte` | L3 | steps | `> Show the steps: 1<<2 inside one byte.` → `< 1*2=2 ; 2*2=4 ; 1<<2=4.` |

### Brackets

| kind | level | answer | example |
|---|---|---|---|
| `paren_balance` | L1 | answer | `> Yes or no: Do the brackets in (( balance?` → `< No.` |
| `paren_depth` | L1 | answer | `> Compute: How deep do the brackets nest in ((((()?` → `< 5.` |
| `paren_eval` | L1 | steps | `> Step by step: 16-(9+6), brackets first.` → `< 9+6=15 ; 16-15=1 ; 16-(9+6)=1.` |
| `paren_expr_balance` | L1 | answer | `> Is it true? Do the brackets balance in 5+(13-2?` → `< No.` |
| `paren_complete` | L1 | answer | `> Give: Add the missing closing brackets to (7.` → `< (7).` |
| `paren_fix_position` | L2 | answer | `> Compute: In ()(()( one bracket is wrong. Give its position number.` → `< 6.` |
| `paren_expr` | L3 | steps | `> Step by step: 3*(12-11)+3, innermost brackets first.` → `< 12-11=1 ; 3*1=3 ; 3+3=6 ; 3*(12-11)+3=6.` |

### Words

Each kind says the problems of its sibling (its only `needs`) and has
the sibling's level. The answer column says the forms a kind is told in
([Numbers in words](#numbers-in-words)): asked in words and answered in
words, asked in words and answered in digits, asked in digits and
answered in words.

| kind | sibling | level | answer | example |
|---|---|---|---|---|
| `count_words` | `count_up` | L0 | three forms | `> Count from one to five.` → `< One, two, three, four, five.` |
| `continue_count_words` | `continue_count` | L0 | three forms | `> The count goes 4 5 6. Write the next number in words.` → `< Seven.` |
| `add_small_words` | `add_small` | L1 | three forms | `> How much is nine plus zero? Answer in digits.` → `< 9.` |
| `add_100_words` | `add_100` | L1 | three forms | `> What is 5+57? Answer in words.` → `< Sixty-two.` |
| `sub_small_words` | `sub_small` | L1 | three forms | `> What is ten minus six?` → `< Four.` |
| `compare_words` | `compare_vals` | L1 | three forms | `> Say in words which is greater, 91 or 21.` → `< Ninety-one.` |
| `mul_table_words` | `mul_table` | L1 | three forms | `> What is two times eight?` → `< Sixteen.` |
| `add_ones_words` | `add_ones` | L1 | three forms | `> How much is one plus one plus one plus one plus one plus one plus one plus one plus one plus one?` → `< Ten.` |
| `mixed_addsub_words` | `mixed_addsub` | L1 | steps, three forms | `> What is eighteen plus twenty-eight minus eleven minus thirty? Work from left to right.` → `< Eighteen plus twenty-eight is forty-six; forty-six minus eleven is thirty-five; thirty-five minus thirty is five.` |
| `div_rem_words` | `div_floor` | L2 | three forms | `> Divide sixty-two by six, with a remainder.` → `< Ten, remainder two.` |
| `div_mod_words` | `div_mod` | L2 | three forms | `> What is the remainder when ten is divided by seven?` → `< Three.` |
| `mul_tens_words` | `mul_tens` | L2 | three forms | `> Multiply ninety-two by twenty. Answer in digits.` → `< 1840.` |
| `digit_sum_words` | `digit_sum` | L2 | three forms | `> What is the sum of the digits of nine hundred and ten?` → `< Ten.` |
| `is_prime_words` | `is_prime` | L2 | in words | `> Is ten prime?` → `< No.` |
| `powers_small_words` | `powers_small` | L2 | three forms | `> What is two raised to the power of five? Answer in digits.` → `< 32.` |
| `powers_two_words` | `powers_two` | L2 | three forms | `> What is two raised to the power of six?` → `< Sixty-four.` |
| `powers_trace_words` | `powers_trace` | L2 | steps, three forms | `> Work out nine to the power of three, multiplying step by step.` → `< Nine times nine is eighty-one; eighty-one times nine is seven hundred and twenty-nine.` |
| `digit_prod_words` | `digit_prod` | L2 | three forms | `> Multiply the digits 8 9 6 and say the product in words.` → `< Four hundred and thirty-two.` |
| `primes_list_words` | `primes_list` | L2 | three forms | `> Name all the prime numbers up to thirty-nine. Give the answer in digits.` → `< 2 3 5 7 11 13 17 19 23 29 31 37.` |
| `add_column_words` | `add_column` | L3 | steps, three forms | `> Find 60+31 by place value and write the steps in words.` → `< Sixty plus thirty is ninety; zero plus one is one; ninety plus one is ninety-one.` |
| `sub_column_words` | `sub_column` | L3 | steps, three forms | `> What is fifty-five minus fifty? Take away the tens, then the ones, then put them together. Write it in digits.` → `< 55-50=50-50=0 ; 5-0=5 ; 55-50=5.` |
| `progressions_words` | `progressions_next` | L3 | three forms | `> The numbers go eight, ten, twelve, fourteen, sixteen. What comes next?` → `< Eighteen.` |
| `precedence_expr_words` | `precedence_expr` | L3 | steps, three forms | `> What is 24+2*9? Show the steps in words, multiplying first.` → `< Two times nine is eighteen; twenty-four plus eighteen is forty-two.` |
| `gcd_small_words` | `gcd_small` | L3 | three forms | `> Find the greatest common divisor of these numbers: the first is twenty-five, the second is one hundred and thirty-nine.` → `< One.` |
| `factorial_val_words` | `factorial_val` | L4 | three forms | `> What is the factorial of four?` → `< Twenty-four.` |

## Prompts and answers

**Every output is decidable from its prompt** (rule 13 of
[experiments/README.md](../experiments/README.md), finding F12). A record
whose answer shows its steps asks for them: the new kinds under the
`steps` frames ("Show the steps:", "Step by step:", "Work it out step
by step:"), the older ones in their clause ("Subtract step by step, tens
then units:", "by repeated halving, showing each remainder"). A record
answered with the result alone, where another kind works the same
problem out in steps, asks for the result alone (the `result` frames,
"Only the result:", "Just the answer:"): `div_floor` and `div_mod` beside
`div_steps`, `binary_enc` beside `binary_trace`, `mul_large` beside
`mul_large_scratch`, and the sums and products the corpus's `arithmetic`
records answer with steps. A direct answer and its traced sibling share
the problem's canonical key, so both are on the same side of a split,
and the corpus keeps the trace and the internalised answer together
(F3). `nsm.test_symbolic` checks that no wording is shared by a kind
with steps and a kind without.

**Steps are written in the catalogue's trace formats**
(`experiments/catalogue/traces.py`), so the corpus and the catalogue
experiments write one notation: each line a fact a model learns alone,
lines apart by ` ; `, the last line the answer.

| kind | steps |
|---|---|
| `add_column`, `sub_column` | tens, then units, then the whole: `27-15=20-10=10 ; 7-5=2 ; 27-15=12` |
| `div_steps` | long division from the leading digits that hold the divisor: `24//8=3 r0 ; 8//8=1 r0 ; 248//8=31 r0` |
| `mul_large_scratch` | one digit of the first number at a time, with a running sum: `4*11=44 ; 7*11=77 ; 44+770=814 ; 74*11=814` |
| `mixed_addsub`, `precedence_expr`, `paren_eval`, `paren_expr` | innermost brackets first, then products, then sums from the left, a product written as above |
| `powers_trace` | repeated multiplication: `9*9=81 ; 81*9=729` |
| `binary_trace`, `hex_enc`, `oct_enc` | repeated division by the base, each remainder kept, the digits last: `218 r10 ; 13 r13 ; = DA` |
| `binary_dec` | doubled, then the next bit added: `1 ; 1*2+1=3 ; 3*2+1=7 ; =7` |
| `shift_byte` | a left shift doubles and drops 256, a right shift halves: `1*2=2 ; 2*2=4 ; 1<<2=4` |
| `progressions_nth` | the first two differences (or ratios), then a term at a time: `19-11=8 ; 27-19=8 ; t6=43+8=51 ; =51` |
| `ring_direct` | the move, then the ring's size added or taken away: `4+5=9 ; 9-5=4 ; =4` |
| `collatz_steps` | every step numbered with the number it reaches: `1:2 ; 2:1 ; =2` |
| `insert_after_marked` | the positions of the target, then the new sequence: `8 ; 0 2 5 5 5 9 9 3 2` |

A trace teaches only where its lines recur across training problems
(F16): `div_steps` draws divisors 2–12 and quotients 3–60, as
`div_floor` does, and the progressions first terms up to 99 and steps
up to 30, the ranges of the catalogue's `traces.WIDE`. A geometric
progression has first terms up to 20 and ratios 2–3 in
`progressions_nth`, and first terms up to 99 and ratios 2–5 in
`progressions_next`: with 40 geometric problems, the held-out ones were
never learned. With the pilot's narrower ranges, a held-out division or
progression had a line no training record showed.

`nsm.test_symbolic` checks every written line (`x op y=z`, a long
division with its remainder, a doubling with its bit) on fresh draws of
every step kind; `nsm.validate` works every answer out again from the
question alone.

## Numbers in words

The skills above are written in digits and symbols, and the rest of the
corpus says its numbers in words; with no notation in common, symbolic
records do not help natural text (F10). The `words` kinds
(`nsm/core/symbolic/words.py`) are the bridge: the same problem in
digits and in words.

```text
> Помнож дев'ять на дев'ять.
< Вісімдесят один.

> Скільки буде сім помножити на шість? Відповідь дай цифрами.
< 42.

> Запиши словами добуток 8*7.
< П'ятдесят шість.

> Яка остача від ділення двохсот тридцяти восьми на дев'ять?
< Чотири.

> Тринадцять помножити на тисячу — це скільки?
< Тринадцять тисяч.

> Від сорока шести відніми двадцять один по розрядах: спершу десятки, потім одиниці, тоді разом.
< Сорок мінус двадцять буде двадцять; шість мінус один буде п'ять; двадцять плюс п'ять буде двадцять п'ять.

> Policz od jednego do pięciu.
< Jeden, dwa, trzy, cztery, pięć.

> Divide con resto: 302//6. Responde con palabras.
< Cincuenta, resto dos.
```

**One problem, one key.** A kind in words draws its problems with its
sibling's generator, within what words say and a pass computes:
`digit_sum_words` and `digit_prod_words` stop at six digits,
`powers_small_words` at 999,999, `factorial_val_words` at 9!,
`primes_list_words` at fifty, and `precedence_expr_words` keeps its
product to the table. A
record keeps the sibling's fields, so `canonical_key` and `is_test` are
the same for `mul_table_words` «сім помножити на шість» and `mul_table`
`7*6`: a test problem is test in every form. `Record.form` is no part of
the key.

**Four forms, and the prompt says which answer.** A record is told in
one of four forms, drawn two in five `words` and one in five each of the
others (a kind whose problem is no expression, or whose answer is a
list, has no `via` and draws half `words`):

- `words`: asked in words, answered in words («Помнож дев'ять на
  дев'ять.» → «Вісімдесят один.»);
- `to_digits`: asked in words, with a sentence after the question that
  asks for digits («Пиши цифрами.», "Answer in digits."), answered as the
  sibling answers: `42`, `49 r3` for a division with its remainder, the
  column trace for `add_column_words`;
- `from_digits`: asked in the sibling's notation («8*7», «107//6»,
  «4 8 6»), the question asking for words («Відповідай словами.»);
- `via`: asked in words, with a sentence after the question that asks
  for digits first («Спершу запиши цифрами.», "Work it out in digits
  first."), answered with the problem and its result as the sibling
  writes them, then the result in words: «Помнож десять на чотири.
  Спершу запиши цифрами.» → «10*4=40, тобто сорок.» A steps kind writes
  its digit trace first. The digit skill becomes a line of the words
  answer, and that carries it over: in a small model trained on every
  problem in digits and four in five of them in words, the problems
  never said in words are answered in words by 0–80% with words alone
  (none of the products of the table), by 7–94% with the other two
  forms, and by 53–100% asked `via`
  ([experiments/notation](../experiments/notation/README.md)).

A question answers in the form its numbers are said in unless it asks
for the other, as the corpus's `arithmetic` records do («Скільки буде
шість помножити на сім?» → «Сорок два.», «6 · 7» → `42`): rule 13 holds
(`nsm.test_symbolic` checks that no wording, its numbers said one way,
is answered both in words and in digits). `is_prime_words` is asked in
words only: its answer is a yes or no either way. The `via` sentences
(`via`) and the word before the result in words (`so`: «тобто», "that
is", «es decir», «czyli») are the grammar's.

**Steps in words.** Column addition and subtraction are said the way a
person works them out aloud: the tens, the units, then both together
(«сорок мінус двадцять буде двадцять; шість мінус один буде п'ять;
двадцять плюс п'ять буде двадцять п'ять»), every line a fact a
model learns alone, as in the digit trace. Asked for digits, the same
question is answered with the digit trace of `add_column`. A chain of
sums and differences, an expression with a product of the table, and a
power are said a step at a time too, the product first
(«дев'ять помножити на дев'ять буде вісімдесят один; вісімдесят один
мінус чотирнадцять буде шістдесят сім»; "nine times nine is
eighty-one; eighty-one times nine is seven hundred and twenty-nine"),
every step one a single pass computes (paper §3.3). A long division and
a product a digit at a time are not said in words: no one says them.

**The words are data.** The numbers come from `core/number_words.py`,
which says any whole number from 0 to 999 999 from the grammar's
`arithmetic.words` (the words the `arithmetic` records already used to
a hundred, now with the hundreds and a thousand): a thousand agrees with
its count («дві тисячі», «п'ять тисяч», «двадцять одна тисяча»;
«dwa tysiące», «dwadzieścia jeden tysięcy»; «veintiún mil»), a hundred
alone is «cien» and before more «ciento», and Ukrainian and Polish say
a number in the genitive where a preposition needs it (`cases.gen`:
«від сорока», «od trzydziestu siedmiu», «dwudziestu jeden» with the
last «jeden» unchanged). The questions and the answers are the
grammar's `symbolic.words`: per kind a question in words (`{a:gen}`
names the case) and one in digits, the sentences that ask for digits,
and the answers («{a}, остача {b}», «{a} плюс {b} буде {c}»), and the
signs of an expression (`ops`: «плюс», «мінус», «помножити на», the
number after «на» in the accusative by `op_cases`). Ukrainian
says «на тисячу» in the accusative (`cases.acc`, the thousand alone: the
other numbers are said as the nominative).

**Read back from the words.** `nsm.validate` reads every question again
in the language's own words: `number_words.read` finds the numbers a
text says, in order, the longest phrase first, the parts of one number
in one case («від сорока два» is 40 and 2), a joining word only where
the language puts one («treinta y uno», "one hundred and five",
"twenty-three"), and a count form only before a thousand («одна»,
«veintiún»), and an expression's signs in order from the same `ops`
words. Two numbers are never joined by a word a number can hold: "the
first is …, the second is …", not "of two hundred and one hundred and
fifty-six". Digits in the question make it `from_digits`; a question
ending in one of the `via` sentences is `via`; a question
ending in one of the sentences that ask for digits is `to_digits`. The
answer is then worked out again and compared, word for word.

## Left out

Two of the pilot's 81 skills cannot be written as a corpus record:

- `copy_newline`: its answer is a column of digits, a line each. A
  record answers in one line a turn — `nsm.chat` reads every later line
  of an answer as the user's next turn — and the filled question joins
  its lines into one, so the question showed the digits in a row and
  asked for a column. The 40 records a language it had are gone; it was
  one of the 27 kinds before.
- `copy_bullet`: its answer is a list of lines, as `copy_newline`'s.

For the same reason `count_up` no longer counts with a newline between
the numbers, only with spaces or commas.

## Records per kind

40 records of each kind in each language, as before: 3,760 a language,
about 2.8% of the train tokens, of which the kinds in words are 0.4
points (2.4% before them, 0.7% with 27 kinds; measured with the
`bpe8k-d0.13.0-chat` tokenizer). Forty show every frame and clause of a
kind in each of its length tiers several times, and put about two
records of each kind in `valid`. The share stays below the 5% at which
symbolic records began to cost the rest of the corpus twice their share
([below](#do-they-help-the-rest-of-the-corpus)). The release does not
teach the skills by itself: a fixed pool of 40 problems teaches no
algorithm (F1), and a trainer draws fresh records instead
([Streaming](#streaming-for-training)).

The release takes train problems only (a problem whose canonical key is
a test key is drawn again), so a trainer's test split is never in the
corpus.

## Streaming for training

`nsm.core.symbolic` makes a record of any kind on its own, without the
dataset, from a `random.Random` and a language:

```python
import random
from nsm.core import symbolic

rng = random.Random(0)
sample = symbolic.draw("add_column", rng, "uk")                # a train problem
held = symbolic.draw("add_column", rng, "uk", split="test")    # a test problem
prompt, answer = sample.turns[0]                               # one turn: (question, answer)
assert sample.messages[0] == {"role": "user", "content": prompt}
assert not symbolic.is_test(sample.record) and symbolic.is_test(held.record)
```

- `KINDS`: name → `Kind` with `category`, `level`, `intent`, `needs`
  (the pilot's prerequisites), `steps` (the answer shows its steps),
  `turns` (`ring_multiturn`, a move a turn) and `sibling` (a kind in
  words: the kind whose problems it says; its `category` is `words`).
  A trainer that streams every kind of `KINDS` draws the kinds in words
  too, with no change; one that wants the pilot's skills alone leaves
  out the kinds whose `category` is `words`.
- `draw(kind, rng, lang, split="train")` → `Sample`: `text` (the corpus
  record), `turns` (its (question, answer) pairs; one for every kind but
  `ring_multiturn`), `messages` (the same as `nsm.chat.messages_of(text)`),
  `key`, `split`, `record`. `lang` is a code or a `Language`.
- `canonical_key(record)`: the problem without its wording, sorted where
  order does not change it (the operands of a sum, a product or a gcd,
  the numbers compared, sorted or whose digits are added). Kinds that
  ask about the same problem share its key: `23+45` in `add_100` and
  `45+23` in `add_column` are one problem, and so is «двадцять три плюс
  сорок п'ять» in `add_100_words`, in any of its forms.
- `is_test(record)`: a sixteenth of the keys (`TEST_SHARE`, as
  `experiments/catalogue/run.py`). `is_fact(kind)`: a kind of at most 150
  problems (`FACT_LIMIT`; 13 kinds, such as `mul_table` and `count_up`)
  is a table of facts with no split, trained whole and tested on recall.

## Sequence formats and their token costs

Measured under the corpus BPE (`training/tokenizers/bpe8k-d0.1.0`),
tokens per element for a digit sequence:

| format | tokens/element | note |
|---|---:|---|
| space | 1.0 | the space merges into the following digit token |
| comma | 1.9 | separator is its own token |
| newline | 1.9 | one element per line; boundaries structural |
| dash (`1 - 2 - 3`) | 1.9 | |
| arrows (`1 -> 2 -> 3`, `1-->2`) | 2.8 | no `->` token exists; `-`/`>` stay separate |
| bullet lines | 2.9 | markdown list |

Packed digits merge under BPE (`1234567890` → `12|45|6|7|8|9|0`);
the experiment's no-digit-merge tokenizer patch (removing the 97
merges that produce multi-digit tokens) costs +0.39% tokens on NSM
text and is evaluated in the experiment report — it is not adopted
here, so packed forms are not used by these kinds.

## Trainability (from the learnability screen)

The 27 kinds of datasets 0.11.0 were screened alone (fixed 192-record pool, held-out test,
content accuracy; S ≈ 0.9M and L ≈ 2.4M byte-level models) in the
symbolic-foundations experiment (PR #289). Best held-out content
accuracy, S/L; *learnable* ≥ 0.8, *partial* ≥ 0.5:

| kind | S | L | | kind | S | L |
|---|---:|---:|---|---|---:|--:|
| copy_digits | 1.00 | 1.00 | | add_column | .87 | .87 |
| copy_newline | .98 | .94 | | sub_column | .95 | .95 |
| copy_arrow | 1.00 | .69 | | div_steps | .79 | .81 |
| mirror_digits | .86 | .85 | | mul_as_add | .99 | .99 |
| reverse_seq | .90 | .90 | | binary_trace | .79 | .79 |
| count_up | 1.00 | 1.00 | | powers_trace | .76 | .75 |
| continue_count | .75 | .75 | | binary_dec | .43 | .44 |
| duplicate_each | .64 | .60 | | powers_two | .93 | .89 |
| nth_symbol | .25 | .29 | | bytes_of_char | .97 | 1.00 |
| find_symbol | .23 | .27 | | is_prime | .94 | .96 |
| insert_at | .29 | .32 | | gcd_small | .69 | .69 |
| insert_between_all | .90 | .93 | | paren_depth | .83 | .58 |
| | | | | paren_expr_balance | .97 | .87 |
| | | | | paren_complete | .76 | .76 |
| | | | | paren_fix_position | .81 | .87 |

Reading: copying, bracket judgements, and decomposed calculations
train well; positional retrieval (`nth_symbol`, `find_symbol`,
`insert_at`) does not at this budget on either size. The 0.11.0
release took only the 27 kinds that trained here or whose decomposed
form did. The release that brings in the whole catalogue takes every
skill but two ([Left out](#left-out)): the screen's "not learnable" was
mostly its budget (F11), and the catalogue experiment (C1,
[experiments/catalogue](../experiments/catalogue/README.md)) measures
each skill again with fresh records.

A caveat on these numbers: a 192-record pool is too small to learn an
algorithm from. The [skill-unlock experiment](../experiments/skill_unlock/README.md)
trains 3×3 multiplication with the same model size. With 192 unique
records it stays at 1–2% after 6,000 steps. With 1,024 records, or
fresh ones, it reaches 90% in 500–750 steps. So "does not train" in
this table means "does not train from 192 records". It is not a limit
of the model. The same experiment finds that prerequisite skills do
transfer when they share the target's notation.

## Benchmark

`bench/cases/<lang>.yaml` carries ten `symbolic_*` cases per language
(fresh numbers, the corpus's own answer as the first `expect`
phrase): copy, mirror, insert, column subtraction trace, long
division, binary by halving, bracket completion, gcd, primality, UTF-8
bytes — scored per skill (`symbolic_sequences`, `symbolic_calc`,
`symbolic_numbers`, `symbolic_brackets`) by `bench/run.py`. Their
wording enters train with the symbolic datasets rebuild, so
`bench/run.py --check` is meaningful only against rebuilt datasets.

## First trained model (datasets 0.11.0)

`2026-12-12_qwen3-2xs_d0.11.0_s0` — qwen3-2xs (2.3M), seed 0, trained
on vast.ai (RTX 3090, $0.03, 449 s) on datasets 0.11.0, the first
release containing symbolic records. Valid bpc 0.216, valid answers
75.5%, probe answers 71.9%; bench 123/327 overall. Within the same
run, symbolic answers score 63/205 (30.7%) on valid — alongside
arithmetic 16.3%, numbers 36.2%, sequence 16.7%, spelling 22.3% — so
the new type sits in the corpus's existing range rather than
dragging it; cross-version comparisons (older 2xs runs are on
datasets 0.1.0, a different corpus and tokenizer) are not meaningful
beyond that. On the symbolic bench cases the model scores 0/40:
it has learned the trace *formats* (it starts column subtractions
and halving traces in the right skeleton) but slips on the digit
execution (`63-21=60-20=20`, truncated binary traces) — consistent
with the screen's partial verdicts for these families at this size
and budget.

The S-sized run (`2026-12-13_qwen3-s_d0.11.0_s0`, 8.9M, vast.ai
$0.06, 972 s) is a different picture: valid bpc 0.184 / answers
84.0%, probe 80.7%, bench 142/327 — and on symbolic records proper,
valid answers 149/205 (72.7%, against xs's 30.7%) with symbolic
bench cases at 16/40 (brackets 4/4, calc 4/12, numbers 4/12,
sequences 4/12; copy, column-subtraction traces, bracket completion
and primality pass in every language). Size, which the screen
showed helping nothing at fixed small budgets, matters at corpus
scale once the format is in the data — the digit execution that
failed at 2.3M mostly holds at 8.9M.

The largest run (`2026-12-13_qwen3-m_d0.11.0_s0`, 17.3M, vast.ai
$0.09, 1,396 s) continues the scaling: valid bpc 0.182 / answers
86.1%, probe 82.3%, bench 155/327 overall, and symbolic valid
answers at 174/205 (84.9%) — xs 30.7% → S 72.7% → M 84.9% is the
cleanest size gradient in the run table, on exactly the records
this type added. Fresh-number bench cases do not follow, though:
15/40 (calc 7/12, sequences 3/12, numbers 3/12, brackets 2/4),
statistically the S result — valid records come from the
generator's own distribution, bench numbers are outside its draws,
and exact-trace matching is unforgiving (the recurring `6*7=47`
slip in division traces at both S and M). Talking to any of them, from
a checkout with its checkpoints (`training/checkpoints/`, not
committed; `--fresh` makes every message a new conversation):

```
python -m training.chat 2026-12-12_qwen3-2xs_d0.11.0_s0 --fresh
python -m training.chat 2026-12-13_qwen3-s_d0.11.0_s0 --fresh
python -m training.chat 2026-12-13_qwen3-m_d0.11.0_s0 --fresh
```

These runs read only the corpus format, so `training.chat` asks them in
it. The same models after a chat phase (`python -m training.chat_phase`,
see [training/README.md](../training/README.md#layouts-and-the-chat-phase))
answer in the chat template:

```
python -m training.chat 2026-12-17_qwen3-s-chat_d0.11.0_s0 --fresh
python -m training.chat 2026-12-17_qwen3-m-chat_d0.11.0_s0 --fresh
```

## Do they help the rest of the corpus?

Not at the corpus's scale. Fifteen `qwen3-s` runs on datasets 0.11.0
compared the records left out, mixed in as released (0.87% of the
tokens), read first, mixed in six times as often (5.0%), and as many
read first until learned, at equal steps
([training/foundations](../training/foundations/README.md)). Mixed in,
they neither speed up nor slow down the learning of the other records
measurably; read first, they give a head start worth about as much as
the same tokens of plain text, which washes out by step 3,000; at 5.0%
they cost the other records about twice their share, and more when
read first: a model that has learned them first (90% right) learns
plain text no faster for it and forgets them within 200 steps. What
they teach is their own tasks: symbolic valid answers 75% at 0.87%, 99%
at 5.0%.

## Pack documentation metadata

Story packs carry an optional `docs:` field in their header record
(`- pack: <name>` / `about:` / `docs:`), naming the page under
`docs/` that documents the pack's scenarios (all packs currently
point at `scenarios.md`, the scenario catalogue). The web explorer
uses it: the Packs page links each pack's documentation, and the
Datasets page links `symbolic` records to this page. The loader
(`nsm.core.plan`) accepts `docs` in a header and rejects any other
unknown header key as before.

## See also

[Record types](records.md#symbolic) · [Verification](verification.md)
(`symbolic` checker row) · the experiment and its full logs, charts
and screen data: PR #289 (`experiments/symbolic_foundations/` there).
