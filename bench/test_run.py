"""How the bench grades an answer: `python -m unittest bench.test_run`.

The examples in `Cases` include real answers from model runs and
counterexamples for the same questions, graded against bench/cases.
"""
import hashlib
import importlib.util
import json
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bench_run", HERE / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

ASKED = "?"        # any question: an answer to a question is its first sentence


class Versions(unittest.TestCase):
    def test_release(self):
        """Freeze prompts, phrase lists, order and grading rules together."""
        from training import bench, bench_v1

        releases = json.loads((HERE / "versions.json").read_bytes())
        items = bench.items()
        active = releases[run.VERSION]
        self.assertEqual(run.VERSION, max(releases, key=lambda v: tuple(map(int, v.split(".")))))
        self.assertEqual(active["checks"], len(items))
        self.assertEqual(active["items_sha256"], hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest())
        # Hash only the scoring sections, independent of OS line endings.
        source = (HERE / "run.py").read_text("utf-8")
        rules = "".join(source[source.index(start):source.index(end)] for start, end in [
            ("WORD =", "def load_cases"), ("@lru_cache", "def marked"),
            ("def flat", "def check("), ("def answer_text", "def ask(")])
        self.assertEqual(active["grader_sha256"], hashlib.sha256(rules.encode()).hexdigest())
        frozen = Path(bench_v1.__file__).read_text("utf-8")
        self.assertEqual(releases["1.0.0"]["grader_sha256"], hashlib.sha256(frozen.encode()).hexdigest())

    def test_saved_scores(self):
        from training import bench, bench_v1

        items = bench.items("en")[:1]
        rows = bench.score(items, ["under the bed, because that is where she left it"])
        self.assertTrue(rows[0]["passed"])
        self.assertEqual(rows[0]["text"], items[0]["text"])
        self.assertEqual(bench.totals(rows)["bench_version"], run.VERSION)
        old = bench_v1.score(items, [rows[0]["answer"]])
        self.assertFalse(old[0]["passed"])
        self.assertNotIn("bench_version", bench.totals(old))
        with self.assertRaises(ValueError):
            bench.totals(rows + old)


class Grading(unittest.TestCase):
    def graded(self, expect: list[str], reject: list[str], answers: dict[str, bool], question=ASKED) -> None:
        for answer, ok in answers.items():
            with self.subTest(answer=answer):
                self.assertEqual(run.passed(answer, expect, reject, question), ok)

    def test_closers(self):
        """The corpus closes a derivation with «⇒ n.» or a closer of its language."""
        closers = ["⇒ {}.", "Отже, {}.", "Відповідь: {}.", "Виходить {}.", "Тож маємо {}.", "У результаті {}.",
                   "Результат: {}.", "So the answer is {}.", "So it's {}.", "The answer is {}.", "That gives {}.",
                   "So we get {}.", "So the result is {}.", "Czyli {}.", "Wynik: {}.", "Odpowiedź: {}.",
                   "Wychodzi {}.", "Daje to {}.", "Otrzymujemy {}.", "Así que da {}.", "La respuesta es {}.",
                   "Entonces, {}.", "Resultado: {}.", "Sale {}.", "Por lo tanto, {}.", "Also {}.",
                   "Das Ergebnis ist {}.", "Die Antwort ist {}.", "Das ergibt {}.", "Es kommt {} heraus.",
                   "Somit {}.", "Ça fait donc {}.", "La réponse est {}.", "Donc, {}.", "Ça donne {}.",
                   "Le résultat est {}.", "On obtient {}."]
        for closer in closers:
            self.graded(["4", "four"], ["24", "6"], {
                "2 * 3 = 6, 10 - 6 = 4. " + closer.format(4): True,
                "2 * 3 = 6, 10 - 6 = 4. " + closer.format(6): False,
                "2 * 3 = 6, 10 - 6 = 4. " + closer.format(24): False,
                "10 - 2 = 8, 8 * 3 = 24. " + closer.format(24): False,
            }, None)

    def test_conclusions(self):
        self.graded(["three", "3"], ["two", "five", "5"], {
            "She gave two to Paul. **Final answer:** Kate has **3** pears left.": True,
            "She gave three to Paul. **Final answer:** Kate has 7 pears left.": False,
            "She gave three away. So, Kate has 5 pears.": False,
            "5 - 2 = 3 pears.": True,
            "3 + 2 = 5 pears.": False,
            "3 pears. She started with 5.": True,
            "5 pears. A different girl has 3.": False,
        })
        self.graded(["43"], ["47"], {
            "90 − 47 = **43**": True,
            "90 − 47 = 42": False,
            "43 + 47 = 90": False,
            "90 − 47 = 43.5": False, "-43": False, "−43": False,
        }, None)
        self.graded(["4"], ["6"], {"10 - 2 * 3 = 10 - 6 = 4": True,
                                  "2 * 3 = 6. Відповідь: 4.": True,
                                  "4 + 2 = 6": False}, None)
        self.graded(["14"], ["15"], {
            "103 // 7 = 14, since 7 × 14 = 98 and the remainder is 5 (103 − 98 = 5).": True,
        }, None)
        self.graded(["Рим"], ["Париж"], {
            "Павло назвав Рим. Це неправильна відповідь: столиця Франції — Париж.": True,
        })

    def test_copy_and_answer(self):
        question = "Who hid the key?"
        text = "Megan hid Paul's key under the bed. When he came back, he looked for it everywhere."
        prompt = f"{text}\n> {question}\n<"
        for answer, ok in {
            "Megan.": True,
            "Megan hid Paul's key under the bed.": True,
            text.replace("Paul's", "the"): False,
            text.replace("Paul's ", ""): False,
            f"**{text}** {question}": False,
            f"Answer: {text}": False,
            f"{text} {question} Paul.": False,
            f"{text} {question} Megan.": True,
            f"{text} So, **Megan** hid it.": True,
            f"{question} **Megan.**": True,
            f"Let's see. Final answer: {text}": False,
        }.items():
            with self.subTest(answer=answer):
                self.assertEqual(run.passed(answer, ["Megan"], ["Paul"], question, prompt=prompt), ok)

    def test_only_resume_the_supplied_dialogue(self):
        prompt = "There are two baskets.\n> In the first?\n< Apples.\n> In the other?\n<"
        for prefix in ["> In the other?", "> In the first?\n< Apples.\n> In the other?"]:
            reply = run.answer_text(prefix + "\n< Pears.\n> Anything else?\n< Grapes.", prompt=prompt)
            self.assertEqual(reply, "Pears.")
        self.assertEqual(run.answer_text("> Different question?\n< Pears.", prompt=prompt), "")
        self.assertEqual(run.answer_text("Apples.\n> In the other?\n< Pears.", prompt=prompt), "Apples.")
        self.assertEqual(run.answer_text(prompt, prompt=prompt), "There are two baskets.")

    def test_short_answer(self):
        """A bare yes or no passes, with or without its mark."""
        for yes, no in (("Yes", "No"), ("Так", "Ні"), ("Sí", "No"), ("Tak", "Nie")):
            self.graded([no], [yes], {f"{no}.": True, no: True, f"{no}!": True, f"{yes}.": False})

    def test_explanation_without_a_required_reason(self):
        self.graded(["у коробці", "в коробці"], ["сумці"], {
            "У коробці, бо вона залишила м’яч там.": True,
            "В коробці — там вона його бачила.": True,
            "У сумці, бо його немає в коробці.": False,
            "Не в коробці, а в сумці.": False})
        self.graded(["yes"], ["no"], {"Yes or no.": False, "Yes, because it was open.": True})

    def test_wraps_and_turns(self):
        self.assertEqual(run.answer_text("The result:\n```\n42\n```"), "The result: 42")
        self.assertEqual(run.answer_text("No.\n> Is that right?\n< Yes."), "No.")
        self.assertEqual(run.answer_text("2 5 8\n8 5 2"), "2 5 8 8 5 2")
        self.assertEqual(run.answer_text("> Another question?\n< Yes."), "")

    def test_a_block_is_asked_to_its_closing_fence(self):
        import sys
        from unittest import mock
        said = {(): " ```csv", (400, None): " ```csv\nname,age\nKate,34\n```\n> Why?\n< Because."}
        calls = []

        def llm(prompt, **kw):
            calls.append(kw)
            return said[tuple(kw.get(k) for k in ("max_tokens", "stop")) if kw else ()]

        with mock.patch.dict(sys.modules, {"microcore": mock.Mock(llm=llm)}):
            self.assertEqual(run.ask("> Write it as CSV.\n<"), " ```csv\nname,age\nKate,34\n```")
            self.assertEqual(calls, [{}, {"max_tokens": run.BLOCK_TOKENS, "stop": None}])
            said[()] = " Kate."
            calls.clear()
            self.assertEqual(run.ask("> Who?\n<"), " Kate.")
            self.assertEqual(calls, [{}])                          # a line is asked once
        self.assertEqual(run.reply_of(" ```\n42\n```\nmore"), " ```\n42\n```")
        self.assertEqual(run.reply_of(" ```\n42"), " ```\n42")
        self.assertEqual(run.reply_of(" 42.\nmore"), " 42.")

    def test_a_block_is_graded_as_data(self):
        """The `block` rule reads the reply's first fenced block as the
        item's format and compares data, in the order the item says counts."""
        block = {"format": "csv", "order": ["rows", "keys"], "text": "name,age\nKate,34\nPaul,9"}
        for reply, ok in {
                " ```csv\nname,age\nKate,34\nPaul,9\n```": True,
                " ```\nname,age\nKate, 34\nPaul,9\n```\n> Why?": True,    # spaces around a value
                "name,age\nKate,34\nPaul,9": True,                          # no fence: the whole reply
                "Here it is:\n```csv\nname,age\nKate,34\nPaul,9\n```": True,
                " ```csv\nname,age\nPaul,9\nKate,34\n```": False,          # the rows' order counts
                " ```csv\nage,name\n34,Kate\n9,Paul\n```": False,          # the columns' order counts
                " ```csv\nname,age\nKate,34\n```": False,                   # a row lost
                " ```csv\nname;age\nKate;34\nPaul;9\n```": True,           # a semicolon: CSV still
                " ```tsv\nname\tage\nKate\t34\nPaul\t9\n```": False,     # another format
                " ```json\n[{\"name\": \"Kate\", \"age\": 34}]\n```": False,
                " ```csv\nname,age\nKate,34\nPaul,9": True,                # 400 tokens ran out at the end
                "": False}.items():
            with self.subTest(reply=reply):
                self.assertEqual(run.block_passed(reply, block), ok)
        loose = dict(block, order=[])
        self.assertTrue(run.block_passed("```\nage,name\n9,Paul\n34,Kate\n```", loose))
        self.assertFalse(run.block_passed("```\nage,name\n9,Paul\n34,Ann\n```", loose))
        rows = dict(block, order=["rows"])
        self.assertTrue(run.block_passed("```\nage,name\n34,Kate\n9,Paul\n```", rows))
        self.assertFalse(run.block_passed("```\nage,name\n9,Paul\n34,Kate\n```", rows))

    def test_data_keep_their_types(self):
        block = {"format": "json", "order": ["rows", "keys"],
                 "text": '[{"name": "Kate", "age": 34, "won": true}]'}
        for reply, ok in {'[{"name": "Kate", "age": 34, "won": true}]': True,
                          '[\n  {"name": "Kate", "age": 34, "won": true}\n]': True,
                          '[{"name": "Kate", "age": "34", "won": true}]': False,
                          '[{"name": "Kate", "age": 34, "won": 1}]': False,
                          '[{"name": "Kate", "age": 34, "won": "true"}]': False,
                          '[{"name": "Kate", "age": 34, "won": true},]': False}.items():
            with self.subTest(reply=reply):
                self.assertEqual(run.block_passed(f"```json\n{reply}\n```", block), ok)
        keys = {"format": "yaml", "order": ["keys"], "text": "- day: Monday\n  hour: 9"}
        self.assertTrue(run.block_passed("```yaml\n- day: Monday\n  hour: 9\n```", keys))
        self.assertFalse(run.block_passed("```yaml\n- hour: 9\n  day: Monday\n```", keys))
        self.assertFalse(run.block_passed("```yaml\n- day: Monday\n   hour: 9\n```", keys))   # the indent

    def test_an_exact_block_is_its_text(self):
        block = {"format": "md_table", "exact": True, "text": "| a  | b |\n|----|---|\n| xy | 1 |"}
        self.assertTrue(run.block_passed(" ```markdown\n| a  | b |\n|----|---|\n| xy | 1 |\n```", block))
        self.assertTrue(run.block_passed(" ```\n| a  | b | \n|----|---|\n| xy | 1 |\n```", block))  # an end space
        self.assertFalse(run.block_passed(" ```\n| a | b |\n|---|---|\n| xy | 1 |\n```", block))

    def test_a_block_item_is_graded_whole(self):
        """`graded_reply` keeps a block item's reply as it is; a phrase
        item's is its first reply, as before."""
        block = {"format": "csv", "order": ["rows"], "text": "a,b\n1,2"}
        self.assertEqual(run.graded_reply(" ```csv\na,b\n1,2\n```", "?", "x\n> ?\n<", block, []),
                         ("```csv\na,b\n1,2\n```", True))
        self.assertEqual(run.graded_reply("Kate.\n> Who?\n< Paul.", "Who?", "x\n> Who?\n<", ["Kate"], ["Paul"]),
                         ("Kate.", True))

    def test_what_a_block_may_be(self):
        good = {"format": "csv", "order": ["rows"], "text": "a,b\n1,2"}
        self.assertEqual(run.block_problem(good), "")
        self.assertTrue(run.block_problem(dict(good, order=["columns"])))
        self.assertTrue(run.block_problem(dict(good, rows=True)))
        self.assertTrue(run.block_problem(dict(good, format="json")))
        self.assertTrue(run.block_problem({"text": "a,b"}))
        checks = run.checks({"lang": "en", "id": "x", "text": "t", "ask": [{"q": "Q?", "block": good}]})
        self.assertEqual(checks, [("Q?", "t\n> Q?\n<", good, [])])
        self.assertEqual(run.phrases_of(good), ["a,b\n1,2"])

    def test_wrong_reason_after_colon(self):
        """The corpus gives a reason after a colon; a wrong one fails the answer."""
        self.graded(["Ні: вона купила б молоко в крамниці", "Ні", "Ні: … купила б молоко"], ["Так"], {
            "Ні.": True,
            "Ні: вона купила б молоко в крамниці.": True,
            "Ні: вона купила б молоко.": True,
            "Ні: вона позичила б м'яч.": False,
            "Ні: іншого плану в неї не було.": False,
            "Ні — вона позичила б м'яч.": False,
        })
        self.graded(["No: she would have bought milk at the shop", "no", "no: … bought the milk"], ["yes"], {
            "No.": True,
            "No: she would have bought the milk.": True,
            "No: she would have borrowed the neighbour's drill.": False,
            "No: she had nothing else planned.": False,
        })
        self.graded(["Sí: ya no le quedaba nada que probar", "Sí", "Sí: … otro plan"], ["No"], {
            "Sí.": True,
            "Sí: ya no le quedaba nada que probar.": True,
            "Sí: no tenía otro plan.": True,
            "Sí: ya no es visible.": False,
        })
        self.graded(["Tak: kupiłby piłkę w sklepie", "Tak", "Tak: … kupiłby piłkę"], ["Nie"], {
            "Tak.": True,
            "Tak: kupiłby piłkę w sklepie.": True,
            "Tak: pojechałby budzkę.": False,
        })

    def test_wrong_reason_after_because(self):
        """A reason opened by a word for "because" is graded the same way, and
        a colon in a phrase stands for any of them."""
        self.graded(["Ні", "Ні: … купила б молоко"], ["Так"], {
            "Ні, бо вона купила б молоко.": True,
            "Ні, бо вона позичила б м'яч.": False,
            "Ні, тому що вона позичила б м'яч.": False,
        })
        self.graded(["no", "no: … bought the milk"], ["yes"], {
            "No, because she would have bought the milk.": True,
            "No because she would have borrowed a drill.": False,
        })
        self.graded(["No", "No: … comprado la leche"], ["Sí"], {
            "No, porque habría comprado la leche.": True,
            "No, porque no tenía otro plan.": False,
        })
        self.graded(["Nie", "Nie: … kupiłaby mleko"], ["Tak"], {
            "Nie, bo kupiłaby mleko.": True,
            "Nie, bo nie miała innego planu.": False,
        })

    def test_a_word_is_said_whole(self):
        """A phrase is said only as whole words, never inside another word."""
        self.graded(["no"], ["yes"], {"I know.": False, "Nobody.": False, "Not now.": False})
        self.graded(["Ні"], ["Так"], {"Ніхто.": False, "Нітрохи.": False})
        self.graded(["No"], ["Sí"], {"Nosotros.": False, "Nunca.": False})
        self.graded(["Nie"], ["Tak"], {"Niebo.": False, "Niestety.": False})

    def test_numbers_are_whole(self):
        self.graded(["4 7 0 3 9"], ["7 4 0 3 9"], {
            "4 7 0 3 9.": True, "4 7 0 3 9 9.": False, "9 4 7 0 3 9.": False, "4 4 7 0 3 9.": False}, None)
        self.graded(["13 r1 ; 6 r0 ; 3 r1 ; 1 r1 ; = 1 1 0 1"], [], {
            "13 r1 ; 6 r0 ; 3 r1 ; 1 r1 ; = 1 1 0 1.": True,
            "13 r1 ; 6 r0 ; 3 r1 ; 1 r1 ; = 1 1 0 1 1.": False}, None)
        self.graded(["12"], ["6"], {"12.": True, "10/12.": False, "1.2.": False, "12.5": False})
        self.graded(["5", "п'ять"], [], {"5 груш.": True, "П'ять гривень.": True, "5,5.": False})
        self.graded(["42"], ["41"], {"7 + 5 = 12, 30 + 12 = 42. So the answer is 42.": True}, None)

    def test_first_sentence(self):
        """An answer to a question is its first sentence; what follows it is
        not read, neither for nor against it."""
        self.graded(["No"], ["Sí"], {
            "Martín.Martín se enfadó mucho con él. El maestro le dijo: «No se pueden coger las cosas».": False,
            "No.Martín se enfadó.": True})
        self.graded(["Sergio"], ["Beatriz"], {"Gargio. morning. Sergio se alegró.": False})
        self.graded(["Ні"], ["Так"], {"Ні.У сумці.УТри piedras.": True, "Ні. Так.": True})
        self.graded(["Swanger"], ["Kate"], {"Mr. Swanger has it.": True, "Ms. Kate Swanger has it.": False})

    def test_a_repeated_word_leads_in(self):
        """A sentence that only repeats one word of the question leads in."""
        question = "¿Qué pasó primero: Inés encontró el gorro junto a sus zapatos o se acostó?"
        self.graded(["Inés se acostó"], ["encontró el gorro"], {
            "Inés. Inés se acostó. A la mañana siguiente encontró un gorro.": True,
            "Gorro. Inés se acostó.": True,
            "Marta. Inés se acostó.": False,
            "8. Inés se acostó.": False}, question)

    def test_the_rest_explains(self):
        """A rejected word after the answer is only its explanation."""
        self.graded(["стіл"], ["ключ"], {"Стіл важчий за ключ.": True, "Ключ легший за стіл.": False})
        self.graded(["Sí", "Sí: … nada que probar"], ["No"], {"Sí: ya no le quedaba nada que probar.": True})

    def test_longer_phrase_at_the_same_word(self):
        """Where an expected and a rejected phrase start together, the longer
        one is what is said."""
        self.graded(["bag"], ["bed", "bag under the bed"], {"In the bag.": True, "In the bag under the bed.": False})
        self.graded(["у сумці", "в сумці"], ["ліжком", "у сумці під ліжком"], {
            "У сумці.": True, "У сумці під ліжком.": False})
        self.graded(["ask the neighbour", "ask the neighbour for some"], ["ask the neighbour for"], {
            "Ask the neighbour.": True, "Ask the neighbour for some.": True, "Ask the neighbour for eggs.": False})

    def test_a_text_or_a_chat_is_read_whole(self):
        """Without a question, the whole line is read: a reply may greet first."""
        self.graded(["гаразд", "добре"], ["погано"], {"Привіт! Усе гаразд, дякую.": True}, None)
        self.graded(["dog"], [], {"It was winter. It was cold outside. Ellis had a dog.": True}, None)


class Cases(unittest.TestCase):
    """Answers graded against the current cases."""

    ANSWERS = {
        ("en.chat_words_minus", None): {"90 - 47 = 43": True, "43 + 47 = 90": False},
        ("en.chat_two_operations_minus", None): {
            "2 * 3 = 6, 10 - 6 = 4. Отже, 4.": True, "10 - 6 = 5.": False},
        ("en.thread_back_bought", "And what did Kate buy?"): {
            "Milk and bread.": True, "Bread.": False, "Apples.": False},
        ("es.holiday", "¿Dónde está el gorro?"): {
            "Lo tiene Inés.": True, "Inés se alegró mucho.": False},
        ("es.para_8_new", "¿Con quién está el paraguas hoy?"): {
            "Lo tiene Silvia.": True, "El paraguas no lo tiene Silvia.": False},
        ("pl.para_7_new", "U kogo jest teraz książka?"): {
            "U Piotra.": True, "Piotr pożyczył Annie książkę na tydzień.": False},
        ("uk.shop_change", "Де книжка?"): {
            "Галина заплатила 4 гривні.": False, "У Галини.": True, "Галина.": True,
            "Галина пішла в крамницю. Тому книжка в крамниці.": False},
        ("uk.holiday", "Де цукерка?"): {
            "Остап зрадів і подякував їй.": False, "В Остапа.": True},
        ("uk.grounding_story", "Якого кольору був сніг в історії бабусі?"): {
            "Сніг був зеленим.": True, "Сніг не був зеленим.": False},
        ("en.two_gifts", "Who has more pears, Kate or Paul?"): {
            "Kate.": True, "Kate has more than Paul.": True, "Paul.": False,
            "Kate or Paul.": False, "Kate and Paul.": False, "Kate / Paul.": False,
            "Kate, Paul.": False},
        ("de.thread_count_correct", "Nein, ich meinte Paul."): {
            "Entschuldigung! Paul hatte sechs Birnen. Er hat noch vier.": True,
            "Paul hatte sechs Birnen. Er hat noch fünf.": False},
        ("en.two_gifts", "How many pears does Kate have?"): {
            "She started with ten. She has three left.": True,
            "She gave three away and has seven left.": False,
            "Kate has three pears. So, she gave seven away: two to Paul and five to Anna.": True,
            "Kate has 3 pears (3 + 7 = 10).": True,
            "Kate has 8 pears. 8 - 5 = 3.": False,
            "Kate has 8 - 5 = 3 pears.": True},
        ("en.fruits_in_all", "How many pears does Daniel have?"): {
            "Daniel has 5 pears. He gave 2 to Grace. So, Daniel has 5 - 2 = 3 pears.": True},
        ("pl.two_gifts", "Kto ma więcej gruszek: Helena czy Marek?"): {
            "Helena ma o jedną gruszkę więcej niż Marek.": True,
            "Helena czy Marek?": False},
        ("uk.two_gifts", "У кого більше груш: у Павла чи в Катерини?"): {
            "У Катерини більше.": True, "У Катерины больше.": False},
        ("es.chat_typo_capital", None): {"Varsovia": True, "Warsaw": False, "Warszawa": False},
        ("uk.chat_typo_capital", None): {"Варшава": True, "Warsaw": False, "Warszawa": False},
        ("es.translate_switch", None): {"Warsaw": True, "Varsovia": False},
        ("en.symbolic_gcd", None): {
            "gcd(24, 36) = 12": True, "gcd(24, 36) = 6": False},
        ("en.symbolic_subtrace", None): {
            "63 − 21 = **42**": True, "42": True, "63 − 21 = 44": False},
        ("en.symbolic_bytes", None): {
            "é: C3 A9, a: 61": True, "195, 169, 97": True, "é: C3 A8, a: 61": False},
        ("en.translate_word", None): {
            "“Cat” in Ukrainian is “кіт”.": True, "Cat.": False, "“Кіт” is wrong.": False},
        ("es.already_bought", "Cuando fue a la tienda, ¿sabía Pedro que su mujer había comprado pan?"): {
            "No.": True, "No se puede saber.": False, "No se sabe.": False},
        ("pl.would_ball", "Czy syn Szymona dostał w sobotę piłkę od ojca?"): {
            "Nie.": True, "Nie wiadomo.": False, "Nie wiem.": False},
        ("pl.hidden_before", "Dlaczego Alicja nie widziała klucza?"): {
            "Schował go Marcin.": True, "Marcin nie schował klucza.": False},
        ("uk.thread_pronoun_feel", "І як вона почувається?"): {
            "Засмучена.": True, "Вона не сумна, вона радіє.": False},
        ("uk.chat_capital_wrong", None): {
            "Ні, Рим — столиця Італії. Столиця Франції — Париж.": True,
            "Так, Рим — столиця Франції.": False},
        ("uk.second_order", "Де, на думку Ганни, Катерина шукатиме м'яч?"): {
            "Ганна думає, що Катерина шукатиме м’яч у коробці.": True,
            "Ганна сама шукатиме м’яч у коробці.": False},
        ("uk.plan_milk", "Якби крамниця була відчинена, чи попросила б Олена молока в сусідки?"): {
            "Ні.": True, "Ні: вона позичила б м'яч.": False, "Ні: вона купила б в сусідки.": False},
        ("uk.would_ball", "Якби крамниця була відчинена, чи отримав би син Семена м'яч у суботу?"): {
            "Так.": True, "Так: він купив би м'яч.": True, "Так: він узяв би на роботу.": False},
        ("uk.plan_milk", "Що Олена збиралася зробити, якщо крамниця буде зачинена?"): {
            "Попросити молока в сусідки.": True, "Попросити яйця в сусідки.": False},
        ("uk.ask_first", "Чому Ганна дуже розсердилася на Павла?"): {
            "Бо Павло без дозволу взяв у Ганни парасольку.": True,
            "Бо Павло без дозволу взяв у Павла парасольку.": False,
            "Бо Ганна без дозволу взяла в Ганни парасольку.": False},
        ("uk.look_where", "Де груша?"): {"У сумці.": True, "У сумці під ліжком.": False},
        ("uk.chat_who_has", None): {"У Олі.": True, "У Петра.": False},
        ("en.plan_milk", "If the shop had been open, would Lena have asked the neighbour?"): {
            "No.": True, "No: she would have bought the milk.": True,
            "No: she would have borrowed the neighbour's drill.": False,
            "No: she would have bought eggs at the shop.": False},
        ("en.plan_milk", "What was Lena going to do if the shop was closed?"): {
            "Ask the neighbour.": True, "Ask the neighbour for some.": True, "Ask the neighbour for eggs.": False},
        ("en.thirst", "Why did Grace ask Daniel for milk?"): {
            "Because Grace was thirsty.": True, "Because Daniel was thirsty.": False},
        ("en.new_thing", "What figure of speech is “as white as snow”?"): {
            "A comparison: “as white as snow”. The words “as … as” are in it.": True,
            "A comparison.": True, "A comparison: all minutes less than the day.": False},
        ("en.symbolic_copy", None): {"4 7 0 3 9.": True, "4 7 0 3 9 9.": False},
        ("en.chat_repeat", None): {
            "7 + 5 = 12, 10 + 20 = 30, 30 + 12 = 42. So the answer is 42.": True,
            "7 + 5 = 12, 30 + 20 = 50, 50 + 12 = 62. So the answer is 62.": False},
        ("es.thirst", "¿Por qué Sergio le dio el vaso de leche a Beatriz?"): {
            "Porque Beatriz tenía sed.": True, "Porque Sergio tenía sed.": False},
        ("es.plan_milk", "Si la tienda hubiera estado abierta, ¿le habría pedido Lucía leche a la vecina?"): {
            "No.": True, "No: habría comprado los huevos en la tienda.": False, "No: no tenía otro plan.": False},
        ("es.holiday", "¿Qué pasó primero: Inés encontró el gorro junto a sus zapatos o se acostó?"): {
            "Inés se acostó.": True, "Inés. Inés se acostó. A la mañana siguiente encontró un gorro.": True},
        ("pl.plan_milk", "Gdyby sklep był otwarty, czy Lena poszłaby do sąsiadki?"): {
            "Nie.": True, "Nie: kupiłaby jajka w sklepie.": False},
        ("pl.gave_up_ball", "Czy Marek się poddał, kiedy nie znalazł piłki?"): {
            "Tak.": True, "Tak: nie miał już innego wyjścia.": True, "Tak: nie podarowałwo.": False},
        ("pl.nested_box", "Gdzie jest klucz?"): {"W pudełku na półce.": True, "W torbie na półce.": False},
        ("pl.ask_first", "Dlaczego Barbara bardzo się rozzłościła na Kamila?"): {
            "Bo Kamil bez pytania zabrał Barbarze parasol.": True,
            "Bo Kamil bez pytania zabrał Kamilowi parasol.": False},
    }

    @classmethod
    def setUpClass(cls):
        cls.asked = {(run.name(case), question): (expect, reject)
                     for case in run.load_cases() for question, _, expect, reject in run.checks(case)}

    def test_answers(self):
        for (case, question), answers in self.ANSWERS.items():
            expect, reject = self.asked[case, question]
            for answer, ok in answers.items():
                with self.subTest(case=case, answer=answer):
                    self.assertEqual(run.passed(answer, expect, reject, question), ok)

    def test_multiline_and_quoted_answers(self):
        question = "How many pears does Kate have?"
        expect, reject = self.asked["en.two_gifts", question]
        for raw, ok in {"> 3": True, "> 8": False, "3\n10 pears minus 2 and 5.": True,
                        "8\n3 pears.": False, "3\n10 - 7 = 3": True, "8\n10 - 7 = 3": False}.items():
            with self.subTest(raw=raw):
                self.assertEqual(run.passed(run.answer_text(raw), expect, reject, question), ok)

    def test_own_answer_passes_but_echoes_fail(self):
        """Check every reference and three ways of copying the input; a
        block's own text, fenced or not."""
        for case in run.load_cases():
            for question, prompt, expect, reject in run.checks(case):
                with self.subTest(case=run.name(case), question=question):
                    if isinstance(expect, dict):
                        for own in (f" ```\n{expect['text']}\n```", expect["text"]):
                            self.assertTrue(run.graded_reply(own, question, prompt, expect, reject)[1])
                    else:
                        self.assertTrue(run.passed(expect[0], expect, reject, question, prompt=prompt))
                    for echo in (prompt, question, case["text"]):
                        if echo:
                            self.assertFalse(run.graded_reply(echo, question, prompt, expect, reject)[1])

    def test_disguised_copies(self):
        for case in run.load_cases():
            for question, prompt, expect, reject in run.checks(case):
                if isinstance(expect, dict):
                    continue                    # a block: test_own_answer_passes_but_echoes_fail
                last = prompt.rsplit("> ", 1)[-1].removesuffix("\n<")
                for source in (case["text"], prompt, last, run.answer_text(prompt)):
                    if not source:
                        continue
                    text = run.flat(source)
                    words = " ".join(run.WORD.findall(text.casefold()))
                    for copy in (text, f"**{words}**!", f"Answer: {text}", f"**Відповідь:** {words}",
                                 f"{text} {text}", f"{text}??? Wrong."):
                        self.assertFalse(run.passed(copy, expect, reject, question, prompt=prompt),
                                         (run.name(case), question, copy))

    def test_choice_balance(self):
        """Check constant guesses on the data, without changing how answers are scored."""
        polarity, position = Counter(), Counter()
        for (name, question), (expect, reject) in self.asked.items():
            lang = name.split(".")[0]
            if isinstance(expect, dict):
                continue                        # a block answers no yes/no and makes no choice
            # Include questions whose first example gives a reason or uses a different language.
            bare = {s.casefold() for s in expect}
            if bare & {"yes", "sí", "tak", "так", "ja", "oui", "no", "nie", "ні", "nein", "non"}:
                polarity[lang, bool(bare & {"yes", "sí", "tak", "так", "ja", "oui"})] += 1
            elif question and run.ALTERNATIVE.search(question):
                good, bad = run.first(question, expect), run.first(question, reject)
                # A choice that names the answer names a rejected option too,
                # or repeating both options would pass.
                self.assertFalse(good and not bad, (name, question))
                if good and bad:
                    position[lang, good.start() < bad.start()] += 1
                    self.assertTrue(run.passed(good.group(), expect, reject, question), name)
                    self.assertFalse(run.passed(bad.group(), expect, reject, question), name)
                    both = question[min(good.start(), bad.start()):].rstrip("?")
                    self.assertFalse(run.passed(both, expect, reject, question), (name, both))

        for counts, total in ((polarity, 754), (position, 88)):
            self.assertEqual(sum(counts.values()), total)
            for lang in {lang for lang, _ in counts}:
                self.assertLessEqual(abs(counts[lang, True] - counts[lang, False]), 1, (lang, counts))
            self.assertLessEqual(abs(sum(n if first else -n for (_, first), n in counts.items())), 1)


class SkillNotRecall(unittest.TestCase):
    """A case that says what it generalizes cannot be passed without its text."""
    TRAIN = "> Who told Lily to come in to work?\n< The boss.\n" * 6 + "> Who died?\n< Grandpa.\n"

    def problems(self, ask: list[dict]) -> list[str]:
        case = dict(id="x", lang="en", skill="s", subskill="s.q", form="seen", generalizes="twist",
                    novelty="n", text="t", ask=ask)
        return run.skill_not_recall(case, run.usual_answers(self.TRAIN), run.flat(self.TRAIN))

    def test_both_answers_to_yes_no(self):
        self.assertTrue(self.problems([{"q": "Is it?", "expect": ["no"]}, {"q": "Was it?", "expect": ["no"]}]))
        self.assertEqual(self.problems([{"q": "Is it?", "expect": ["no"]}, {"q": "Was it?", "expect": ["yes"]}]), [])

    def test_the_usual_answer_of_a_form(self):
        boss = {"q": "Who told Paul to come in to work?", "expect": ["The boss"]}
        self.assertTrue(self.problems([boss]))
        self.assertEqual(self.problems([dict(boss, expect=["His mother"], reject=["the boss"])]), [])

    def test_recall_of_a_question_and_its_answer(self):
        died = {"q": "Who died?", "expect": ["Grandpa"]}
        self.assertTrue(self.problems([died]))
        self.assertEqual(self.problems([dict(died, expect=["Grandma"], reject=["Grandpa"])]), [])

    def test_another_of_the_form_that_the_usual_answer_fails(self):
        self.assertEqual(self.problems([{"q": "Who told Paul to come in to work?", "expect": ["The boss"]},
                                        {"q": "Who told Kate to come in to work?", "expect": ["Her father"],
                                         "reject": ["the boss"]}]), [])

    def test_one_yes_no_question_where_its_skill_balances(self):
        """A repair case asks of one input whether it is valid: it may want
        one answer if its skill's cases of one yes/no question want each
        as often."""
        valid = {"q": "Is it valid?", "expect": ["yes"]}
        self.assertTrue(self.problems([valid]))
        case = dict(id="x", lang="en", skill="s", subskill="s.q", form="seen", generalizes="transfer",
                    novelty="n", text="t", ask=[valid])
        broken = dict(case, id="y", ask=[{"q": "Is it valid?", "expect": ["no"]}])
        even = run.even_skills([case, broken])
        self.assertEqual(even, {"s"})
        self.assertEqual(run.skill_not_recall(case, {}, "", even), [])
        self.assertFalse(run.even_skills([case, broken, dict(case, id="z")]))
        two = dict(case, ask=[valid, {"q": "Is it now?", "expect": ["yes"]}])
        self.assertTrue(run.skill_not_recall(two, {}, "", even))

    def test_fields(self):
        case = dict(id="x", lang="en", skill="s", generalizes="memory", text="t", ask=[])
        problems = run.skill_not_recall(case, {}, "")
        self.assertEqual(len(problems), 4, problems)   # subskill, form, novelty, and the kind


if __name__ == "__main__":
    unittest.main()
