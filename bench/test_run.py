"""How the bench grades an answer: `python -m unittest bench.test_run`.

The answers in `Cases` are real ones, written by the models in
training/runs/*/eval/*/bench*.jsonl, graded against bench/cases.
"""
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bench_run", HERE / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

ASKED = "?"        # any question: an answer to a question is its first sentence


class Grading(unittest.TestCase):
    def graded(self, expect: list[str], reject: list[str], answers: dict[str, bool], question=ASKED) -> None:
        for answer, ok in answers.items():
            with self.subTest(answer=answer):
                self.assertEqual(run.passed(answer, expect, reject, question), ok)

    def test_short_answer(self):
        """A bare yes or no passes, with or without its mark."""
        for yes, no in (("Yes", "No"), ("Так", "Ні"), ("Sí", "No"), ("Tak", "Nie")):
            self.graded([no], [yes], {f"{no}.": True, no: True, f"{no}!": True, f"{yes}.": False})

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
    """Real answers, graded against the cases as they are."""

    ANSWERS = {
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
        ("en.thirst", "Why did Daniel give the milk to Grace?"): {
            "Because Grace was thirsty.": True, "Because Daniel was thirsty.": False},
        ("en.new_thing", "Is “as white as snow” a comparison, a metaphor, a personification or an exaggeration?"): {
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

    def test_own_answer_passes(self):
        """Every case's own answer, the first phrase of `expect`, passes."""
        for (case, question), (expect, reject) in self.asked.items():
            with self.subTest(case=case, question=question):
                self.assertTrue(run.passed(f"{expect[0]}.", expect, reject, question))


if __name__ == "__main__":
    unittest.main()
