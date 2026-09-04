"""Перетворення сцени на текст мовою: шаблони, узгодження, займенники.

Мова описана даними (`lang/*.yaml`): імена, іменники з формами, дієслова
за родом, займенники, шаблони предикатів і питань. Код спільний для всіх
мов, тому нова мова — це новий файл даних, а не новий код.

Займенники. Повторювати «ця їжа» в кожному реченні — це і є те, від чого
текст звучить механічно. Правило просте й безпечне: сутність стає
займенником, якщо вона згадувалась у попередньому реченні і серед
активних немає іншої сутності того ж роду. Підмет, що збігається з
підметом попереднього речення, у мовах із pro-drop просто зникає.

    from realize import Language
    uk = Language.load("uk")
    print(uk.render(scene))
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from nsm.core import yamlio
from nsm.core.story import Ask, Concept, Entity, Prop, Question, Scene

ROOT = Path(__file__).resolve().parent
LANGS = ROOT.parent / "langs"
SLOT = re.compile(r"\{(\w+)(?::(\w+))?(?::(\w+))?\}")
WINDOW = 3          # скільки речень тому сутність ще заважає займеннику


def capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


@dataclass(slots=True)
class Mention:
    """Слід згадки: коли востаннє і в якій ролі."""

    sentence: int
    subject: bool


@dataclass(slots=True)
class Language:
    """Дані однієї мови плюс уся логіка реалізації."""

    code: str
    names: list[dict]
    nouns: dict[str, dict]
    verbs: dict[str, dict]
    pronouns: dict[str, dict]
    this: dict[str, dict]
    templates: dict[str, str]
    questions: dict[str, str]
    answers: dict[str, str]
    prodrop: bool = False
    object_pronouns: bool = True     # іспанські клітики міняють порядок слів
    combines: dict[str, str] = field(default_factory=dict)   # метадані молекул

    @classmethod
    def load(cls, code: str, root: Path = LANGS) -> Language:
        """Мова = чотири файли: імена, базовий корпус, молекули, граматика."""
        folder = root / code
        grammar = _one(folder / "grammar.yaml")
        names = [{"name": n["name"], "gender": n["gender"], **n.get("forms", {})}
                 for n in yamlio.loads((folder / "names.yaml").read_text("utf-8"))]
        nouns = {p["concept"]: p["words"]
                 for p in yamlio.loads((folder / "primes.yaml").read_text("utf-8"))}
        molecules = yamlio.loads((folder / "molecules.yaml").read_text("utf-8"))
        return cls(code=code, names=names, nouns=nouns,
                   verbs={m["key"]: m["forms"] for m in molecules},
                   combines={m["key"]: m.get("combines", "") for m in molecules},
                   pronouns=grammar["pronouns"], this=grammar["this"],
                   templates=grammar["templates"],
                   questions=grammar["questions"], answers=grammar["answers"],
                   prodrop=bool(grammar.get("prodrop")),
                   object_pronouns=grammar.get("object_pronouns", True))

    @classmethod
    def available(cls, root: Path = LANGS) -> list[str]:
        return sorted(p.name for p in root.iterdir() if p.is_dir())

    # ---- словник -----------------------------------------------------------
    def word(self, entity: Entity) -> dict:
        """Слово, яким ця сутність зветься в цій мові."""
        if entity.concept is Concept.PERSON:
            return self.names[entity.name_index % len(self.names)]
        words = self.nouns[entity.concept.value]
        return words[entity.name_index % len(words)]

    def gender(self, entity: Entity) -> str:
        return self.word(entity)["gender"]

    def noun(self, entity: Entity, case: str, known: bool = True) -> str:
        """Назва сутності; `known` — чи про неї вже йшлося.

        Перша згадка називає предмет («м'яч був у Оксани»), наступні на
        нього вказують («цей м'яч»). Імена вказівного слова не беруть.
        """
        word = self.word(entity)
        if entity.concept is Concept.PERSON:
            return word.get(case) or word["name"]
        form = word.get(case) or word["nom"]
        if not known:
            return form
        pointer = self.this.get(case, self.this["nom"]).get(word["gender"], "")
        return f"{pointer} {form}".strip()

    def pronoun(self, entity: Entity, case: str) -> str:
        table = (self.pronouns.get("subj" if case == "nom" else case)
                 or self.pronouns["obj"])
        return table.get(self.gender(entity)) or table.get("n", "")

    def verb(self, key: str, gender: str, tense: str) -> str:
        """Форма дієслова; заперечні предикати мають власний ключ у `verbs`."""
        slot = self.verbs[key].get(tense) or self.verbs[key]["past"]
        if isinstance(slot, dict):
            return slot.get(gender) or slot["m"]
        return slot

    def supports(self, scenario, actions) -> bool:
        """Чи має мова шаблони й слова для всіх кроків сюжету.

        Набір може прийти з дією, слова для якої в цій мові ще нема, —
        тоді сюжет для неї просто недоступний, а не ламає генерацію.
        """
        preds = {line["pred"] for line in scenario.opening}
        for step in scenario.steps:
            action = actions[step["action"]]
            preds.add(action.say)
            preds.update(e.pred for e in action.entails)
        if not preds <= set(self.templates):
            return False
        keys = {m.group(1) for pred in preds
                for m in re.finditer(r"\{V:(\w+)", self.template_for(pred))}
        return keys <= set(self.verbs)

    # ---- реалізація --------------------------------------------------------
    def render(self, scene: Scene, with_questions: bool = True,
               rng: random.Random | None = None) -> str:
        state = _State(rng=rng or random.Random(hash(scene.pattern) & 0xFFFF))
        lines = [self._sentence(prop, state) for prop in scene.props]
        text = " ".join(lines)
        if not with_questions:
            return text
        pairs = [self._question(q) for q in scene.questions]
        return text + "\n" + "\n".join(f"> {q}\n< {a}" for q, a in pairs)

    def _sentence(self, prop: Prop, state: _State) -> str:
        template = self.template_for(prop.pred, state)
        subject_role = _subject_role(template)
        rendered: dict[str, Entity] = {}
        text = self._fill(template, prop, state, subject_role, rendered)
        # речення з двох слів — це майже завжди пропущений підмет там, де
        # без нього порожньо: «Був далеко», «Сховав її». Тоді називаємо.
        if state.pending_drop and len(text.split()) < 3:
            state.pending_drop = False
            rendered.clear()
            text = self._fill(template, prop, state, subject_role, rendered,
                              allow_drop=False)
        if link := prop.link:
            text = self.templates.get(f"link_{link}", "{s}").format(s=text)
        state.advance(prop, subject_role, rendered)
        return capitalized(text) + "."

    def _fill(self, template: str, prop: Prop, state: _State | None,
              subject_role: str = "", rendered: dict | None = None,
              allow_drop: bool = True) -> str:
        def slot(match: re.Match) -> str:
            name, second, third = match.group(1), match.group(2), match.group(3)
            if name == "V":
                agree_with = prop.args.get(third) if third else None
                gender = self.gender(agree_with) if agree_with else "m"
                return self.verb(second, gender, prop.tense)
            entity = prop.args.get(name)
            if entity is None:
                return match.group(0)
            if rendered is not None:
                rendered[entity.key] = entity      # у тексті — отже згадано
            case = second or "nom"
            # `full` — там, де займенник став би не на своє місце
            # («другом його» замість «його другом»)
            if state is not None and third != "full":
                rivals = state.rivals(entity, self.gender) + [
                    e for e in prop.args.values()
                    if e.key != entity.key
                    and self.gender(e) == self.gender(entity)]
                if name == subject_role and state.subject_key == entity.key:
                    if not self.prodrop:
                        return (self.noun(entity, case, entity.key in state.mentions)
                                if rivals else self.pronoun(entity, "subj"))
                    if allow_drop and state.can_drop(entity):
                        state.pending_drop = True
                        return ""
                    return self.noun(entity, case)
                if (self.object_pronouns and not rivals
                        and state.pronominalizable(entity, self.gender(entity),
                                                   self.gender)):
                    return self.pronoun(entity, case)
            return self.noun(entity, case)

        return re.sub(r"\s+", " ", SLOT.sub(slot, template)).strip()

    # ---- питання -----------------------------------------------------------
    def template_for(self, pred: str, state: _State | None = None) -> str:
        """Шаблон предиката; якщо їх кілька — беремо навмання.

        Варіанти дає вільний порядок слів: «Ця річ була в Петра» і
        «В Петра була ця річ» — те саме, але текст перестає бути
        однаковим у кожній сцені.
        """
        found = self.templates[pred]
        if isinstance(found, str):
            return found
        return found[0] if state is None else state.rng.choice(found)

    def _clause(self, prop: Prop) -> str:
        """Речення без зв'язки й без займенників — питання стоїть окремо."""
        return self._fill(self.template_for(prop.pred), prop, state=None)

    def _question(self, q: Question) -> tuple[str, str]:
        if q.kind is Ask.WHY:
            return (self.questions["why"].format(clause=self._clause(q.about)),
                    self.answers["because"].format(clause=self._clause(q.cause)))
        if q.kind is Ask.WHERE:
            theme = q.about.arg("theme")
            return (self.questions["where"].format(theme=self.noun(theme, "nom")),
                    capitalized(self.answers["at"].format(
                        holder=self.noun(q.entity, self.answers["at_case"]))) + ".")
        if q.kind is Ask.WHO:
            headless = Prop(q.about.pred,
                            {role: e for role, e in q.about.args.items()
                             if role not in ("agent", "experiencer")},
                            tense=q.about.tense)
            without_subject = self._fill(
                re.sub(r"\{(agent|experiencer)(:\w+)?\}", "",
                       self.template_for(q.about.pred)), headless, state=None)
            return (self.questions["who"].format(rest=without_subject),
                    self.noun(q.entity, "nom") + ".")
        if q.kind is Ask.YESNO:
            return (self.questions["yesno"].format(clause=self._clause(q.about)),
                    self.answers["yes"] if q.yes else self.answers["no"])
        feel = self.answers["good"] if q.good else self.answers["bad"]
        who = q.about.arg("experiencer")
        return (self.questions["feel"].format(who=self.noun(who, "nom")), feel)


@dataclass(slots=True)
class _State:
    """Що вже згадано — для займенників і пропуску підмета."""

    sentence: int = 0
    mentions: dict[str, Mention] = field(default_factory=dict)
    subject_key: str = ""
    subject: Entity | None = None
    rng: random.Random = field(default_factory=random.Random)
    recent_subjects: list[Entity] = field(default_factory=list)
    active: list[Entity] = field(default_factory=list)
    seen: dict[str, Entity] = field(default_factory=dict)
    drop_run: int = 0                # скільки безпідметових речень поспіль
    pending_drop: bool = False

    def can_drop(self, entity: Entity) -> bool:
        # після переліку «А хотів це. Б хотів це.» пропущений підмет
        # читається як будь-хто з двох, тому тримаємо ім'я
        if any(other.key != entity.key for other in self.recent_subjects
               if other.concept is Concept.PERSON):
            return False
        """Пропустити підмет можна, якщо поруч не було іншої особи і
        безпідметових речень поспіль ще не набралось два: ланцюжок із двох
        природний, довший робить текст безособовим."""
        others = [e for e in self.active if e.key != entity.key and e.key < "X"]
        return not others and self.drop_run < 2

    def rivals(self, entity: Entity, gender_of) -> list[Entity]:
        """Хто ще міг би стояти за цим займенником.

        Дивимось не лише на сусіднє речення: у сцені з двома речами
        одного роду «її» стає двозначним і через три речення.
        """
        gender = gender_of(entity)
        return [e for key, e in self.seen.items()
                if key != entity.key and gender_of(e) == gender
                and self.sentence - self.mentions[key].sentence <= WINDOW]

    def pronominalizable(self, entity: Entity, gender: str, gender_of) -> bool:
        seen = self.mentions.get(entity.key)
        if seen is None or self.sentence - seen.sentence > 1:
            return False
        rivals = [e for e in self.active
                  if e.key != entity.key and gender_of(e) == gender]
        return not rivals

    def advance(self, prop: Prop, subject_role: str,
                rendered: dict[str, Entity]) -> None:
        self.sentence += 1
        self.drop_run = self.drop_run + 1 if self.pending_drop else 0
        self.pending_drop = False
        subject = prop.args.get(subject_role)
        if previous := self.subject:
            self.recent_subjects = ([previous] + self.recent_subjects)[:2]
        self.subject_key = subject.key if subject else ""
        self.subject = subject
        self.active = list(rendered.values())
        for entity in rendered.values():
            self.mentions[entity.key] = Mention(self.sentence,
                                                entity.key == self.subject_key)
            self.seen[entity.key] = entity


def _subject_role(template: str) -> str:
    """Підмет — перший слот у називному відмінку.

    Саме «в називному», а не «перший»: при зворотному порядку слів
    («в Миколи була ця річ») першим стоїть власник, і якщо вважати
    підметом його, пропуск підмета з'їдає учасника — виходить
    «в була ця річ».
    """
    for name, case, _ in SLOT.findall(template):
        if name != "V" and case in ("", "nom"):
            return name
    return ""


def _one(path: Path) -> dict:
    """Файл з одним записом YAML."""
    return yamlio.loads(path.read_text(encoding="utf-8"))[0]
