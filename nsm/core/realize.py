"""Turning a scene into text in a language: templates, agreement, pronouns.

A language is described by data (`langs/<code>/*.yaml`): names, nouns
with forms, verbs by gender, pronouns, predicate and question templates.
The code is shared by all languages, so a new language is new data
files, not new code.

Pronouns. Repeating «ця їжа» ("this food") in every sentence is exactly
what makes text sound mechanical. The rule is simple and safe: an entity
becomes a pronoun if it was mentioned in the previous sentence and no
other active entity has the same gender. A subject that matches the
subject of the previous sentence simply disappears in pro-drop languages.

    from nsm.core.realize import Language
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
VERB_IN = re.compile(r"\{V:(\w+)")
WINDOW = 3          # how many sentences back an entity still blocks a pronoun
JOIN_RATE = 0.6     # how often an effect becomes a clause, not a sentence
MAX_JOINED = 14     # a longer sentence is not joined any further
STEM = 4            # a shared prefix this long means the same word


def capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


def stopped(clause: str) -> str:
    """A full stop at the end — unless the sentence already ends in a question.

    «Сказав Петрові: «Де яблуко?».» — the question mark inside the quote
    already closes the sentence, and a second stop after the quotes is
    redundant.
    """
    return clause if clause[-2:-1] in "?!" else clause + "."


@dataclass(slots=True)
class Mention:
    """Trace of a mention: when it was last mentioned and in what role."""

    sentence: int
    subject: bool


@dataclass(slots=True)
class Language:
    """Data for one language plus all of the realization logic."""

    code: str
    names: list[dict]
    nouns: dict[str, dict]
    verbs: dict[str, dict]
    pronouns: dict[str, dict]
    determiner: dict
    templates: dict[str, str]
    questions: dict[str, str]
    answers: dict[str, str]
    prodrop: bool = False
    object_pronouns: bool = True     # Spanish clitics change the word order
    combines: dict[str, str] = field(default_factory=dict)  # molecule metadata
    euphony: list[tuple[str, str]] = field(default_factory=list)

    @classmethod
    def load(cls, code: str, root: Path = LANGS) -> Language:
        """A language = four files: names, primes, molecules, grammar."""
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
                   pronouns=grammar["pronouns"], determiner=grammar["determiner"],
                   templates=grammar["templates"],
                   questions=grammar["questions"], answers=grammar["answers"],
                   prodrop=bool(grammar.get("prodrop")),
                   object_pronouns=grammar.get("object_pronouns", True),
                   euphony=[tuple(rule) for rule in grammar.get("euphony", ())])

    @classmethod
    def available(cls, root: Path = LANGS) -> list[str]:
        return sorted(p.name for p in root.iterdir() if p.is_dir())

    # ---- vocabulary --------------------------------------------------------
    def _rivals(self, entity: Entity, case: str, prop: Prop, state: _State,
                subject_role: str, name: str) -> list[Entity]:
        """Who else could stand behind this pronoun at this point in the text.

        A sentence's subject is no rival to its own object: in «Іван сховав
        його» ("Ivan hid it") «його» is surely not Ivan.
        """
        subject = prop.args.get(subject_role)
        same = lambda e: self.pronoun(e, case) == self.pronoun(entity, case)
        nearby = state.rivals(entity, self.gender) + [
            e for e in prop.args.values() if e.key != entity.key]
        return [e for e in nearby if same(e)
                and not (name != subject_role and case != "nom" and subject
                         and e.key == subject.key)]

    def _pronoun_slot(self, template: str, prop: Prop, state: _State,
                      subject_role: str) -> str:
        """The one place in the sentence where a pronoun will go.

        «Він сказав їй» ("he told her") hides both characters at once. A
        name as subject anchors the story, and a pronoun as object keeps it
        from sounding like a report, so the object takes precedence.
        """
        objects = _first_object(template, subject_role)
        for name in [n for n in (objects, subject_role) if n]:
            entity = prop.args.get(name)
            if entity is None or not state.pronominalizable(entity):
                continue
            if name == subject_role and self.prodrop and state.subject_key == entity.key:
                continue
            case = _case_of(template, name)
            if self.pronoun(entity, case) in state.clause_forms:
                continue
            if not self._rivals(entity, case, prop, state, subject_role, name):
                return name
        return ""

    def _needs_pointer(self, entity: Entity, prop: Prop) -> bool:
        """Whether a demonstrative is needed: a second thing of that kind."""
        return any(other.key != entity.key and other.concept is entity.concept
                   for other in prop.args.values())

    def word(self, entity: Entity) -> dict:
        """The word this entity is called by in this language."""
        if entity.concept is Concept.PERSON:
            return self.names[entity.name_index % len(self.names)]
        words = self.nouns[entity.concept.value]
        return words[entity.name_index % len(words)]

    def gender(self, entity: Entity) -> str:
        return self.word(entity)["gender"]

    def noun(self, entity: Entity, case: str, point: bool = False,
             known: bool = True) -> str:
        """The entity's name; `point` — whether a demonstrative is needed.

        Languages without articles call the object simply «м'яч» ("ball"),
        and use a demonstrative only where it is otherwise unclear which
        one is meant. Languages with articles always use one: the first
        mention is indefinite («an apple»), later ones definite («the
        apple»).
        """
        word = self.word(entity)
        if entity.concept is Concept.PERSON:
            return word.get(case) or word["name"]
        form = word.get(case) or word["nom"]
        if word.get("bare"):          # adverbial form: «вдома», «at home»
            return form
        gender = word["gender"]
        if not known and self.determiner.get("first"):
            return f"{self.determiner['first'][gender]} {form}"
        if not (point or self.determiner.get("required")):
            return form
        later = self.determiner["later"]
        pointer = later.get(case, later["nom"])[gender]
        return f"{pointer} {form}".strip()

    def pronoun(self, entity: Entity, case: str) -> str:
        table = (self.pronouns.get("subj" if case == "nom" else case)
                 or self.pronouns["obj"])
        return table.get(self.gender(entity)) or table.get("n", "")

    def verb(self, key: str, gender: str, tense: str) -> str:
        """Verb form; negative predicates have their own key in `verbs`."""
        slot = self.verbs[key].get(tense) or self.verbs[key]["past"]
        if isinstance(slot, dict):
            return slot.get(gender) or slot["m"]
        return slot

    def supports(self, scenario, actions) -> bool:
        """Whether the language has templates and words for every step.

        A pack may bring an action this language has no word for yet;
        then the scenario is simply unavailable for it rather than
        breaking generation.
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

    # ---- realization -------------------------------------------------------
    def render(self, scene: Scene, with_questions: bool = True,
               rng: random.Random | None = None) -> str:
        state = _State(rng=rng or random.Random(hash(scene.pattern) & 0xFFFF))
        lines: list[str] = []
        for prop in scene.props:
            clause, joiner = self._sentence(prop, state, lines[-1] if lines else "")
            if joiner:
                lines[-1] = stopped(lines[-1][:-1] + joiner.format(s=clause))
            else:
                lines.append(stopped(capitalized(self._standalone(prop, clause))))
        text = self._euphonic(" ".join(lines))
        if not with_questions:
            return text
        pairs = [self._question(q) for q in scene.questions]
        return text + "\n" + "\n".join(f"> {q}\n< {a}" for q, a in pairs)

    def _sentence(self, prop: Prop, state: _State,
                  previous: str = "") -> tuple[str, str]:
        template = self.template_for(prop.pred, state)
        subject_role = _subject_role(template)
        joining = self._joins(prop, template, state, previous)
        same_subject = state.subject_key == (
            prop.args[subject_role].key if subject_role in prop.args else "")
        if not joining:
            state.line += 1
            state.clause_forms.clear()
        rendered: dict[str, Entity] = {}
        text = self._fill(template, prop, state, subject_role, rendered,
                          force_drop=joining and same_subject)
        # a two-word sentence almost always means a dropped subject where
        # the sentence is empty without it: «Був далеко», «Сховав її».
        # Then we name it.
        if state.pending_drop and len(text.split()) < 3:
            state.pending_drop = False
            rendered.clear()
            text = self._fill(template, prop, state, subject_role, rendered,
                              allow_drop=False)
        joiner = self.templates.get(f"join_{prop.link}", "") if joining else ""
        state.advance(prop, subject_role, rendered)
        return text, joiner

    def _joins(self, prop: Prop, template: str, state: _State, previous: str) -> bool:
        """Whether the sentence becomes a clause of the previous one.

        The decision is made here and is final: it determines whether a
        new sentence has begun, and so whether a pronoun may be used again.
        """
        if not (prop.link and self.templates.get(f"join_{prop.link}") and previous):
            return False
        if "«" in previous or len(previous.split()) >= MAX_JOINED:
            return False
        if state.rng.random() >= JOIN_RATE:
            return False
        # trial rendering with full words: would any word repeat?
        return not _repeats(previous, self._fill(template, prop, None))

    def _standalone(self, prop: Prop, clause: str) -> str:
        """A sentence on its own: the connector becomes its beginning."""
        if link := prop.link:
            return self.templates.get(f"link_{link}", "{s}").format(s=clause)
        return clause

    def _fill(self, template: str, prop: Prop, state: _State | None,
              subject_role: str = "", rendered: dict | None = None,
              allow_drop: bool = True, force_drop: bool = False) -> str:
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
                rendered[entity.key] = entity      # in the text, so mentioned
            case = second or "nom"
            # `full` — where a pronoun would land in the wrong place
            # («другом його» instead of «його другом»)
            if state is not None and third != "full":
                chosen = self._pronoun_slot(template, prop, state, subject_role)
                # a sentence's subject cannot also be its object, so the
                # pronoun is not ambiguous: «Іван не міг його бачити»
                rivals = self._rivals(entity, case, prop, state, subject_role, name)
                if name == subject_role and state.subject_key == entity.key:
                    if not self.prodrop:
                        if not rivals:
                            state.clause_forms.add(self.pronoun(entity, "subj"))
                        return (self.noun(entity, case,
                                          self._needs_pointer(entity, prop),
                                          entity.key in state.mentions)
                                if rivals else self.pronoun(entity, "subj"))
                    if allow_drop and (force_drop or state.can_drop(entity)):
                        state.pending_drop = True
                        return ""
                    return self.noun(entity, case,
                                     self._needs_pointer(entity, prop),
                                     entity.key in state.mentions)
                if self.object_pronouns and name == chosen:
                    form = self.pronoun(entity, case)
                    state.pronoun_at[entity.key] = state.line
                    state.clause_forms.add(form)
                    return form
            known = state is None or entity.key in state.mentions
            return self.noun(entity, case,
                             self._needs_pointer(entity, prop), known)

        return re.sub(r"\s+", " ", SLOT.sub(slot, template)).strip()

    def _euphonic(self, text: str) -> str:
        """Preposition alternation the language requires but templates lack.

        «був в Марічки» versus «був у Марічки»: between consonants
        Ukrainian and Polish take the full variant.
        """
        for pattern, replacement in self.euphony:
            text = re.sub(pattern, replacement, text)
        return text

    # ---- questions ---------------------------------------------------------
    def template_for(self, pred: str, state: _State | None = None) -> str:
        """The predicate's template; if there are several, pick one at random.

        Free word order gives the variants: «Ця річ була в Петра» and
        «В Петра була ця річ» say the same, but the text stops being
        identical in every scene.
        """
        found = self.templates[pred]
        if isinstance(found, str):
            return found
        if state is None:
            return found[0]
        fresh = [t for t in found if t != state.last_template.get(pred)] or found
        chosen = state.rng.choice(fresh)
        state.last_template[pred] = chosen
        return chosen

    def _clause(self, prop: Prop) -> str:
        """A sentence with no connector or pronouns — questions stand alone."""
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
    """What has been mentioned — for pronouns and subject dropping."""

    sentence: int = 0
    mentions: dict[str, Mention] = field(default_factory=dict)
    subject_key: str = ""
    subject: Entity | None = None
    rng: random.Random = field(default_factory=random.Random)
    recent_subjects: list[Entity] = field(default_factory=list)
    last_template: dict[str, str] = field(default_factory=dict)
    pronoun_at: dict[str, int] = field(default_factory=dict)
    line: int = 0                     # sentence number, not proposition
    clause_forms: set[str] = field(default_factory=set)
    active: list[Entity] = field(default_factory=list)
    seen: dict[str, Entity] = field(default_factory=dict)
    drop_run: int = 0                # subjectless sentences in a row
    pending_drop: bool = False

    def can_drop(self, entity: Entity) -> bool:
        # after a list like «А хотів це. Б хотів це.» a dropped subject
        # reads as either of the two, so we keep the name
        if any(other.key != entity.key for other in self.recent_subjects[:1]
               if other.concept is Concept.PERSON):
            return False
        """Same subject, and no other candidates in nearby sentences — then
        Ukrainian simply does not repeat it. A chain of more than two
        subjectless sentences makes the text impersonal."""
        return self.drop_run < 2

    def rivals(self, entity: Entity, gender_of) -> list[Entity]:
        """Who else could stand behind this pronoun.

        We look beyond the adjacent sentence: in a scene with two things
        of the same gender «її» ("her/it") stays ambiguous three sentences
        later.
        """
        return [e for key, e in self.seen.items()
                if key != entity.key
                and self.sentence - self.mentions[key].sentence <= WINDOW]

    def pronominalizable(self, entity: Entity) -> bool:
        """A pronoun fits if the entity was just mentioned and the adjacent
        sentence did not give the pronoun to someone else.

        «Тарас узяв його. Після цього в нього було яблуко» — «його» and
        «нього» are different things here, and the reader stumbles. So in
        adjacent sentences a pronoun sticks to one and the same character."""
        seen = self.mentions.get(entity.key)
        if seen is None or self.sentence != seen.sentence:
            return False
        held = [key for key, line in self.pronoun_at.items()
                if line == self.line - 1 and key != entity.key]
        return not held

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


def _repeats(before: str, clause: str) -> bool:
    """Whether the subordinate clause repeats a word of the main one.

    «Данило сховав м'яч, тому Микола не міг бачити м'яча» — within one
    sentence a word is not used twice; two sentences are better.
    """
    words = [w.strip(".,:!?«»").lower() for w in before.split()]
    return any(any(_common(word, other) >= STEM for other in words)
               for word in (w.strip(".,:!?«»").lower() for w in clause.split()))


def _common(a: str, b: str) -> int:
    """Length of the shared prefix: «яблуко», «яблука» are the same word."""
    length = 0
    for x, y in zip(a, b):
        if x != y:
            break
        length += 1
    return length


def _first_object(template: str, subject_role: str) -> str:
    """The first object in the template — the only one allowed a pronoun.

    «дав Олі його», «дала йому його»: a second pronoun in a sentence reads
    as yet another person. Only what is named first becomes a pronoun.
    """
    for name, _, mod in SLOT.findall(template):
        if name not in ("V", subject_role) and mod != "full":
            return name
    return ""


def _case_of(template: str, target: str) -> str:
    for name, case, _ in SLOT.findall(template):
        if name == target:
            return case or "nom"
    return "nom"


def _subject_role(template: str) -> str:
    """The subject is the first slot in the nominative case.

    "In the nominative", not "first": with inverted word order («в Миколи
    була ця річ») the owner comes first, and if it were taken as the
    subject, dropping the subject would eat a participant, giving
    «в була ця річ».
    """
    for name, case, _ in SLOT.findall(template):
        if name != "V" and case in ("", "nom"):
            return name
    return ""


def _one(path: Path) -> dict:
    """A file with a single YAML record."""
    return yamlio.loads(path.read_text(encoding="utf-8"))[0]
