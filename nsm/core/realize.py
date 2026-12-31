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

import os
import random
import re
import zlib
from dataclasses import dataclass, field, fields, replace
from functools import cache
from operator import attrgetter
from pathlib import Path

from nsm.core import compose, yamlio
from nsm.core.details import Detail, candidates, use_of
from nsm.core.story import (BEFORE, DAYS, RELATIONS, Ask, Concept, Entity, Prop, Question,
                            Scene, stepping)

ROOT = Path(__file__).resolve().parent
LANGS = ROOT.parent / "langs"
SLOT = re.compile(r"\{(\w+)(?::(\w+))?(?::(\w+))?\}")
VERB_IN = re.compile(r"\{V:(\w+)")
VERB_SLOT = r"\{V:(\w+)(?::\w+)?\}"
# «…гаряча!». Що було потім?» — no stop after a quote that ends in «!» or «?»;
# Spanish puts it back by its euphony
QUOTED_STOP = re.compile(r"([?!][»”])\.")
SUBJECT = re.compile(r"\{\w+:nom(?::\w+)?\}")
FIRST_SLOT = re.compile(r"\{\w+:\w+(?::\w+)?\}")
SPACE_BEFORE_MARK = re.compile(r" (?=[,.:;!?])")    # an empty slot before «:»
# Verb-second word order (grammar `word_order: v2`). A filled clause is
# wrapped in CLAUSE marks, its subject in SUBJECT and its verb's finite
# part in FINITE; a verb form "hatte ~versteckt" or "hob ~+auf" has a
# TAIL that goes to the clause's end. A connective's template puts
# INVERT («dann ⇄{s}») or FINAL («, weil ⇥{s}») right before its clause:
# the verb goes before the subject, or to the very end. `_ordered` puts
# the words in place and takes the marks away, before the euphony.
CLAUSE, SUBJECT_MARK, FINITE, TAIL = "\ue010\ue011", "\ue012\ue013", "\ue014\ue015", "\ue016\ue017"
INVERT, FINAL = "⇄", "⇥"
MARKS = CLAUSE + SUBJECT_MARK + FINITE + TAIL + INVERT + FINAL
ORDER_MARK = re.compile(f"[{MARKS}]")
REMOVE_MARKS = str.maketrans("", "", MARKS)
INNER_CLAUSE = re.compile(f"([{INVERT}{FINAL}]?){CLAUSE[0]}([^{CLAUSE}]*){CLAUSE[1]}")
# where a clause ends for its verb's tail: a quote is none, as direct
# speech follows a colon and a quoted name stays inside its clause:
# «…in den Laden „Sonnenblume“ gegangen»
BOUNDARY = re.compile(r"\s*[,;:(—–]")
VERB_FORM = re.compile(r"\{V:(\w+):\w+\}")
WINDOW = 3          # how many sentences back an entity still blocks a pronoun
# how often a clause joins the previous sentence, how long a sentence
# may grow and how many clauses it may take are the text's rhythm
# (`compose.Style`); a longer sentence is joined further only by a
# contrast, which matters more
CONTRAST_EXTRA = 6
BRIEF = 4           # a template this short is an event fit for «when»
STEM = 4            # a shared prefix this long means the same word
QUOTED = re.compile(r"[«“„][^»”]*[»”]")    # direct speech in a template
QUOTES = "«“„"
PUNCT = ".,:!?«»“”„"
# what a word entry says besides its case forms: «the» of `first` is no noun
NOT_CASES = {"object", "gender", "first", "first_not", "there", "bare"}
# a pronoun has a form of its own after a preposition («на неї», «do
# niego»); a noun takes its plain case there: «на коробку»
AFTER_PREPOSITION = {"objp": "obj", "genp": "gen", "insp": "ins"}
TEMPORAL = ("after", "then")    # «and» says these by itself
KEPT = ("now", "again", "finally")   # «and» keeps these: «… і знову сказав»
LISTED = KEPT + DAYS + ("soon",)     # what an event keeps in a list (`listed`)
# how often an obvious consequence goes unsaid: a reader knows that a
# gift is now with the one who got it, and «Тепер у неї був м'яч» after
# every gift is what makes a text read like a primer
OMIT_RATE = 0.75
THING_ROLES = {"patient", "theme", "stimulus", "offer"}
# who may be glad or run: a verb's person is matched by a pet too
ALIVE = frozenset({Concept.PERSON, Concept.ANIMAL})
# a trait joined by «і» reads as the reason for what follows:
# «Оля не була добра й сказала…» — so a trait ends its sentence; so does
# a kinship, said in the present: «Микола — брат Софії й хотів…»
TRAITS = {"be_good", "not_good", "be_sibling"}
# a sentence that names its subject last takes no «і» after it: «В Олі
# був кіт. Він хотів їсти», not «В Олі був кіт і хотів їсти»; nor does
# one that names a person in what others know: «Усі сусіди знали, що
# Тарас … Одного дня він попросив», not «Одного дня попросив»
NAMED_LAST = {"have_pet", "known_reliable", "known_unreliable"}
# a dilemma ends its sentence: what follows is what is weighed, not one
# more act — «Віктор опинився перед дилемою. Він знав, що…», not "faced
# a dilemma and knew that…"
WEIGHED = {"not_know"}
# how a clause attaches to the sentence before it, by the link it carries
JOINS = {"so": "join_so", "because": "join_because", "but": "join_but",
         "though": "join_though"}
# a fact joined to its opposite just before: «Тарас був близько, а Оля
# далеко» (grammar `join_contrast`, said short by `devices.contrast`)
CONTRASTS = frozenset({("be_near", "be_far"), ("be_far", "be_near"),
                       ("be_good", "not_good"), ("not_good", "be_good")})
# how often a long act is said twice for emphasis: «думав і думав»
# (`devices.repeat`); how often a search that failed makes the story ask
# itself «Де ж була парасолька?» (`devices.wonder`), once a text
REPEAT = 0.3
# how often a detail the scene knows is said where it may be (`_detail`),
# and how long its sentence may grow with it
DETAIL_RATE = 0.5
DETAILED = 20
WONDER = 0.5
# slots that say a number of things, their kind or their trait: «дві
# груші», «ще дві груші», «груш», «два м'ячі» (`pair`), «червоний»
# (`adj`) — never a pronoun, never «цей», never a rival to one
COUNTED = ("num", "more", "kind", "pair", "adj")
# `cap` — a noun that opens a quote, named in full and capitalized:
# «Тарас збрехав їй: «Ключ під ліжком»»
FULL_MODS = ("full", "cap", *COUNTED)
# spot frames: a place with its preposition, picked by the prop's `rel` —
# `at` where something is («під ліжком»), `to` where it goes («під
# ліжко»); never a pronoun, and no rival to one in its own clause
SPOTS = ("at", "to", "from")


_FIRST: dict[int, tuple] = {}     # a language's id → it, and it with its first wordings


def capitalized(text: str) -> str:
    if text[:1] in MARKS and text:      # past the word-order marks (`_ordered`)
        at = next((i for i, c in enumerate(text) if c not in MARKS), len(text))
        return text[:at] + text[at:at + 1].upper() + text[at + 1:]
    return text[:1].upper() + text[1:]


def listed(items: list[str], word: str, apart: str = ", ") -> str:
    """«a», «a і b», «a, b і c»: `word` («і», "or") before the last."""
    if len(items) == 1:
        return items[0]
    return f"{apart.join(items[:-1])} {word} {items[-1]}"


def opened(text: str) -> str:
    """The first letter up, after an opening «¿»: «¿El balón…»."""
    return re.sub(r"^(\W*)(\w)", lambda m: m.group(1) + m.group(2).upper(), text, count=1)


def direct(*about: object) -> bool:
    """Whether a yes-no question about this is asked directly («Did Anna
    give Tom a pear?») or framed («Is it true that…»): half of them, by
    what the question is about, never by its answer — the same in every
    language and run."""
    return zlib.crc32("|".join(map(str, about)).encode("utf-8")) % 2 == 0


def _about(prop: Prop) -> list[str]:
    """A proposition as `direct` reads it: its predicate and who and what
    it is about."""
    return [prop.pred, prop.tense] + [
        f"{role}={getattr(e, 'name_index', e)}:{getattr(e, 'object', '')}:{getattr(e, 'trait', '')}"
        for role, e in sorted(prop.args.items())]


def casual(text: str) -> str:
    """A line as people type it in a chat: lower case, no opening «¿» or
    «¡», a comma for an inner «!», and no final mark: «Привіт! Як
    справи?» — «привіт, як справи»."""
    text = text.lower().replace("! ", ", ").lstrip("¿¡")
    return text.replace(" ¿", " ").replace(" ¡", " ").rstrip("?!. ")


def stopped(clause: str) -> str:
    """A full stop at the end — unless the sentence already ends in a question.

    «Сказав Петрові: «Де яблуко?».» — the question mark inside the quote
    already closes the sentence, and a second stop after the quotes is
    redundant. Where a language puts the stop elsewhere — inside the
    quotes in English, after them even after «?» in Spanish — its
    `euphony` moves it."""
    return clause if clause[-2:-1] in "?!" else clause + "."


@dataclass(slots=True)
class Mention:
    """Trace of a mention: when it was last mentioned and in what role."""

    sentence: int
    subject: bool
    line: int = 0         # the sentence it is in, not the clause


@dataclass(slots=True)
class Language:
    """Data for one language plus all of the realization logic."""

    code: str
    names: list[dict]
    nouns: dict[str, dict]           # concept → its words
    objects: dict[str, dict]         # object id (objects.yaml) → its word
    verbs: dict[str, dict]
    pronouns: dict[str, dict]
    determiner: dict
    templates: dict[str, str]
    questions: dict[str, str]
    answers: dict[str, str]
    prodrop: bool = False
    object_pronouns: bool = True     # Spanish clitics change the word order
    when_pronoun: bool = True        # «Коли Ганна прийшла, вона…»; es/pl drop it
    subject_pronouns: bool = True    # «Він зрадів» in uk; Spanish «él» is emphatic
    combines: dict[str, str] = field(default_factory=dict)  # molecule metadata
    euphony: list[tuple[str, str]] = field(default_factory=list)
    numerals: dict = field(default_factory=dict)       # "1".."11" (and some past) → by case, gender
    # a unit said alike in every gender inside a larger number: Polish
    # «dwadzieścia jeden godzin», not «jedną»
    compound_units: dict = field(default_factory=dict)
    counted: dict[str, str] = field(default_factory=dict)   # from n on: noun form
    agree: dict[str, dict] = field(default_factory=dict)    # words by gender: «Cuántas»
    spots: dict[str, dict] = field(default_factory=dict)    # frame → rel → «під {ins}»
    properties: dict[str, dict] = field(default_factory=dict)   # red → stem, declension
    declension: dict[str, dict] = field(default_factory=dict)   # type → gender → case → ending
    adjective_after: bool = False    # «la pelota roja»
    arithmetic: dict = field(default_factory=dict)   # operation → template(s)
    clock: dict = field(default_factory=dict)        # hours, durations, questions
    calendar: dict = field(default_factory=dict)     # days, months, seasons, questions
    explain: dict = field(default_factory=dict)      # general rules: starts, clauses, frames
    science: dict = field(default_factory=dict)      # alive or not, made of what: facts, rules, frames
    measure: dict = field(default_factory=dict)      # heavier, longer, the shapes: frames
    program: dict = field(default_factory=dict)      # Python programs: names, strings, questions
    geography: dict = field(default_factory=dict)    # places, their forms, facts and questions
    history: dict = field(default_factory=dict)      # dated events, births and questions
    grid: dict = field(default_factory=dict)         # points on a grid: places, moves, questions
    shape: dict = field(default_factory=dict)        # figures and angles drawn on a grid
    numbers: dict = field(default_factory=dict)      # powers, roots, fractions, the number line
    logic: dict = field(default_factory=dict)        # what follows from what is said
    relation: dict = field(default_factory=dict)     # births in order, kinship: facts joined
    sequence: dict = field(default_factory=dict)     # numbers, letters, symbols by one rule
    mind: dict = field(default_factory=dict)         # who saw what, who thinks what
    episode: dict = field(default_factory=dict)      # a plan, its fallbacks, what would have been
    predict: dict = field(default_factory=dict)      # a scene run to what it comes to
    steps: dict = field(default_factory=dict)        # a job's steps, their order, their tools
    estimate: dict = field(default_factory=dict)     # rounding, estimates against exact values
    people: dict = field(default_factory=dict)       # a person's work and age, languages spoken
    figure: dict = field(default_factory=dict)       # a figure said, then explained
    game: dict = field(default_factory=dict)         # tic-tac-toe: the rules and questions
    meaning: dict = field(default_factory=dict)      # how a definition is asked (core/meaning.py)
    forms: dict = field(default_factory=dict)        # how a story is laid out (core/forms.py)
    devices: dict = field(default_factory=dict)      # repetition, a question asked itself, contrast
    # how sentences are put together (core/compose.py): more connectives,
    # clauses told first, time words after the subject, reported speech
    compose: dict = field(default_factory=dict)
    nouns_said: frozenset = frozenset()   # every one-word form of a thing's word
    ask: dict = field(default_factory=dict)          # question word order
    persons: dict = field(default_factory=dict)      # "1" → case → «я», «мені»
    talk: dict = field(default_factory=dict)         # what a talk says, how (core/talk.py)
    words: dict = field(default_factory=dict)        # questions about words (core/words.py)
    spelling: dict = field(default_factory=dict)     # a word as written: letters, case, twins
    symbolic: dict = field(default_factory=dict)     # symbol tasks: copies, edits, step traces, brackets
    application: dict = field(default_factory=dict)  # questions and contrasting situations
    vocabulary: dict = field(default_factory=dict)   # the book senses in a sentence (core/vocabulary.py)
    access: dict = field(default_factory=dict)       # independent questions about concepts and facts
    transfer: dict = field(default_factory=dict)     # context, analogy, transfer (core/transfer.py)
    structured: dict = field(default_factory=dict)   # tables and files of data (core/structured)
    games: dict = field(default_factory=dict)        # game → its phrases (core/group.py)
    skills: dict = field(default_factory=dict)       # skill → its forms: «читати»
    pet_names: dict = field(default_factory=dict)    # a pet's name → its forms: «Вусик», «Вусику»
    chat: dict = field(default_factory=dict)         # system wordings (core/chatfacts.py)
    unknown: dict = field(default_factory=dict)      # asking what the text does not say
    followup: dict = field(default_factory=dict)     # a question that follows an answer
    choices: dict = field(default_factory=dict)      # names, numbers and option labels
    form: dict = field(default_factory=dict)         # instructions about the answer's form
    hello: dict = field(default_factory=dict)        # a chat opened with no text
    known: dict = field(default_factory=dict)        # questions with no text (core/known.py)
    about: dict = field(default_factory=dict)        # what it knows of a thing (core/about.py)
    # records with two languages (core/translate.py): each language as this one names it,
    # the requests, and how its names are written in Latin letters
    translate: dict = field(default_factory=dict)
    pretend: dict = field(default_factory=dict)      # a fact turned around in a game (core/pretend.py)
    instruct: dict = field(default_factory=dict)     # a list or a text edited as asked (core/instruct.py)
    # a conversation (core/conversation.py) says nothing of its own: its
    # parts are other types' records, its greeting and closer `hello`'s
    conversation: dict = field(default_factory=dict)
    org_names: dict = field(default_factory=dict)    # a shop's name → its forms: «Соняшнику»
    # role → its words, called as a name: «мама»; «лікар» and «лікарка»
    roles: dict[str, list[dict]] = field(default_factory=dict)
    # names never drawn (names.yaml `held_out`): the release tells the
    # probe's stories with them, so train never meets them
    held_names: list[dict] = field(default_factory=list)
    # the people a record's names come from (core/names.py): first names by
    # gender, surnames by family; `naming` — how a person is called
    first_names: dict[str, list[dict]] = field(default_factory=dict)
    surnames: list[dict] = field(default_factory=list)
    naming: dict = field(default_factory=dict)
    propername: dict = field(default_factory=dict)  # a name itself, asked of
    held: bool = False               # its records' people come from the held-out names
    # CLDR plural categories as data (grammar `plural`): the first rule a
    # number matches names its category; none — "one" for 1, else "other"
    plural_rules: list = field(default_factory=list)
    # how many letters a held word loses to find its other forms
    # (grammar `stem_cut`, release.stem): «винайти» → «винай»; 0 keeps it
    stem_cut: int = 2
    # verb-second word order (grammar `word_order: v2`, German): a clause
    # marks its subject and its verb, and the connective before it says
    # where the verb goes (`_ordered`)
    v2: bool = False
    # what is worked out once from the data above and asked again and
    # again: a template's fixed words, what its verbs take, the compiled
    # euphony; the data is not changed once loaded
    _memo: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    @cache          # the data is not changed once loaded, so one load serves every caller
    def load(cls, code: str, root: Path = LANGS) -> Language:
        """A language = four files: names, primes, molecules, grammar."""
        folder = root / code
        grammar = _one(folder / "grammar.yaml")
        listed = yamlio.loads((folder / "names.yaml").read_text("utf-8"))
        person = lambda n: {"name": n["name"], "gender": n["gender"], **n.get("forms", {})}
        names = [person(n) for n in listed if "role" not in n and not n.get("held_out")]
        held_names = [person(n) for n in listed if n.get("held_out")]
        primes = yamlio.loads((folder / "primes.yaml").read_text("utf-8"))
        # a concept names things («м'яч») or what tells them apart («червоний»)
        nouns = {p["concept"]: p["words"] for p in primes
                 if not any("property" in w for w in p["words"])}
        properties = {w["property"]: w for p in primes for w in p["words"]
                      if "property" in w}
        molecules = yamlio.loads((folder / "molecules.yaml").read_text("utf-8"))
        forms = {v.lower() for words in nouns.values() for w in words
                 for k, v in w.items() if k not in NOT_CASES and isinstance(v, str)}
        roles: dict[str, list[dict]] = {}
        for n in listed:
            if "role" in n:
                roles.setdefault(n["role"], []).append(person(n))
        first_names, surnames = _people(folder)
        return cls(code=code, names=names, nouns=nouns, roles=roles, held_names=held_names,
                   first_names=first_names, surnames=surnames, naming=grammar.get("naming", {}),
                   propername=grammar.get("propername", {}),
                   objects={w["object"]: w for words in nouns.values() for w in words},
                   properties=properties,
                   declension=grammar.get("declension", {}),
                   adjective_after=grammar.get("adjective") == "after",
                   verbs={m["key"]: m["forms"] for m in molecules},
                   combines={m["key"]: m.get("combines", "") for m in molecules},
                   pronouns=grammar["pronouns"], determiner=grammar["determiner"],
                   templates=grammar["templates"],
                   questions=grammar["questions"], answers=grammar["answers"],
                   prodrop=bool(grammar.get("prodrop")),
                   object_pronouns=grammar.get("object_pronouns", True),
                   when_pronoun=grammar.get("when_pronoun", True),
                   subject_pronouns=grammar.get("subject_pronouns", True),
                   euphony=_rules(grammar), numerals=grammar.get("numerals", {}),
                   compound_units=grammar.get("compound_units", {}),
                   counted=grammar.get("counted", {}), agree=grammar.get("agree", {}),
                   spots=grammar.get("spots", {}),
                   arithmetic=grammar.get("arithmetic", {}), clock=grammar.get("clock", {}),
                   calendar=grammar.get("calendar", {}), explain=grammar.get("explain", {}),
                   science=grammar.get("science", {}), measure=grammar.get("measure", {}),
                   program=grammar.get("program", {}), geography=grammar.get("geography", {}),
                   history=grammar.get("history", {}), grid=grammar.get("grid", {}),
                   shape=grammar.get("shape", {}), numbers=grammar.get("numbers", {}),
                   logic=grammar.get("logic", {}), relation=grammar.get("relation", {}),
                   sequence=grammar.get("sequence", {}), mind=grammar.get("mind", {}),
                   episode=grammar.get("episode", {}),
                   predict=grammar.get("predict", {}), steps=grammar.get("steps", {}),
                   estimate=grammar.get("estimate", {}),
                   people=grammar.get("people", {}), figure=grammar.get("figure", {}),
                   game=grammar.get("game", {}),
                   meaning=grammar.get("meaning", {}), forms=grammar.get("forms", {}),
                   devices=grammar.get("devices", {}), compose=grammar.get("compose", {}),
                   ask=grammar.get("ask", {}),
                   nouns_said=frozenset(f for f in forms if " " not in f),
                   persons=grammar.get("persons", {}), talk=grammar.get("talk", {}),
                   words=grammar.get("words", {}), spelling=grammar.get("spelling", {}),
                    symbolic=grammar.get("symbolic", {}),
                   application=grammar.get("application", {}),
                   vocabulary=grammar.get("vocabulary", {}),
                   access=_one(folder / "access.yaml") if (folder / "access.yaml").exists() else {},
                   transfer=_one(folder / "transfer.yaml") if (folder / "transfer.yaml").exists() else {},
                   structured=_one(folder / "structured.yaml") if (folder / "structured.yaml").exists() else {},
                   games=grammar.get("games", {}),
                   skills=grammar.get("skills", {}), pet_names=grammar.get("pet_names", {}),
                   org_names=grammar.get("org_names", {}),
                   chat=grammar.get("chat", {}), unknown=grammar.get("unknown", {}),
                   choices=grammar.get("choices", {}),
                   followup=grammar.get("followup", {}), form=grammar.get("form", {}),
                   hello=grammar.get("hello", {}), known=grammar.get("known", {}),
                   about=grammar.get("about", {}), conversation=grammar.get("conversation", {}),
                   translate=grammar.get("translate", {}),
                   pretend=grammar.get("pretend", {}),
                   instruct=grammar.get("instruct", {}),
                   plural_rules=grammar.get("plural", []),
                   stem_cut=grammar.get("stem_cut", 2),
                   v2=grammar.get("word_order") == "v2")

    @classmethod
    def available(cls, root: Path = LANGS) -> list[str]:
        with os.scandir(root) as entries:
            return sorted(entry.name for entry in entries if entry.is_dir())

    def first_wordings(self) -> Language:
        """The language whose main questions take their first wording only
        (`_form`): for records that keep to a lexicon's layer, the
        dictionary's, where a lead-in like «Можеш пояснити, …» would say a
        word above it. One per language, so its memo serves every record."""
        if id(self) not in _FIRST:
            asked = {k: v[0] if isinstance(v, list) and not k.endswith("_bare") else v
                     for k, v in self.questions.items()}
            _FIRST[id(self)] = (self, replace(self, questions=asked, _memo={}))
        return _FIRST[id(self)][1]

    def with_held_names(self) -> Language:
        """The language whose records' people are given the held-out
        names and surnames (core/names.py): the same stories, told of
        people train never meets."""
        return replace(self, held=True, _memo={})

    # ---- vocabulary --------------------------------------------------------
    def _rivals(self, entity: Entity, case: str, prop: Prop, state: _State,
                subject_role: str, name: str, template: str = "") -> list[Entity]:
        """Who else could stand behind this pronoun at this point in the text.

        A sentence's subject is no rival to its own object: in «Іван сховав
        його» ("Ivan hid it") «його» is surely not Ivan. Nor is an object a
        rival to its own subject: «He gave two eggs to Peter» cannot mean
        Peter, so only the sentences before can make «he» unclear.
        A place said with an adverb («вдома») is never a pronoun's
        antecedent. The object of a verb that takes only things («шукав
        його») is no person, and the one who «пішов» or «зрадів» — a role
        the verb gives only to persons — is no key, unless it is a pet,
        which is glad and runs too; but «де він» may be a person, whatever
        the world allows, and «вона була добра» may be the food: a trait
        describes things too. A subject that goes on from its last
        sentence competes only with those named in that sentence or after
        it: «Оля взяла хліб. Потім Ганна повернулася. Вона…» is Ганна.
        """
        subject = prop.args.get(subject_role)
        thing_only = name in THING_ROLES and case != "nom"
        person_only = (bool(template) and prop.pred not in TRAITS
                       and self._takes(template, name) == {"person"})
        said = ({role for role, case, mod in _slots(template)
                 if mod not in COUNTED and case not in SPOTS}
                if template else prop.args)
        own = [] if name == subject_role else [
            e for role, e in prop.args.items() if e.key != entity.key and role in said]
        nearby = state.rivals(entity, self.gender)
        if name == subject_role and state.subject_key == entity.key:
            since = state.mentions[entity.key].line
            nearby = [e for e in nearby if state.mentions[e.key].line >= since]
        nearby += own
        if not nearby:
            return []
        form = self.pronoun(entity, case)
        same = lambda e: (self.pronoun(e, case) == form
                          and e.key not in state.persons     # «я» is no «він»
                          and not self.word(e).get("bare")
                          and not (thing_only and e.concept is Concept.PERSON)
                          # a pet is glad and runs too: «кіт прибіг до нього. Він
                          # зрадів» may be the cat
                          and not (person_only and e.concept not in ALIVE))
        return [e for e in nearby if same(e)
                and not (name != subject_role and case != "nom" and subject
                         and e.key == subject.key)]

    def _takes(self, template: str, role: str) -> frozenset[str]:
        """What the template's verbs take in this role, by their `combines`:
        {"person"} for the one who «пішов»; empty if they do not say."""
        memo = ("takes", template, role)
        if memo not in self._memo:
            kinds: set[str] = set()
            for key in VERB_IN.findall(template):
                for pair in self.combines.get(key, "").split(","):
                    name, _, classes = pair.partition(":")
                    if name.strip() == role:
                        kinds |= {c.strip() for c in classes.split("|")}
            self._memo[memo] = frozenset(kinds)
        return self._memo[memo]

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
            thing_only = name in THING_ROLES and _case_of(template, name) != "nom"
            if entity is None or entity.key in state.persons or not state.pronominalizable(
                    entity, self.gender, persons=not thing_only):
                continue
            if name == subject_role and self.prodrop and (
                    state.subject_key == entity.key or not self.subject_pronouns):
                continue
            case = _case_of(template, name)
            # one form, one referent per sentence: «сховав його, тож Оля
            # не бачила його» is fine, «дав йому його» is not
            if state.clause_forms.get(self.pronoun(entity, case), entity.key) != entity.key:
                continue
            if not self._rivals(entity, case, prop, state, subject_role, name, template):
                return name
        return ""

    def _needs_pointer(self, entity: Entity, prop: Prop) -> bool:
        """Whether a demonstrative is needed: a second thing of that kind.
        A pear and a carrot are told apart by their words: no «цю»."""
        return any(other.key != entity.key and other.concept is entity.concept
                   and other.object == entity.object for other in prop.args.values())

    def word(self, entity: Entity) -> dict:
        """The word this entity is called by in this language."""
        if entity.concept is Concept.PERSON:
            if entity.object:                 # «мама», "Mom"; «лікар» or «лікарка»
                words = self.roles[entity.object]
                return words[entity.name_index % len(words)]
            return self.names[entity.name_index % len(self.names)]
        if entity.concept is Concept.SKILL:   # «читати»: no pronoun stands for it
            return {"gender": "n", **self.skills[entity.object]}
        if entity.concept is Concept.NAME:    # «Вусик», "Whiskers": a word, no pronoun
            return {"gender": "m", **self.pet_names[entity.object]}
        if entity.concept is Concept.ORG:     # «Соняшник», "Sunflower": a name too
            return {"gender": "m", **self.org_names[entity.object]}
        return self.objects[entity.object]

    def gender(self, entity: Entity) -> str:
        return self.word(entity)["gender"]

    def noun(self, entity: Entity, case: str, point: bool = False,
             known: bool = True, negative: bool = False, bare: bool = False,
             fresh: bool = False) -> str:
        """The entity's name; `point` — whether a demonstrative is needed.

        Languages without articles call the object simply «м'яч» ("ball"),
        and use a demonstrative only where it is otherwise unclear which
        one is meant. Languages with articles always use one: the first
        mention is indefinite («an apple»), later ones definite («the
        apple»). `negative` — the first mention in a negative clause takes
        the word's `first_not` where it has one: "did not give me any
        bread", not "some bread". `bare` — with its trait and no article,
        as a table cell says it: "red pencil". `fresh` — a first mention
        new to the scene even where the word comes definite, the chair of
        the room: "brought a chair"; a person called by a word has its
        own: "asked a neighbor".
        """
        word = self.word(entity)
        if entity.concept is Concept.PERSON:
            if fresh and not known and word.get("first"):
                return word["first"]
            return word.get(case) or word.get(AFTER_PREPOSITION.get(case, case)) or word["name"]
        if entity.concept in (Concept.NAME, Concept.ORG):   # a name takes no article: "Whiskers"
            return word.get(case) or word["nom"]
        form = word.get(case) or word.get(AFTER_PREPOSITION.get(case, case)) or word["nom"]
        if word.get("bare"):          # adverbial form: «вдома», «at home»
            return form
        gender = word["gender"]
        # the article the noun takes: an adjective after "ein" ends
        # otherwise than after "der" (German «ein roter Ball», «der rote Ball»)
        own_first = _by_case((negative and word.get("first_not"))
                             or (not fresh and word.get("first")), case)
        if bare:
            article = "bare"
        elif not known and self.determiner.get("first"):
            article = "own" if own_first else "first"
        elif point or self.determiner.get("required"):
            article = "later"
        else:
            article = "bare"
        # its trait at the first mention, and every time where another of
        # its kind is in the scene: «червоний м'яч» — then no «цей»
        if entity.trait and (not known or bare or entity.alike):
            adjective = self.adjective(entity.trait, gender, case, article)
            # a word may stand on the other side: French «une petite balle rouge»
            after = self.adjective_after != bool(self.properties[entity.trait].get("before"))
            form = f"{form} {adjective}" if after else f"{adjective} {form}"
            point = point and not entity.alike
        if bare:
            return form
        if not known and self.determiner.get("first"):    # «some bread»
            first = own_first or (
                negative and self.determiner.get("first_not")
                and self._determined("first_not", case, gender)) or self._determined(
                    "first", case, gender)
            return f"{first} {form}".strip()
        if not (point or self.determiner.get("required")):
            return form
        return f"{self._determined('later', case, gender)} {form}".strip()

    def _determined(self, which: str, case: str, gender: str) -> str:
        """An article of grammar `determiner`: by gender alone («un»,
        «una»), or by case, then gender («einen», «einem»)."""
        table = self.determiner[which]
        if isinstance(next(iter(table.values())), dict):     # by case
            table = (table.get(case) or table.get(AFTER_PREPOSITION.get(case, case))
                     or table["nom"])
        return table.get(gender) or table.get("m", "")

    def counted_phrase(self, entity: Entity, case: str, count: int,
                       more: bool = False) -> str:
        """A number of things: «одну грушу», «дві груші», «п'ять груш».

        The numeral agrees with the noun in gender and case where it has
        such forms; the number picks the noun's form (grammar `counted`:
        from 2 on `pl`, from 5 on `genpl`; "" — the slot's own case).
        `more` — on top of what was there: «ще дві», "two more".
        """
        return self.counted_word(self.word(entity), case, count, more)

    def counted_word(self, word: dict, case: str, count: int, more: bool = False) -> str:
        """A number of a word that is no thing of the world: «дві години»."""
        numeral = self.numeral(count, word["gender"], case)
        form = self.count_form(count) or case
        frame = self.templates.get("counted_more" if more else "counted", "{num} {noun}")
        return frame.format(num=numeral, noun=word.get(form) or word["nom"])

    def numeral(self, count: int, gender: str, case: str) -> str:
        """The numeral alone, in the case and gender it agrees with:
        «одну», «дві», "two". A count `numerals` does not list is said
        in words (core/number_words.py), «тринадцять», its last unit, where
        the words end in one, in the gender and case it agrees with:
        «тридцять одну», «trzydzieści dwie», «treinta y una», «trente et
        une» — unless `compound_units` says it alike in every gender
        («dwadzieścia jeden»). `numerals` lists the rest whose form differs:
        «veintiún», a ten and a unit in one word."""
        numeral = self.numerals.get(str(count))
        if numeral is None:
            from nsm.core import number_words
            said = number_words.say(self, count, case)
            unit = count % 10
            if count > 20 and unit and str(unit) in self.numerals:
                own = self.compound_units.get(str(unit)) or self.numeral(unit, gender, case)
                for plain in {self.numeral(unit, "m", case), number_words.say(self, unit, case)}:
                    if said.endswith(" " + plain):
                        return said[: -len(plain)] + own
            return said
        if isinstance(numeral, dict):                 # by case, if it has cases
            numeral = numeral.get(case) or numeral.get("nom") or numeral
        if isinstance(numeral, dict):                 # by gender
            numeral = numeral.get(gender) or numeral["m"]
        return numeral

    def count_form(self, count: int) -> str:
        """The noun form a number takes (grammar `counted`): «дві груші» —
        `pl`, «п'ять груш» — `genpl`, one — "" (the slot's own case): the
        form of the first number of the count's plural category
        (`plural`), `one` of 1, `few` of 2, any other of the last —
        «двадцять одну годину», «двадцять дві години», «тринадцять годин»."""
        starts = sorted(int(n) for n in self.counted) or [1]
        start = {"one": 1, "few": 2}.get(self.plural(count), starts[-1])
        if str(start) not in self.counted:
            start = max((n for n in starts if n <= count), default=1)
        return self.counted.get(str(start)) or ""

    def adjective(self, value: str, gender: str, case: str, article: str = "") -> str:
        """«червоний», «червону», «червоною»: the stem and the ending its
        declension gives for the gender and case. A declension may end
        otherwise by the article before it, as `<case>.<article>` —
        `first` (German «einen roten»), `later` («den roten»), `bare`
        («roten Saft»); the plain case serves the rest."""
        word = self.properties[value]
        table = self.declension[word["type"]][gender]
        ending = table.get(f"{case}.{article}") if article else None
        return word["stem"] + (ending if ending is not None else table[case])

    def spot_phrase(self, entity: Entity, frame: str, rel: str,
                    known: bool = True) -> str:
        """A place with its preposition: «у коробці», «під ліжко», "on the
        shelf". The grammar's frame names the case the noun takes."""
        pattern = self.spots[frame][rel]
        case = re.search(r"\{(\w+)\}", pattern).group(1)
        return pattern.replace(f"{{{case}}}", self.noun(entity, case, known=known))

    def _said_as(self, entity: Entity, case: str, clause: str) -> bool:
        """The clause before has the entity in the very form this slot
        needs, so the slot may stay empty: «wziął jabłko i zjadł», but not
        «mogła dosięgnąć go i wzięła» (genitive, then accusative)."""
        words = set(re.findall(r"[\w'’]+", clause.lower()))
        forms = {self.pronoun(entity, case), self.noun(entity, case).split()[-1]}
        return any(form.lower() in words for form in forms)

    def pronoun(self, entity: Entity, case: str) -> str:
        table = (self.pronouns.get("subj" if case == "nom" else case)
                 or self.pronouns["obj"])
        return table.get(self.gender(entity)) or table.get("n", "")

    def personal(self, person: str, entity: Entity, case: str) -> str:
        """Someone as the one who speaks («я», «мені», "me") or, in
        reported speech, as the one the speech is about: «що Петро не дав
        йому груші». The subject of a reported clause goes unsaid where
        the verb's form shows who it is: «сказав, що довго шукав м'яч»."""
        if person == "3":
            return "" if case == "nom" and self.prodrop else self.pronoun(entity, case)
        forms = self.persons[person]
        return forms.get(case, forms.get("obj", ""))

    def verb(self, key: str, gender: str, tense: str, number: str = "",
             person: str = "") -> str:
        """Verb form; negative predicates have their own key in `verbs`.
        «-» is a form that is not said: the present of «бути» in «м'яч удома».
        `number` — the form a counted subject takes, where the verb has
        one: «były dwa jabłka», «było pięć jabłek». `person` — "1" for the
        one who speaks, where the verb has a form of its own for it
        (`past1`: «szukałem», «busqué»); else the usual form: «я шукав»."""
        forms = self.verbs[key]
        if person and tense + person in forms:
            tense += person
        slot = forms[tense] if tense in forms else forms["past"]
        if isinstance(slot, dict):
            slot = slot.get(number) or slot.get(gender) or slot["m"]
        return "" if slot == "-" else slot

    def supports(self, scenario, actions) -> bool:
        """Whether the language has templates and words for every step.

        A pack may bring an action this language has no word for yet;
        then the scenario is simply unavailable for it rather than
        breaking generation. A scenario of one calendar (`langs`: a
        holiday such as Wigilia) is told in its languages only.
        """
        if scenario.langs and self.code not in scenario.langs:
            return False
        preds = {line["pred"] for line in scenario.opening}
        # a goal's plot may take any of the actions it names
        steps = scenario.steps + ([{"action": a} for a in scenario.needs]
                                  if scenario.goal else [])
        for step in steps:
            action = actions[step["action"]]
            preds.add(action.say)
            preds.update(e.pred for e in action.entails)
            if "by_kind" in step:          # then the questions ask what is a kind of what
                preds.add("is_kind")
        if not preds <= set(self.templates):
            return False
        # every variant, a relation's own included (`put_spot_in`)
        variants = [t for pred in preds
                    for key in (pred, *(f"{pred}_{rel}" for rel in RELATIONS))
                    if key in self.templates for t in _listed(self.templates[key])]
        keys = {m.group(1) for t in variants for m in VERB_IN.finditer(t)}
        return keys <= set(self.verbs)

    # ---- realization -------------------------------------------------------
    def render(self, scene: Scene, with_questions: bool = True,
               rng: random.Random | None = None, listed: bool = False,
               tabled: frozenset[int] = frozenset(), parallel: str = "") -> str:
        """Propositions → sentences. Neighbours share a sentence where the
        language has a way to join them: «… й пішла», «…, але не знайшла»,
        «Коли … повернулася, вона …». One clause per sentence is what made
        the text read like a police report. `listed` — what happened as a
        numbered list instead (`listed`), one step a line. `tabled` — the
        ids of facts a table says (`forms.table`): the text knows them and
        tells the rest, its first sentence naming who it is about."""
        state = _State(rng=rng or random.Random(hash(scene.pattern) & 0xFFFF),
                       rich=bool(scene.since), composed=bool(scene.since),
                       details=candidates(scene.props, scene.since),
                       parallel=parallel,
                       order={id(p): i for i, p in enumerate(scene.props)} if parallel else {})
        if listed:
            text = self._euphonic("\n".join(self.listed(scene.props, state)))
        elif tabled:
            self.narrate([p for p in scene.props if id(p) in tabled], state)
            text = self._euphonic(" ".join(self.narrate(
                [p for p in scene.props if id(p) not in tabled], state, named=True)))
        else:
            text = self._euphonic(" ".join(self.narrate(scene.props, state)))
        if not with_questions:
            return text
        # the scene draws which yes-no questions are asked directly: one
        # world fact («a ball is a kind of toy») is asked both ways
        pairs = self.question_pairs(scene.questions, state.told, repr(scene.props), state.fresh)
        # a scene may ask nothing (a word's example in `defrule`): then the
        # text ends where the telling does, with no line break after it
        return "\n".join([text, *(f"> {q}\n< {a}" for q, a in pairs)])

    def narrate(self, props: list[Prop], state: _State, item: bool = False,
                starts: list[Prop] | None = None, named: bool = False) -> list[str]:
        """Propositions → sentences, each capitalized and stopped. The
        state says who speaks, if anyone (`_State.persons`): then the same
        templates tell it in the first person — «Я шукав м'яч під ліжком,
        але не знайшов його». `item` — one line of a list (`listed`): its
        first clause names who acts, and keeps its link, as the line
        before it is what it links to. `named` — its first clause names
        who acts, as after a table. `starts` — if given, gets the
        proposition each sentence starts with.

        Two neighbours may be told in another order or shape
        (`compose.reordered`): «Коли …, …», «…, бо …». Such a telling is
        tried on the state and taken back if it does not come out — the
        clause would not join, or would say direct speech — and the two
        are then told plainly."""
        text = _Text([], [] if starts is None else starts)
        # what the action already says may go unsaid: «дав їй м'яч» needs
        # no «тепер м'яч був у неї» every time
        omit_after = self.compose.get("omit_after", {})
        props = [p for i, p in enumerate(props)
                 if not (p.obvious and (state.draw("omit", p.pred, id(p)).random() < OMIT_RATE
                                        or i and omit_after.get(props[i-1].pred) == p.pred))]
        i = 0
        while i < len(props):
            prop = props[i]
            following = props[i + 1] if i + 1 < len(props) else None
            state.current = id(prop)
            plan = compose.reordered(self, prop, following, state, item)
            if plan:
                saved = state.snapshot(), text.copy()
                if self._planned(plan, prop, following, state, text, named):
                    i += 2
                    continue
                state.restore(saved[0])
                text.restore(saved[1])
            self._tell(prop, state, text, item, named)
            i += 1
        if text.wonder:
            text.lines.append(text.wonder)
            text.starts.append(None)
            state.asking = False
        return text.lines

    def _tell(self, prop: Prop, state: _State, text: _Text, item: bool = False,
              named: bool = False, told_as: Prop | None = None, must_join: bool = False) -> bool:
        """One proposition told on: a sentence of its own, or a clause
        joined to the last one. `told_as` — the proposition it stands for,
        when it is a copy told in another order (`compose.reordered`):
        the questions ask the original as the text said it. `must_join` —
        it is told only joined to the sentence before, and not at all,
        returning False, if it would not join or would quote someone."""
        original = told_as or prop
        state.current = id(original)
        lines = text.lines
        if not (lines or item) and prop.link not in ("", *DAYS):   # nothing to link to
            prop = replace(prop, link="")
        if prop.link == BEFORE:    # told after what followed it: «had put»
            prop = replace(prop, tense="plup")
        state.must_join = must_join
        clause, joiner = self._sentence(prop, state, lines[-1] if lines else "", text.joins,
                                        alone=(item or named) and not lines)
        state.must_join = False
        if must_join and (not joiner or _speech(clause)):
            return False
        if text.wonder and not joiner:  # the sentence it follows has ended
            lines.append(text.wonder)
            text.starts.append(None)
            text.wonder, state.asking = "", False
        if joiner:
            lines[-1] = stopped(lines[-1][:-1] + joiner.format(s=clause))
        else:
            lines.append(stopped(capitalized(self._standalone(prop, clause, state))))
            text.starts.append(original)
            text.joins = []
        self._wondered(prop, state, text)
        return True

    def _planned(self, plan: tuple, prop: Prop, following: Prop, state: _State,
                 text: _Text, named: bool) -> bool:
        """Two neighbours told as `compose.reordered` drew: a subordinate
        clause first («Хоча Олег довго шукав її, він не знайшов її»), or
        the second one first with the first joined after it («Тарас не
        бачив її, бо Оля сховала її»). False if it does not come out."""
        if plan[0] == "turn":
            _, first, second = plan
            return (self._tell(first, state, text, named=named, told_as=following)
                    and self._tell(second, state, text, named=named, told_as=prop, must_join=True)
                    and compose.fits(text.lines[-1], state))
        _, key, sub, main = plan
        state.current = id(prop)
        held, _ = self._sentence(sub, state, "", alone=True)
        if _speech(held) or (key != "when" and len(held.split()) > compose.FRONTED_WORDS):
            return False
        state.current = id(following)
        clause, _ = self._sentence(main, state, text.lines[-1] if text.lines else "", text.joins,
                                   after_when=True)
        sentence = stopped(capitalized(self.pick(key, state).format(sub=held, main=clause)))
        if key != "when" and not compose.fits(sentence, state):
            return False
        if text.wonder:
            text.lines.append(text.wonder)
            text.starts.append(None)
            text.wonder, state.asking = "", False
        text.lines.append(sentence)
        text.starts.append(prop)
        text.joins = []
        self._wondered(following, state, text)
        return True

    def _wondered(self, prop: Prop, state: _State, text: _Text) -> None:
        """«…, але не знайшов її. Де ж була парасолька?» — the narrator's
        question, after the sentence ends; not one in what someone tells
        («Я шукав…»)."""
        if (not state.wondered and not state.persons
                and (asked := self.devices.get("wonder", {}).get(prop.pred))
                and state.draw("wonder", prop.pred).random() < WONDER):
            text.wonder = opened(self._fill(asked, prop, None))
            state.wondered = state.asking = True

    def listed(self, props: list[Prop], state: _State) -> list[str]:
        """What happened, numbered in the order it happened: the opening
        told as prose on the first line, then one step a line (`steps`) —
        «1. Ганна залишила телефон удома.», «4. Олег шукав парасольку на
        ліжку, але не знайшов її й здивувався.» What comes of an event
        stays on its line, so «what happened after that» is the next line.
        An event told back («До того вона поклала…») takes its place in
        time. A line starts with no «so» or «then»: the order is the
        list's own, and why is what the questions ask; a time of day,
        «now», «again», «soon» and «finally» stay, and a state that follows
        an action says «now» as in prose. Each line names who acts first;
        a sentence told in the same words as an earlier one says
        «again»."""
        opening, lines = steps(props)
        head = self.narrate(opening, state)
        said = set(head)
        items: list[str] = []
        for line in lines:
            group = [replace(p, link="") if p.link == BEFORE else p for p in line]
            first = group[0]
            # a state after an action keeps its «now»: «6. Тепер м'яч був у Данила.»
            if first.link not in LISTED and (
                    first.action or f"link_{first.link}_state" not in self.templates):
                group[0] = replace(first, link="")
            starts: list[Prop] = []
            sentences = self.narrate(group, state, item=True, starts=starts)
            # «2. … She was sad. … 5. … She was sad.» — the second time it
            # is «again»: told anew, with «again» where a sentence repeats
            again = {id(starts[k]) for k, sentence in enumerate(sentences)
                     if starts[k] is not None and sentence in said and not starts[k].link}
            if again and "link_again" in self.templates:
                group = [replace(p, link="again") if id(p) in again else p for p in group]
                sentences = self.narrate(group, state, item=True)
            said |= set(sentences)
            # the questions reuse the words the list chose for each event
            for told, prop in zip(group, line):
                if told is not prop and id(told) in state.told:
                    state.told[id(prop)] = state.told.pop(id(told))
                if told is not prop and id(told) in state.fresh:
                    state.fresh[id(prop)] = state.fresh.pop(id(told))
            if sentences:
                items.append(" ".join(sentences))
        return [" ".join(head)] * bool(head) + [f"{i}. {t}" for i, t in enumerate(items, 1)]

    def pick(self, key: str, state: _State | None, conceded: bool = False,
             clause: str = "") -> str:
        """A connective or frame; a list in the grammar means variants. A
        story or a talk (`_State.composed`) has the language's further
        ones too (`compose.more`): «тому», «тож», «через це»; and, for a
        contrast that concedes (`compose.concessive`), the words that say
        so: "Still, he did not find it" (`<key>_conceded`). `clause` — what
        the connective goes with: not one that says a word of it again,
        "Still, she still could not swim", where another will do."""
        found = self.templates.get(key, "")
        if state is not None and state.composed:
            more = self.compose.get("more", {})
            further = [*_listed(more.get(key, [])),
                       *(_listed(more.get(f"{key}_conceded", [])) if conceded else [])]
            if further:
                found = (_listed(found) if found else []) + further
        if isinstance(found, str):
            return found
        if state is None:
            return found[0]
        if clause and len(found) > 1:
            found = [f for f in found if not _repeats(clause, SLOT.sub(" ", f))] or found
        # a relative clause draws as its sentence would (`template_for`)
        return (state.draw("variant", key.removeprefix("rel_")).choice(found) if state.parallel
                else state.rng.choice(found))

    def _sentence(self, prop: Prop, state: _State, previous: str = "",
                  joins: list[str] | None = None, alone: bool = False,
                  after_when: bool = False) -> tuple[str, str]:
        """One clause, and the connective that attaches it to `previous`
        ("" if it starts a sentence); `joins` records how the sentence was
        built so far. `alone` — a «when» clause: keeps its subject.
        `after_when` — the main clause after it: same sentence, and its
        subject is the one the «when» clause just named."""
        joins = [] if joins is None else joins
        free = not (alone or after_when)
        joiner = ""
        plain = ""                         # the template said twice, if it is
        key = self._purposed(prop, state)  # «хотіла почитати книжку»
        if free and (relative := self._relative(prop, state, previous, joins, key)):
            template, joiner = relative, "join_rel"     # «м'яч, який хотіла Оля»
            state.told[state.current] = self._main_of(key, relative)
        else:
            template = self.template_for(key, state, prop.rel, previous)
            state.told[state.current] = template
            # said twice for emphasis: «думав і думав»; a question asks it
            # plainly, as `told` keeps
            if (not prop.rel and key == prop.pred
                    and (twice := self.devices.get("repeat", {}).get(prop.pred))
                    and not state.brief and state.rng.random() < REPEAT):
                plain, template = template, twice
        subject_role = _subject_role(template)
        same_subject = state.subject_key == (
            prop.args[subject_role].key if subject_role in prop.args else "")
        # a contrast with what the clause before says may concede it
        state.conceded = compose.concedes(
            state.last_pred, state.last_keys, prop,
            prop.args[subject_role].key if subject_role in prop.args else "")
        if free and not joiner:
            joiner = self._joiner(prop, template, subject_role, same_subject,
                                  state, previous, joins)
        if joiner == "join_and" and plain:     # not «пішла й шукала й шукала»
            template = plain
        if joiner == "join_and":
            template = self._gapped(prop, template, same_subject, state)
        elif joiner == "join_contrast":            # «…, а там мало»
            template = self.devices.get("contrast", {}).get(prop.pred, template)
        if joiner:
            joins.append(joiner)
        if not (joiner or after_when):
            state.line += 1
            state.opened = prop.link
            state.clause_forms.clear()
        rendered: dict[str, Entity] = {}
        # what `_fill` changes, to undo it if the subject must be named after all
        forms_before, pronoun_at_before = dict(state.clause_forms), dict(state.pronoun_at)
        mode = self._subject_mode(template, subject_role, same_subject,
                                  joiner, alone, after_when, prop.link)
        if state.asking and not (joiner or after_when):
            mode = "name"                  # after «Де ж була парасолька?» not «Вона…»
        # a cause after its effect keeps its object: «не бачив її, бо Джин
        # її сховала», not «…, бо Джин сховала»
        text = self._fill(template, prop, state, subject_role, rendered,
                          subject=mode, joined=bool(joiner) and joiner != "join_because")
        # a two-word sentence almost always means a dropped subject where
        # the sentence is empty without it: «Був далеко», «Сховав її».
        # Then we name it. A joined clause may be short: «… й пішла».
        # A pronoun, where nobody else could be meant: «Тому він боявся».
        # Without subject pronouns two words are a sentence («Se alegró»,
        # «Luego salió»), one is not: «Desayunó» — then the name: «Sofía
        # desayunó».
        short = (len(text.split()) < 3 if self.subject_pronouns
                 else len(text.split()) < 2 and not prop.link)
        if state.pending_drop and not (joiner or after_when) and short:
            state.pending_drop = False
            state.clause_forms, state.pronoun_at = forms_before, pronoun_at_before
            rendered.clear()
            entity = prop.args.get(subject_role)
            clear = entity and not self._rivals(entity, "nom", prop, state,
                                                subject_role, subject_role, template)
            text = self._fill(template, prop, state, subject_role, rendered,
                              allow_drop=False,
                              subject="pronoun" if clear and self.subject_pronouns else "")
        if free and joiner != "join_rel" and state.details and not state.detailed:
            text = self._detail(prop, template, text, subject_role, state,
                                previous if joiner else "")
        before = state.subject_key, state.subject
        state.advance(prop, subject_role, rendered)
        if joiner == "join_rel":
            # «…олівець, який хотіла Леся.» Леся was no subject of the
            # sentence, so the next one names her: «Леся без дозволу взяла…»
            state.subject_key, state.subject = before
        if not joiner:
            state.last_clause = text
            return text, ""
        last, state.last_clause = state.last_clause, text
        if joiner == "join_and" and "," in last and "join_and_comma" in self.templates:
            joiner = "join_and_comma"     # «думала, що він удома, і шукала»
        connective = self.pick(joiner, state, conceded=state.conceded, clause=text)
        if joiner.startswith("join_and") and prop.link in KEPT:    # «… і тепер знав»
            connective = connective.replace("{s}", self.pick(f"link_{prop.link}", state))
        return text, connective

    def _has(self, key: str, state: _State) -> bool:
        """Whether the language has this connective for this telling."""
        return key in self.templates or (state.composed and key in self.compose.get("more", {}))

    def _joiner(self, prop: Prop, template: str, subject_role: str,
                same_subject: bool, state: _State, previous: str,
                joins: list[str]) -> str:
        """The grammar key that joins this clause to the previous sentence,
        or "" for a new sentence.

        Contrast always joins: «шукала його там, але не знайшла». A clause
        with the same subject and no other relation becomes a coordinated
        one with the subject left out — once per sentence: «пішла, і
        шукала, і знайшла» is a list, not a story. The decision is final:
        it fixes whether a new sentence has begun, and so whether a pronoun
        may be used again. What an action makes obvious joins the action
        itself only with its own link: «дала дві й тепер мала три», not
        «took the key and had the key»; two consequences join freely: «не
        бачила її й не знала, де вона». Nothing joins a «now» state: «Now
        she had the pear. She moved the bag…», not «… had the pear and
        moved the bag».
        """
        extra = CONTRAST_EXTRA if prop.link == "but" or state.must_join else 0
        if not self._joinable(previous, joins, state, extra) or state.detail_line == state.line:
            return ""                      # nothing joins after a detail either
        key = JOINS.get(prop.link)
        if key is None and not prop.link and (state.last_pred, prop.pred) in CONTRASTS:
            key = "join_contrast"
        if (key is None and same_subject and prop.link in ("", *TEMPORAL, *KEPT)
                and "join_and" not in joins and _leads(template, subject_role)
                and state.last_pred not in TRAITS | NAMED_LAST | WEIGHED and state.last_link != "now"
                # The two needs already form a pair. Looking for any "and"
                # in the next clause would also split idioms like «так і не».
                and prop.pred != "want_eat_drink" and not self._coordinated(previous)
                and not (prop.obvious and state.last_action and prop.link not in KEPT)
                and (prop.link not in KEPT or f"link_{prop.link}" in self.templates)
                and not (prop.link in KEPT and not self.prodrop
                         and self._comma_link(prop.link))):
            key = "join_and"
        if key is None or not self._has(key, state):
            return ""
        if key == "join_so" and (state.opened == "so" or key in joins):
            return ""                      # one «so» a sentence: not «So …, so …»
        gapped = key == "join_and" and self._gapped(prop, template, same_subject, state)
        if gapped and gapped != template:  # the same again: always one sentence,
            return key                     # «had three carrots and three cucumbers»
        # Keep short, closely related actions together where a standalone
        # second clause would bring back the same name.
        pair = key == "join_and" and (state.last_pred, prop.pred) in {
            ("take", "leave"), ("eat_up", "drink")}
        if (prop.link != "but" and not (state.brief or state.must_join or pair)
                and state.rng.random() >= compose.style(state).join):
            return ""
        if key == "join_contrast" and prop.pred in self.devices.get("contrast", {}):
            return key                     # said short, so no word repeats
        # would a word repeat? Trial-render on a copy of the state, so the
        # pronouns and the dropped subject are the ones the text will get
        mode = self._subject_mode(template, subject_role, same_subject, key, link=prop.link)
        trial = self._fill(template, prop, state.copy(), subject_role,
                           subject=mode, joined=key != "join_because")
        pronouns = self._memo.get("pronouns")
        if pronouns is None:
            pronouns = self._memo["pronouns"] = frozenset(
                form for table in self.pronouns.values() for form in table.values())
        return "" if _repeats(previous, trial, pronouns | state.light, self.nouns_said) else key

    @staticmethod
    def _gapped(prop: Prop, template: str, same_subject: bool, state: _State) -> str:
        """The same person does the same again, nothing between: the verb
        is said once — «мав два яблука й вісім слив», not «… й мав вісім
        слив»."""
        if prop.link or not same_subject or state.last_pred != prop.pred:
            return template
        return re.sub(r"\{V:[^}]*\}\s*", "", template)

    def _coordinated(self, sentence: str) -> bool:
        """A sentence that says «and» already: one more makes a list,
        «obeyed and washed his hands and ate», «was hungry and thirsty and
        ate», not a story (retrospective 2 G). The words are those of the
        language's `join_and`."""
        if not sentence or "join_and" not in self.templates:
            return False
        words = self._memo.get("conjunctions")
        if words is None:
            joins = self.templates["join_and"]
            words = {w for t in ([joins] if isinstance(joins, str) else joins)
                     for w in re.findall(r"\w+", t.replace("{s}", ""))}
            # A verb form may already include the euphonic variant («й»).
            variants = self.naming.get("variants", {})
            self._memo["conjunctions"] = words = words | {w for w, v in variants.items() if v in words}
        return any(w in words for w in re.findall(r"\w+", SLOT.sub(" ", sentence)))

    @staticmethod
    def _joinable(previous: str, joins: list[str], state: _State, extra: int = 0) -> bool:
        """Room for one more clause: not after direct speech, not too long
        for the text's rhythm (`compose.Style`), not after a relative
        clause — «had an apple that Mary wanted and was nearby» gives the
        next clause the wrong subject — nor after an explanation: «It was
        an exaggeration: he was just very hungry» would take «and washed
        his hands» into what it explains. Nor after a cause or a concession
        told after its effect: «не міг дістати її, хоч дуже хотів її й
        засмутився» would take the sadness into the concession."""
        rhythm = compose.style(state)
        return (bool(previous) and not _speech(previous)
                and not {"join_rel", "join_because", "join_though"} & set(joins)
                and ": " not in previous and (
            len(joins) + 1 < rhythm.clauses and len(previous.split()) < rhythm.words + extra))

    def _relative(self, prop: Prop, state: _State, previous: str,
                  joins: list[str], key: str = "") -> str:
        """A `rel_<pred>` template if the clause can describe the noun the
        previous sentence ends with: «У Ганни був м'яч, який дуже хотіла
        Марічка». Only right after the noun, or «який» would cling to the
        wrong word. `key` — the template the clause is told by, if not
        its predicate's own: `want_thing_read`."""
        key = key or prop.pred
        if prop.link or f"rel_{key}" not in self.templates:
            return ""
        if not self._joinable(previous, joins, state) or state.detail_line == state.line:
            return ""
        template = self.pick(f"rel_{key}", state)
        if _repeats(previous, SLOT.sub("", template)):   # not «дуже хотів …, яку дуже хотіла»
            found = self.templates[f"rel_{key}"]
            variants = [found] if isinstance(found, str) else found
            template = next((v for v in variants if not _repeats(previous, SLOT.sub("", v))), "")
            if not template:
                return ""
        role = next((name for name, case, _ in _slots(template)
                     if case.startswith("rel")), "")
        entity = prop.args.get(role)
        if entity is None or entity.concept is Concept.PERSON:
            return ""
        last = previous.rstrip(".").split()[-1]
        forms = {v for k, v in self.word(entity).items() if isinstance(v, str)}
        if last not in forms or state.rng.random() >= compose.style(state).join:
            return ""
        return template

    def _purposed(self, prop: Prop, state: _State) -> str:
        """The template key a want is told by: now and then with what the
        thing is for, where that is plain (`core/details.py`) — «Ірина
        дуже хотіла почитати книжку». As often as its variants are among
        all of them, so the plain want stays the more common. Once a
        thing: a second want of it stays plain, not «Людмила дуже хотіла
        з'їсти яблуко. Уляна дуже хотіла з'їсти яблуко». Not when the
        verb is left out for having just been said («… й дуже
        почитати»), and not in a dictionary record."""
        thing = prop.args.get("patient")
        use = use_of(thing) if state.rich else ""
        key = f"{prop.pred}_{use}"
        if (not use or key not in self.templates or state.last_pred == prop.pred
                or thing.key in state.purposed):
            return prop.pred
        plain = len(_listed(self.templates[prop.pred]))
        purposed = len(_listed(self.templates[key]))
        if state.draw("purposed", prop.pred).random() < purposed / (plain + purposed):
            state.purposed |= {thing.key}
            return key
        return prop.pred

    def _detail(self, prop: Prop, template: str, text: str, subject_role: str,
                state: _State, joined_to: str) -> str:
        """The clause with what the scene knows of the thing it ends with,
        said beside it (`core/details.py`): «Я знайшла чашку, яку так
        довго шукала». Only where nothing else could be meant: right after
        the thing's own word, not a pronoun or a counted phrase; about
        the clause's subject, or «я», «ти» where the words say who; once a
        text, and nothing joins the sentence after it. The questions never
        ask it: `told` keeps the clause without it."""
        if prop.tense not in ("past", "plup") or not template.rstrip().endswith("}"):
            return text
        name, case, mod = _slots(template)[-1]
        thing = prop.args.get(name)
        if (thing is None or prop.count or mod in (*COUNTED, "pron", "cap")
                or case in SPOTS or case in ("pl", "genpl") or case.startswith(("rel", "cl"))):
            return text
        found = [d for d in state.details if d.thing.key == thing.key
                 and (d.since < prop.moment if d.strict else d.since <= prop.moment)
                 # not «з'їла грушу, яку так хотіла з'їсти»
                 and not (d.use and prop.pred.removeprefix("told_").startswith(d.use))
                 and f"detail_{d.key}" in self.templates]
        if not found:
            return text
        # what «я» or «ти» wanted says more than what the one who acts
        # did: «Дмитро дав мені огірок, який я так хотіла з'їсти» tells why
        # she is glad, «…, який так хотів з'їсти» (he) does not
        subject = prop.args.get(subject_role)
        found.sort(key=lambda d: not (state.persons.get(d.who.key) in ("1", "2")
                                      and (subject is None or d.who.key != subject.key)))
        # the thing's own word ends the clause: «…чашку», not «…її», «…там»
        forms = {v for v in self.word(thing).values() if isinstance(v, str)}
        if not any(text == f or text.endswith(" " + f) for f in forms):
            return text
        # «a book that…» — a detail needs the thing known: «the book that…»
        if self.determiner.get("first") and thing.key not in state.mentions:
            return text
        sentence = f"{joined_to} {text}".strip()
        pronouns = self._memo.get("pronouns")
        if pronouns is None:
            pronouns = self._memo["pronouns"] = frozenset(
                form for table in self.pronouns.values() for form in table.values())
        for detail in found:
            key = f"detail_{detail.key}"
            verb = next(iter(VERB_IN.findall(" ".join(_listed(self.templates[key])))), "")
            mode = self._detail_who(detail, prop, subject_role, state, verb)
            if mode is None:
                continue
            said = Prop("detail", {"agent": detail.who, "patient": detail.thing})
            for variant in _listed(self.templates[key]):
                clause = self._fill(variant, said, state.copy(), "agent", subject=mode)
                if (_repeats(sentence, clause, pronouns | state.light, self.nouns_said)
                        or len(f"{sentence} {clause}".split()) > DETAILED):
                    continue
                if state.draw("detail", key).random() >= DETAIL_RATE:
                    return text
                state.detailed, state.detail_line = detail, state.line
                return text + self.pick("join_rel", state).format(s=clause)
        return text

    def _detail_who(self, detail: Detail, prop: Prop, subject_role: str, state: _State,
                    verb: str) -> str | None:
        """How a detail says who searched or wanted, or None if it cannot
        say it so that only one person is meant. The clause's subject:
        left out where the language drops it («…, яку так довго шукала»),
        a pronoun where it does not ("…that she had spent so long looking
        for") — and no one else in the clause who could be taken for it:
        not one of the same gender, and no one at all where the verb does
        not show the gender («…que tanto quería»). Else «я» or «ти», said
        or shown by the verb («której tak bardzo chciałam»)."""
        who = detail.who
        subject = prop.args.get(subject_role)
        person = state.persons.get(who.key, "")
        if subject is not None and subject.key == who.key:
            others = [e for e in prop.args.values()
                      if e.concept is Concept.PERSON and e.key != who.key]
            shown = not self.prodrop or isinstance(self.verbs.get(verb, {}).get("past"), dict)
            if any(self.gender(e) == self.gender(who) for e in others) or (others and not shown):
                return None
            return "elide" if self.prodrop else "pronoun"
        if person in ("1", "2"):
            if self.persons.get(person, {}).get("nom"):
                return ""                  # «яку я так хотіла», "that I really wanted"
            if f"past{person}" in self.verbs.get(verb, {}):
                return "elide"             # «którą tak bardzo chciałam»
        return None

    def _comma_link(self, link: str) -> bool:
        """Whether a link sets itself off with a comma: «maintenant, elle
        savait». Where the subject is always said, such a clause does not
        join with «and» and drop it («et maintenant, savait»)."""
        found = self.templates.get(f"link_{link}", "")
        return any("," in t.split("{s}")[0] for t in ([found] if isinstance(found, str) else found))

    def _inverts(self, link: str) -> bool:
        """Whether a link puts the verb before the subject: «jetzt ⇄{s}»
        joined with «und» keeps its subject, «und jetzt wusste er»."""
        # only a link «and» keeps (KEPT): «and» says the others by itself
        found = self.templates.get(f"link_{link}", "") if link in KEPT else ""
        return any(INVERT in t for t in ([found] if isinstance(found, str) else found))

    def _subject_mode(self, template: str, subject_role: str, same_subject: bool,
                      joiner: str = "", alone: bool = False,
                      after_when: bool = False, link: str = "") -> str:
        """How the subject of a clause is spoken, if not by the usual rules.

        `elide` — left out in every language: «Anna left and went away».
        `pronoun` — after «коли» the main clause points back: «вона».
        `name` — the «коли» clause names whom it is about.
        `drop` — a joined clause about the same person drops the subject
        where the language allows it.
        """
        if alone:
            return "name"
        if not (same_subject and _leads(template, subject_role)):
            return ""
        if after_when:
            return "pronoun" if self.when_pronoun else "elide"
        if joiner == "join_and":
            return "pronoun" if self._inverts(link) else "elide"
        if not joiner:
            return ""
        # within one sentence the subject carries over: «…, but she did
        # not find it» even with another «she» in the story
        return "drop" if self.prodrop else "pronoun"

    def brief_event(self, prop: Prop, following: Prop) -> bool:
        """Whether a brief event may become «Коли …, …» for the next clause.

        «Після цього Ганна повернулась. Ганна думала, що…» says one thing
        in two flat sentences; «Коли Ганна повернулася, вона думала…» says
        it once. Only for a short event followed by a plain clause about
        the same person (`compose.reordered` draws whether it is).
        """
        if not (prop.action and prop.link in TEMPORAL and not following.link
                and "when" in self.templates):
            return False
        template = self.template_for(prop.pred, rel=prop.rel)
        if len(template.split()) > BRIEF or _speech(template):
            return False
        return self.same_subject(prop, following)

    def subject_of(self, prop: Prop) -> Entity | None:
        """Whom a proposition is about, as its first template says."""
        return prop.args.get(_subject_role(self.template_for(prop.pred, rel=prop.rel)))

    def same_subject(self, prop: Prop, other: Prop) -> bool:
        """Whether two propositions are about the same person."""
        subject, theirs = self.subject_of(prop), self.subject_of(other)
        return bool(subject and theirs and subject.key == theirs.key)

    def _standalone(self, prop: Prop, clause: str, state: _State) -> str:
        """A sentence on its own: the connector becomes its beginning.

        A state that follows an action takes its own connectives where the
        language has them: «Тепер м'яч був у Данила», not «Після цього».
        """
        if not (link := prop.link):
            return clause
        key = f"link_{link}"
        if not prop.action and f"{key}_state" in self.templates:
            key += "_state"
        # «Оля потім повернулася», where the language says it so
        if state.composed and (moved := compose.after_subject(
                self, key.removeprefix("link_"), clause, state)):
            return moved
        return (self.pick(key, state, conceded=state.conceded, clause=clause) or "{s}").format(s=clause)

    def _fill(self, template: str, prop: Prop, state: _State | None,
              subject_role: str = "", rendered: dict | None = None,
              allow_drop: bool = True, subject: str = "", joined: bool = False,
              fresh: frozenset[str] = frozenset(), asked: bool = False) -> str:
        """Slots → words. `subject` overrides the usual subject rules
        (see `_subject_mode`); `allow_drop=False` always names it.
        `joined` — the clause continues a sentence, where an `opt` slot is
        left out if the sentence has just pointed to it: «шукала його там,
        але не знайшла». `fresh` — with no state, the keys said as at their
        first mention: an answer tells an event as the text told it, "John
        did not give any bread to Sophia", not "the bread". `asked` — a
        question or an answer about the text, where an event told in the
        past is said in the language's `ask.tense`, if its verb has that
        form: «Pourquoi est-ce qu'André a caché la poire ?» after «André
        cacha la poire»."""
        force_drop = subject == "drop"
        cliticized: set[str] = set()
        if state is not None:
            state.said_subject = ""
        tense = prop.tense
        if asked and tense == "past" and self.ask.get("tense"):
            tense = self.ask["tense"]

        def slot(match: re.Match) -> str:
            name, second, third = match.group(1), match.group(2), match.group(3)
            if name == "V":
                agree_with = prop.args.get(third) if third else None
                gender = self.gender(agree_with) if agree_with else "m"
                counted = (prop.count > 1 and agree_with is not None
                           and agree_with.concept is not Concept.PERSON)
                person = (state.persons.get(agree_with.key, "")
                          if state is not None and agree_with is not None else "")
                said = self.verb(second, gender, tense,
                                 self.count_form(prop.count) if counted else "", person)
                return self._marked_verb(said) if self.v2 and said else said
            if name == "A":                        # agrees in gender: «Cuántas»
                if third not in prop.args:
                    # several people as one, `group0`, `group1`…: «wyszli»
                    # with a man among them, «wyszły» if all are women
                    group = [e for role, e in prop.args.items()
                             if role.startswith(third) and role[len(third):].isdigit()]
                    if group:
                        male = any(self.gender(e) == "m" for e in group)
                        return self.agree[second]["m" if male else "f"]
                    return self.agree[second]["any"]   # asked who: «Who gave half of their…»
                return self.agree[second][self.gender(prop.args[third])]
            entity = prop.args.get(name)
            if entity is None:
                return match.group(0)
            if entity.concept is Concept.GAME:     # «грати в м'яч», "play ball"
                return self.games[entity.object][second]
            if entity.concept is Concept.SKILL:    # «навчила його читати»
                return self.skills[entity.object][second or "inf"]
            if entity.concept is Concept.NAME:     # «дала котові ім'я Вусик», «Вусику!»
                return self.pet_names[entity.object][second or "nom"]
            if entity.concept is Concept.ORG:      # «прийшла в «Соняшник»», «у «Соняшнику»»
                return self.org_names[entity.object][second or "nom"]
            if third == "pron":                    # «як у нього справи»: whoever it is,
                person = state.persons.get(entity.key) if state is not None else None
                if person in ("1", "2"):           # but the one who speaks says "my"
                    return self.personal(person, entity, second or "nom")
                return self.pronoun(entity, second or "nom")
            if third in COUNTED:                   # «дві груші», «груш»
                if third == "kind":
                    return self.word(entity).get(second) or self.word(entity)["nom"]
                if third == "adj":                 # «червоний»: one of two balls
                    if not entity.trait:           # the scene drew none: left
                        return match.group(0)      # unfilled, for validate
                    if rendered is not None:
                        rendered[entity.key] = entity
                    return self.adjective(entity.trait, self.gender(entity), second or "nom")
                return self.counted_phrase(entity, second or "nom",
                                           2 if third == "pair" else prop.count,
                                           more=third == "more")
            known = (entity.key not in fresh if state is None
                     else entity.key in state.mentions)
            if rendered is not None:
                rendered[entity.key] = entity      # in the text, so mentioned
            person = state.persons.get(entity.key) if state is not None else None
            if person:                             # the one who speaks: «я», «мені»
                if name == subject_role and subject in ("elide", "drop"):
                    return ""                      # «…, але не знайшов його»
                return self.personal(person, entity, second or "nom")
            if second in SPOTS:                    # «під ліжком», "on the shelf"
                return self.spot_phrase(entity, second, prop.rel, known)
            case = second or "nom"
            if case.startswith("rel"):             # «який», «яку», «яке»
                return self.pronoun(entity, case)
            # a clitic slot stands before the verb: «la escondió», «se la
            # dio»; it takes the pronoun, and the role's own slot falls
            # silent. Not pronominalized, it says its `none` form: «le dio»
            if case.startswith("cl"):
                chosen = state and self._pronoun_slot(template, prop, state, subject_role)
                if state is None or name != chosen:
                    return self.pronouns[case].get("none", "")
                cliticized.add(name)
                form = self.pronoun(entity, case)
                state.pronoun_at[entity.key] = state.line
                state.clause_forms[form] = entity.key
                return form
            if name in cliticized:
                return ""
            if state is not None and name == subject_role and subject:
                if subject == "elide":
                    return ""
                if subject == "pronoun":
                    state.clause_forms[self.pronoun(entity, "subj")] = entity.key
                    return self.pronoun(entity, "subj")
                if subject == "name":
                    return self.noun(entity, case, self._needs_pointer(entity, prop),
                                     entity.key in state.mentions)
            if state is not None and name != subject_role:
                seen = state.mentions.get(entity.key)
                just_said = seen is not None and seen.sentence == state.sentence
                if joined and third == "opt" and just_said and self._said_as(
                        entity, case, state.last_clause):
                    return ""
                # a place named in the sentence just before: «там»
                if just_said and (there := self.word(entity).get("there")):
                    return there
            # `full` — where a pronoun would land in the wrong place
            # («другом його» instead of «його другом»)
            if state is not None and third != "full" and not state.renamed(entity):
                chosen = self._pronoun_slot(template, prop, state, subject_role)
                # a sentence's subject cannot also be its object, so the
                # pronoun is not ambiguous: «Іван не міг його бачити»
                rivals = self._rivals(entity, case, prop, state, subject_role, name,
                                      template)
                if name == subject_role and state.subject_key == entity.key:
                    if not self.prodrop:
                        if not rivals:
                            state.clause_forms[self.pronoun(entity, "subj")] = entity.key
                        return (self.noun(entity, case,
                                          self._needs_pointer(entity, prop),
                                          entity.key in state.mentions)
                                if rivals else self.pronoun(entity, "subj"))
                    # a trait fits things too: «Andrzej miał chleb. Nie był
                    # dobry.» is the bread, so with a rival the name stays
                    if allow_drop and (force_drop or state.can_drop(entity)
                                       and not (prop.pred in TRAITS and rivals)):
                        state.pending_drop = True
                        return ""
                    if allow_drop and not rivals and self.subject_pronouns:
                        # «Вона сказала Іванові»
                        state.clause_forms[self.pronoun(entity, "subj")] = entity.key
                        return self.pronoun(entity, "subj")
                    return self.noun(entity, case,
                                     self._needs_pointer(entity, prop),
                                     entity.key in state.mentions)
                if self.object_pronouns and name == chosen:
                    form = self.pronoun(entity, case)
                    state.pronoun_at[entity.key] = state.line
                    state.clause_forms[form] = entity.key
                    return form
            return self.noun(entity, case,
                             self._needs_pointer(entity, prop), known, negative=third == "not",
                             fresh=third == "new")

        marked_subject = False

        def opening(match: re.Match) -> str:
            nonlocal marked_subject
            if match.group(3) != "cap":
                said = slot(match)
            else:
                said = capitalized(slot(SLOT.match(match.group(0).replace(":cap}", ":full}"))))
            # the subject said first, for a time word after it (`compose.after_subject`)
            if state is not None and not match.start() and match.group(1) == subject_role:
                state.said_subject = said
            # the clause's subject, for the verb to go before it (`_ordered`)
            if (self.v2 and said and not marked_subject and match.group(2) == "nom"
                    and match.group(1) == (subject_role or match.group(1))):
                marked_subject = True
                return SUBJECT_MARK[0] + said + SUBJECT_MARK[1]
            return said

        text = template if "{" not in template else SLOT.sub(opening, template)
        text = " ".join(text.split())
        text = text if " " not in text else SPACE_BEFORE_MARK.sub("", text)
        if self.v2 and FINITE[0] in text:
            return CLAUSE[0] + text + CLAUSE[1]
        return text

    @staticmethod
    def _marked_verb(form: str) -> str:
        """A verb form with its finite part marked, and what follows «~»
        as its tail: "hatte ~versteckt", "hob ~+auf" (`_ordered`)."""
        finite, _, tail = form.partition("~")
        # what follows «^» stays where the verb was: «setzte ^sich» says
        # «…, weil sie sich auf den Stuhl setzte»
        finite, _, stays = finite.partition("^")
        marked = FINITE[0] + finite.strip() + FINITE[1] + (" " + stays.strip() if stays.strip() else "")
        return marked + (TAIL[0] + tail.strip() + TAIL[1] if tail.strip() else "")

    def _ordered(self, text: str) -> str:
        """Verb-second order: in every clause, innermost first, the verb's
        tail goes to the clause's end ("hob den Ball auf"); after INVERT
        the finite verb goes before the subject ("Dann hob er…", "Hat er…?"),
        after FINAL to the very end, a particle glued to it ("…, weil er
        den Ball aufhob"). Then the marks go."""
        if ORDER_MARK.search(text):
            while True:
                done = INNER_CLAUSE.sub(self._clause_ordered, text)
                if done == text:
                    break
                text = done
            text = text.translate(REMOVE_MARKS)
        # a form said outside a verb slot keeps its words in place
        if "~" in text:
            text = re.sub(r" ?~\+?", " ", text)
        return SPACE_BEFORE_MARK.sub("", text).replace("  ", " ")

    def _clause_ordered(self, match: re.Match) -> str:
        """One clause of a template. A template with two verbs («rief an
        und versprach…») is two clauses, cut at the word of grammar
        `clause_breaks` or the mark before the second verb; the
        connective's order is the first one's."""
        how, body = match.group(1), match.group(2)
        # the clause opens its sentence: the verb put first takes the capital
        before = match.string[:match.start()].translate(REMOVE_MARKS).rstrip()
        first = not before or before[-1] in ".!?\n«„“\"" or before.endswith(("> ", "< "))
        verbs = [m.start() for m in re.finditer(FINITE[0], body)]
        cuts = []
        breaks = self._memo.get("clause_breaks")
        if breaks is None:
            words = "|".join(map(re.escape, self.templates.get("clause_breaks", ())))
            breaks = self._memo["clause_breaks"] = re.compile(
                rf"\s*[,;:«»„“\"(—–]|\s+(?:{words})\s" if words else r"\s*[,;:«»„“\"(—–]")
        for before, after in zip(verbs, verbs[1:]):
            found = [m.start() for m in breaks.finditer(body, before, after)]
            if found:
                cuts.append(found[-1])
        if not cuts:
            return self._one_clause(how, body, first)
        parts = [body[a:b] for a, b in zip([0, *cuts], [*cuts, len(body)])]
        # «…, weil er spät kam und Anna nicht anrief»: every part goes last
        return "".join(self._one_clause(how if i == 0 or how == FINAL else "", part,
                                        first and i == 0)
                       for i, part in enumerate(parts))

    def _one_clause(self, how: str, body: str, first: bool = True) -> str:
        lead = body[:len(body) - len(body.lstrip())]
        tail = ""
        if found := re.search(f"{TAIL[0]}([^{TAIL}]*){TAIL[1]}", body):
            tail = found.group(1)
            body = body[:found.start()] + body[found.end():]
        verb = re.search(f"{FINITE[0]}([^{FINITE}]*){FINITE[1]}", body)
        finite = verb.group(1) if verb else ""
        subject = re.search(f"{SUBJECT_MARK[0]}([^{SUBJECT_MARK}]*){SUBJECT_MARK[1]}", body)
        if how == INVERT and verb and subject and subject.start() < verb.start():
            front = first and not body[:subject.start()].strip()
            said = subject.group(1)
            word, _, rest = said.partition(" ")
            if front and word[:1].isupper() and word.lower() in self._function_words():
                said = (word.lower() + " " + rest).strip()
            moved = capitalized(finite) if front and subject.group(1)[:1].isupper() else finite
            after = body[subject.end():verb.start()] + body[verb.end():]
            # «Danach schämte sich Marit»: a word of `before_noun_subject`
            # goes before a subject that is no pronoun
            lean = re.match(r"\s*(\S+)", after)
            if (lean and lean.group(1) in self.templates.get("before_noun_subject", ())
                    and said.split(" ")[0].lower() not in self._pronoun_words()):
                moved += " " + lean.group(1)
                after = after[lean.end():]
            body = (body[:subject.start()] + moved + " " + SUBJECT_MARK[0] + said + SUBJECT_MARK[1]
                    + after)
            verb = None
        elif how == INVERT and verb and body[:verb.start()].strip():
            # what stands before the verb is no subject of the template's
            # («aus dem Samen wuchs…», «es war Winter»): the verb still
            # comes second, after the connective — «Deshalb wuchs aus dem
            # Samen…», «Dann war es Winter»
            start = len(body) - len(body.lstrip())
            front = first and not body[:start].strip()
            word, _, rest = body[start:verb.start()].strip().partition(" ")
            if front and word[:1].isupper() and word.lower() in self._function_words():
                word = word.lower()
            moved = capitalized(finite) if front and word[:1].isupper() else finite
            body = (body[:start] + moved + " " + (word + " " + rest).strip() + " "
                    + body[verb.end():].lstrip())
            verb = None
        # where the clause ends: its first mark of a phrase after the verb
        start = verb.end() if verb else 0
        end = BOUNDARY.search(body, start)
        end = end.start() if end else len(body.rstrip())
        if how == FINAL and verb:
            words = tail[1:] + finite if tail.startswith("+") else " ".join(
                w for w in (tail, finite) if w)
            body = body[:end] + " " + words + body[end:]
            body = body[:verb.start()] + body[verb.end():]
        elif tail:
            body = body[:end] + " " + tail.lstrip("+") + body[end:]
        trail = " " if body.endswith(" ") else ""
        return lead + " ".join(body.split()) + trail

    def _pronoun_words(self) -> frozenset[str]:
        """Every form of a personal pronoun: «er», «sie», «ihm»."""
        found = self._memo.get("pronoun_words")
        if found is None:
            words = set()
            def walk(value):
                if isinstance(value, str):
                    words.update(w.lower() for w in value.split())
                elif isinstance(value, dict):
                    for v in value.values():
                        walk(v)
            walk(self.pronouns), walk(self.persons)
            found = self._memo["pronoun_words"] = frozenset(words)
        return found

    def _function_words(self) -> frozenset[str]:
        """Pronouns and articles: a word the sentence's capital goes from
        when the verb comes first ("Er hat" → "Hat er")."""
        found = self._memo.get("function_words")
        if found is None:
            words = set()
            def walk(value):
                if isinstance(value, str):
                    words.update(w.lower() for w in value.split())
                elif isinstance(value, dict):
                    for v in value.values():
                        walk(v)
            walk(self.pronouns), walk(self.determiner), walk(self.persons)
            found = self._memo["function_words"] = frozenset(words)
        return found

    def plural(self, n: int) -> str:
        """The CLDR plural category of a whole number: «1 рік», «2 роки»,
        «5 років», «21 рік»; Polish «1 rok», «22 lata», «21 lat»."""
        for rule in self.plural_rules:
            if _plural_matches(rule, n):
                return rule["category"]
        return "one" if n == 1 else "other"

    def fill(self, template: str, prop: Prop | None = None) -> str:
        """A template on its own, outside any story: its slots, then the
        euphony the whole text gets («два й три», "siete u ocho")."""
        return self._euphonic(self._fill(template, prop or Prop(""), state=None))

    def _euphonic(self, text: str) -> str:
        """Preposition alternation the language requires but templates lack.

        «був в Марічки» versus «був у Марічки»: between consonants
        Ukrainian and Polish take the full variant.
        """
        if self.v2:
            text = self._ordered(text)
        rules = self._memo.get("euphony")
        if rules is None:
            rules = self._memo["euphony"] = []
            for pattern, replacement in self.euphony:
                found = re.compile(pattern)
                rules.append((found, replacement, _guard(found)))
        for pattern, replacement, guard in rules:
            if guard:
                for clause in guard:
                    if len(clause) == 1:
                        if clause[0] not in text:
                            break
                    elif not any(map(text.__contains__, clause)):
                        break
                else:
                    text = pattern.sub(replacement, text)
            else:
                text = pattern.sub(replacement, text)
        return text

    # ---- questions ---------------------------------------------------------
    def template_for(self, pred: str, state: _State | None = None, rel: str = "",
                     previous: str = "") -> str:
        """The predicate's template; if there are several, pick one at random.

        Free word order gives the variants: «Ця річ була в Петра» and
        «В Петра була ця річ» say the same, but the text stops being
        identical in every scene. A relation may have a template of its
        own: Polish «włożyła do pudełka», but «położyła na półce».
        `previous` — the sentence before, or the one this clause may join.
        """
        if rel and f"{pred}_{rel}" in self.templates:
            pred = f"{pred}_{rel}"
        found = self.templates[pred]
        # what someone said may be reported in a story or a talk: «Джефф
        # попросив у неї книжку» for «…сказав їй: «Дай мені книжку»»
        if state is not None and state.composed and (said := self.compose.get("reported", {}).get(pred)):
            found = _listed(found) + _listed(said)
        if isinstance(found, str):
            return found
        if state is None:
            return found[0]
        # «Він дуже зрадів, але не дав… Леся дуже розсердилася»: not a word
        # of the sentence before again, where another variant says the
        # same. What someone says may: «wanted the plum. She said, “I want
        # the plum”». This goes before variety: «Він дуже здивувався. Він
        # засмутився» even if «засмутилася» was said about someone else.
        before = previous or state.last_clause
        plain = [t for t in found if not _repeats(before, self._fixed(t))] or found
        if state.echo:
            plain = [t for t in plain if self._echoed(t, state.echo)] or plain
        # nor what another predicate said in the same words: «Він засмутився»
        # for `feel_bad`, then again for `feel_disappointed`, two sentences on
        fresh = ([t for t in plain if t not in state.last_template.values()]
                 or [t for t in plain if t != state.last_template.get(pred)] or plain)
        # in two languages, a variant of the same place in each list: the
        # lists say the same things in the same order, and a clause joined as
        # «…, який дуже хотів Павло» draws as the sentence would
        chosen = (state.draw("variant", pred.removeprefix("rel_")).choice(found) if state.parallel
                  else state.rng.choice(fresh))
        state.last_template[pred] = chosen
        return chosen

    def _echoed(self, template: str, text: str) -> bool:
        """Whether `text` says every word the variant always says (`_fixed`),
        a word the same by its first `STEM` letters: «звільнили», but not
        «покарали: її звільнили» after «Марічку звільнили»."""
        said = {w.strip(PUNCT).lower()[:STEM] for w in text.split()}
        return all(w.strip(PUNCT).lower()[:STEM] in said
                   for w in self._fixed(template).split() if len(w.strip(PUNCT)) >= STEM)

    def _fixed(self, template: str) -> str:
        """The words a variant always says, whoever it is about: its own
        and its verbs' («bardzo się zdziwiła»), not what someone says."""
        memo = ("fixed", template)
        if memo not in self._memo:
            def verb(match: re.Match) -> str:
                forms = self.verbs.get(match.group(1), {}).get("past", "")
                return next(iter(forms.values()), "") if isinstance(forms, dict) else forms
            self._memo[memo] = SLOT.sub("", VERB_FORM.sub(verb, QUOTED.sub("", template)))
        return self._memo[memo]

    def _main_of(self, pred: str, relative: str) -> str:
        """The main-clause variant a relative one stands for: «який дуже
        хотіла Оля» — «Оля дуже хотіла …». Variants pair up by position.
        `pred` — the template key: `want_thing`, `want_thing_read`."""
        variants, main = self.templates[f"rel_{pred}"], self.templates[pred]
        if isinstance(main, str):
            return main
        return main[variants.index(relative)] if len(variants) == len(main) else main[0]

    def _told_as(self, prop: Prop, told: dict[int, str] | None) -> str:
        """The variant the text told this proposition with, so a question
        says what the text said: not «хто сказав: «Я хочу грушу»» after
        «попросив грушу». The first variant for what the text did not tell."""
        return (told or {}).get(id(prop)) or self.template_for(prop.pred, rel=prop.rel)

    def _clause(self, prop: Prop, told: dict[int, str] | None = None) -> str:
        """A sentence with no connector or pronouns — questions stand alone."""
        return self._fill(self._told_as(prop, told), prop, state=None, asked=True)

    def _bare(self, prop: Prop, told: dict[int, str] | None) -> str | None:
        """The clause without its subject, the verb in its base form, for
        «What did Anna do first: go to bed or thank Helen?»; None where
        the clause does not start with its subject or the verb has no base
        form."""
        template = self._told_as(prop, told)
        lead = SUBJECT.match(template)
        verb = re.search(VERB_SLOT, template)
        base = verb and self.verbs.get(verb.group(1), {}).get("base")
        if not (lead and base and verb.start() >= lead.end()):
            return None
        bare = template[lead.end():verb.start()] + base + self._joined_base(template[verb.end():])
        return self._fill(bare.strip(), prop, state=None, asked=True)

    def _joined_base(self, tail: str) -> str:
        """A verb joined to the asked one by «and» shares its «did»:
        «Why did Tom track down Anna and return the wallet?», not «and
        returned». A verb with no base form stays as it is."""
        def base(found: re.Match) -> str:
            form = self.verbs.get(found.group(1), {}).get("base")
            return f"and {form}" if form else found.group(0)
        return re.sub(r"\band " + VERB_SLOT, base, tail)

    def _lead(self, prop: Prop, told: dict[int, str] | None) -> Entity | None:
        """Who the clause starts with, if it starts with its subject."""
        lead = SUBJECT.match(self._told_as(prop, told))
        return prop.args.get(SLOT.match(lead.group(0)).group(1)) if lead else None

    def _asked(self, prop: Prop, told: dict[int, str] | None = None,
               yesno: bool = False) -> str:
        """The clause in question order, for a question that says `{ask}`.

        English moves the auxiliary the verb starts with before the
        subject, or else «did» with the verb's base form: «Why was Andrew
        afraid?», «Why didn't Andrew find it?» (`not` contracts the
        auxiliary), «Why were there more apples here?». Spanish puts the subject after the verb: «¿Cuándo
        le pidió Ana la taza a Pedro?»; Ukrainian too, whatever case the
        first word is in (`subject: any`: «Чи звуть кота Тигрик?»), and
        an infinitive of the verb stays after it (`after`: «Чи хоче
        Михайло пити?»). No `ask` order — the text's order.
        A `yesno` question with no question word before it is
        asked only where no clause of its own stands before the verb
        («Is when it is cold, water…» is no question): "" otherwise.
        """
        template = self._told_as(prop, told)
        auxiliaries = "|".join(self.ask.get("auxiliaries", []))
        verb = re.search(VERB_SLOT + (rf"|\b(?:{auxiliaries})\b" if auxiliaries else ""),
                         template)                     # or a literal «there were»
        order = self.ask.get("order")
        if not (order and verb):
            return "" if yesno and order else self._clause(prop, told)
        head, tail = template[:verb.start()], template[verb.end():]
        if yesno and "," in head:
            return ""
        if order == "verb":                     # «volvió Andrés»
            subject = (FIRST_SLOT if self.ask.get("subject") == "any" else SUBJECT).match(head)
            if subject:
                said, after = verb.group(0), ""
                if self.ask.get("after"):
                    words = self._fill(said, prop, state=None, asked=True).split(" ")
                    if len(words) > 1 and re.fullmatch(self.ask["after"], words[-1]):
                        said, after = " ".join(words[:-1]), " " + words[-1]
                template = f"{head[subject.end():]}{said} {subject.group(0)}{after}{tail}"
            return self._fill(template, prop, state=None, asked=True)
        said = self._fill(verb.group(0), prop, state=None, asked=True)      # «hid», «could not see»
        first, _, rest = said.partition(" ")
        # «had» alone is a verb of its own, not «had found»: «did Tom have»
        if first not in self.ask["auxiliaries"] or (
                first in self.ask.get("own", ()) and not rest and verb.group(1)):
            first, rest = self.ask["do"][prop.tense], self.verbs[verb.group(1)]["base"]
            tail = self._joined_base(tail)
        contracted = self.ask.get("not", {}).get(first)
        if contracted and rest.startswith("not "):              # «Why didn't Anna give…»
            first, rest = contracted, rest[len("not "):]
        return self._fill(f"{first} {head}{rest}{tail}", prop, state=None, asked=True)

    def _direct(self, prop: Prop, told: dict[int, str] | None, salt: str = "",
                always: bool = False) -> str:
        """Half the yes-no questions ask the clause itself, not «is it true
        that» about it: «Did Anna give Tom a pear?», «Czy Anna dała
        Tomkowi gruszkę?» (`yesno_direct`). Which half is the question's
        own (its predicate, people and things), the same in every
        language; `salt`, the scene, draws it apart for one fact in many
        scenes, `always` asks every one. A negative clause keeps the frame — «Can't Julia read? —
        Yes.» answers either way — and so do two clauses in one: «Чи коли
        холодно, вода…» (`ask.keep_frame`). "" where the question keeps it."""
        frame = self.questions.get("yesno_direct")
        if not frame or not (always or direct(salt, *_about(prop))):
            return ""
        clause = self._clause(prop, told)
        if re.search(self.ask["keep_frame"], clause):
            return ""
        if "{ask}" in frame:
            asked = self._asked(prop, told, yesno=True)
            return opened(frame.format(ask=asked)) if asked else ""
        return opened(frame.format(clause=clause))

    def _framed(self, key: str, prop: Prop, told: dict[int, str] | None, salt: str = "") -> str:
        return self._frame(self._form(key, prop, salt), prop, told)

    def _frame(self, frame: str, prop: Prop, told: dict[int, str] | None) -> str:
        """A question around a clause: `{clause}` as the text said it,
        `{ask}` in question order."""
        if "{ask}" in frame:
            return capitalized(frame.format(ask=self._asked(prop, told)))
        # a clause that ends in a quoted «?» or «!» takes no stop after it:
        # «Бабуся спитала: «За що ти вдячний?» Чому?»
        return QUOTED_STOP.sub(r"\1", capitalized(frame.format(clause=self._clause(prop, told))))

    def _form(self, key: str, about: Prop, salt: str = "") -> str:
        """A question's wording: the grammar's one, or of its variants
        the one drawn by the question's key and what it asks about. A
        question gets the same default wording within a scene, and the
        records ask it in every wording the grammar has («Де книжка?»,
        «Скажи, де книжка.», «А де зараз книжка?»). Drawn by what the
        question says, not by the step that made it: «Чому кіт нявкав?»
        of a hungry cat and of one that wants out is one question, so its
        wording cannot tell the reader which story it is (`nsm.guess`)."""
        found = self.questions[key]
        if isinstance(found, str):
            return found
        said = "|".join([key, *_about(about), str(about.count), about.rel])
        if salt:
            # The same proposition can recur in hundreds of stories. Its
            # truth must not become associated with a particular frame.
            return random.Random(f"frame:{said}:{salt}").choice(found)
        return found[zlib.crc32(said.encode("utf-8")) % len(found)]

    def question_pairs(self, questions: list[Question], told: dict[int, str],
                       salt: str, fresh: dict[int, frozenset[str]]) -> list[tuple[str, str]]:
        """Avoid asking 'Can you say ...' twice in a row. Ask the second
        question in full, with its own word order: 'Where is the cup?'
        after 'Can you say who ...?', never 'Where the cup is?'."""
        openings = tuple(p + " " for p in self.ask.get("openings", ()))
        full = (Ask.WHO, Ask.WHY, Ask.WHERE, Ask.WHAT, Ask.FEEL, Ask.HOW_MANY)
        pairs = []
        for q in questions:
            asked, answer = self.question(q, told, salt, fresh)
            if (pairs and not q.bare and q.kind in full
                    and any(asked.startswith(p) and pairs[-1][0].startswith(p) for p in openings)):
                asked, _ = self.first_wordings().question(q, told, salt, fresh)
            pairs.append((asked, answer))
        return pairs

    def question(self, q: Question, told: dict[int, str] | None = None,
                 salt: str = "", fresh: dict[int, frozenset[str]] | None = None
                 ) -> tuple[str, str]:
        """A question and its answer as a text asks them, euphony and all:
        «Чи правда, що, коли тепло, лід і сніг тануть?» — «Так.» `salt`
        draws a yes-no question direct or framed (`_direct`). `fresh` —
        by a told proposition's id, what the text named first in it: an
        answer that tells that event again names it so, unless the
        question has named it already."""
        return tuple(map(self._euphonic, self._question(q, told, salt, fresh or {})))

    @staticmethod
    def _first(fresh: dict[int, frozenset[str]], told: Prop, asked: Prop) -> frozenset[str]:
        """What the text named first in `told` and the question `asked`
        does not name: "Why does Claire feel angry? — Because Andrew did
        not give a cucumber to Claire"."""
        return fresh.get(id(told), frozenset()) - {e.key for e in asked.args.values()}

    def bare(self, what: str, q: Question) -> str:
        """A follow-up asked bare (`Question.bare`): «Чому?» or «А чому?»,
        «А потім?», «А коли?» — the wording drawn by what it asks of, so
        the same question is worded the same way every time."""
        found = self.questions[f"{what}_bare"]
        if isinstance(found, str):
            return found
        return found[zlib.crc32("|".join(_about(q.about)).encode("utf-8")) % len(found)]

    def _other_one(self, q: Question) -> bool:
        """Whether «А друга?» asks this follow-up, else its usual wording
        does: half and half, drawn by what it asks of."""
        return zlib.crc32(f"where_other:{q.about!r}".encode("utf-8")) % 2 == 0

    def bare_lines(self) -> tuple[set[str], re.Pattern]:
        """Every bare follow-up a record may ask, as its line: the fixed
        ones («Чому?», «А друга?»), and a pattern for «А книжка?» and «А в
        Остапа?»."""
        listed = lambda found: [found] if isinstance(found, str) else list(found)
        fixed = {f"> {v}" for what in ("why", "next", "when") for v in listed(self.questions[f"{what}_bare"])}
        other = self.questions.get("where_other", [])
        fixed |= {f"> {v}" for v in (listed(other) if not isinstance(other, dict) else other.values())}
        found = listed(self.questions["where_bare"]) + listed(self.questions.get("how_many_bare", []))
        where = re.compile("(?:" + "|".join("> " + re.sub(r"\\\{[^}]*\\\}", ".+", re.escape(t)) for t in found) + ")")
        return fixed, where

    def yesno_forms(self, prop: Prop) -> set[str]:
        """Every way a yes-no question about `prop` is asked: framed, and
        direct where the language asks it so («Чи взимку тепло?»)."""
        frames = self.questions["yesno"]
        variants = [frames] if isinstance(frames, str) else frames
        texts = [self._frame(frame, prop, None) for frame in variants]
        texts.append(self._direct(prop, None, always=True))
        return {self._euphonic(text) for text in texts if text}

    def _question(self, q: Question, told: dict[int, str] | None = None,
                  salt: str = "", fresh: dict[int, frozenset[str]] | None = None
                  ) -> tuple[str, str]:
        fresh = fresh or {}
        if q.kind is Ask.WHY:
            # a cause the opening told, before what it is the cause of, in
            # the pluperfect where the verb has one: «Because Julia had
            # promised to help Daniel move»
            cause = (replace(q.cause, tense="plup") if q.about.action and not q.cause.action
                     else q.cause)
            clause = self._fill(self._told_as(q.cause, told), cause, state=None, asked=True,
                                fresh=self._first(fresh, q.cause, q.about))
            because = self.answers["because"].format(clause=clause)
            # «Бо Назар покликав пса: «Сірку!».» — the quote's «!» ends it
            because = QUOTED_STOP.sub(r"\1", because)
            if q.bare and q.about.pred.startswith("feel_") and q.about.tense != "pres":
                return self.bare("why", q), because     # «Чому?» after «Як почувається Тарас?»
            if q.about.tense == "pres" and q.about.pred.startswith("feel_"):
                # a talk says how one is, not that one became glad: «Чому
                # Данило почувається добре?»
                if q.bare:             # right after «Як почувається Данило?»: «Чому?»
                    return self.bare("why", q), because
                who = self.noun(q.about.arg("experiencer"), "nom")
                how = self._feeling(q).rstrip(".").lower()
                return self.questions["why_feel"].format(who=who, how=how), because
            if f"why_{q.about.pred}" in self.questions:
                # a question of its own: «Чому Віктор спершу поговорив з
                # Михайлом?», not the words the text quoted
                return (capitalized(self._fill(self.questions[f"why_{q.about.pred}"], q.about,
                                               state=None, asked=True)), because)
            return self._framed("why", q.about, told), because
        if q.kind is Ask.WHERE:
            theme = q.about.arg("theme")
            # `cl` — the thing as a clitic, for «La tiene Andrés»
            # a garment its holder put on: "Jacob is wearing it", where the language says so
            at = "at_worn" if q.other is not None and "at_worn" in self.answers else "at"
            answer = (" ".join(self.spot_phrase(place, "at", rel) for rel, place in q.chain)
                      if q.chain else self.answers[at].format(
                          holder=self.noun(q.entity, self.answers["at_case"]),
                          cl=self.pronoun(theme, "cl")))
            # «А книжка?» after «Де квітка?», or the user correcting it: «Ні, я про книжку.»
            asked = "where_bare" if q.bare else "where"
            if q.bare and q.alike and "where_other" in self.questions and self._other_one(q):
                # the other of two things of one kind: «А друга?», by the thing's gender
                other = self.questions["where_other"]
                gender = self.objects[theme.object]["gender"]
                return capitalized(other if isinstance(other, str) else other[gender]), capitalized(answer) + "."
            return (capitalized(self._form(asked, q.about).format(theme=self.noun(theme, "nom"),
                                                                  theme_obj=self.noun(theme, "obj"))),
                    capitalized(answer) + ".")
        if q.kind is Ask.HOW_MANY:              # «в Олі», or «у коробці»
            key = "how_many_at" if "place" in q.about.args else "how_many"
            # of the second person, right after the first: «А в Остапа?», «Ні, я про Остапа.»
            key = "how_many_bare" if q.bare and "how_many_bare" in self.questions else key
            # The quantity is the answer. It must not choose the wording,
            # even between "And Peter?" and "No, I meant Peter."
            template = self._form(key, replace(q.about, count=0))
            # the answer in the case the question's verb takes: «Ile śliwek
            # ma Anna? — Jedną śliwkę.», but «Скільки груш у Ганни? — Одна»
            case = self.answers.get("count_case", "nom") if key == "how_many" else "nom"
            return (capitalized(self._fill(template, q.about, state=None, asked=True)),
                    capitalized(self.counted_phrase(q.about.arg("theme"), case,
                                                    q.about.count)) + ".")
        if q.kind is Ask.MORE:
            if q.entity is None:                   # equal: «Порівну.»
                answer = self.answers["same"]
            else:
                winner = replace(q.about, args={**q.about.args, "holder": q.entity})
                answer = capitalized(self._fill(self.answers["more"], winner, state=None, asked=True)) + "."
            return self._fill(self.questions["more"], q.about, state=None, asked=True), answer
        if q.kind in (Ask.WHICH, Ask.COLOR):    # «Який м'яч в Олі? — Червоний.»
            question = self._fill(self.questions[q.kind.value], q.about, state=None, asked=True)
            if not q.about.arg("theme").trait:      # a colour the text never says
                return question, self.answers["unknown"]
            return (question, capitalized(self._fill(self.answers[q.kind.value], q.about,
                                                     state=None, asked=True)) + ".")
        if q.kind is Ask.BIGGER:
            winner = replace(q.about, args={**q.about.args, "holder": q.entity})
            return (self._fill(self.questions["bigger"], q.about, state=None, asked=True),
                    capitalized(self._fill(self.answers["more"], winner, state=None, asked=True)) + ".")
        if q.kind is Ask.WHEN:                  # «Коли Ганна пішла? — Вранці.»
            return (self.bare("when", q) if q.bare else self._framed("when", q.about, told),
                    self.answers[q.about.day or "unknown"])
        if q.kind is Ask.ORDER:                 # by when it happened, not where it is told
            earlier = min(q.about, q.other, key=lambda p: p.moment)
            # one person did both: the second option leaves the subject
            # out — «Іван пішов чи поклав ключ у кошик?»
            template = self._told_as(q.other, told)
            lead = SUBJECT.match(template)
            doers = self._lead(q.about, told), self._lead(q.other, told)
            same = bool(lead and all(doers) and doers[0].key == doers[1].key)
            answer = stopped(capitalized(self._clause(earlier, told)))
            if same and "order_do" in self.questions:
                # «What did Anna do first: go to bed or thank Helen?»
                bare = [self._bare(p, told) for p in (q.about, q.other)]
                if all(bare):
                    return (self.questions["order_do"].format(
                                who=self.noun(doers[0], "nom"), first=bare[0], second=bare[1]),
                            answer)
            second = (self._fill(template[lead.end():].lstrip(), q.other, state=None, asked=True) if same
                      else self._clause(q.other, told))
            frame = self.questions.get("order_same", "") if same else ""
            return ((frame or self.questions["order"]).format(
                        first=self._clause(q.about, told), second=second), answer)
        if q.kind is Ask.NEXT:                  # «Оля взяла м'яч. Що було потім? — …»
            # a line that ends in a quoted «!» or «?» takes no stop after it
            return (self.bare("next", q) if q.bare else QUOTED_STOP.sub(r"\1", self.questions["next"].format(
                        clause=capitalized(self._clause(q.about, told)))),
                    stopped(capitalized(self._fill(
                        self._told_as(q.other, told), q.other, state=None, asked=True,
                        fresh=self._first(fresh, q.other, q.about)))))
        if q.kind is Ask.WHAT:                  # «Що на полиці? — Коробка.»
            return (capitalized(self._fill(self._form("what", q.about), q.about, state=None, asked=True)),
                    capitalized(self._fill(self.answers["what"], q.about, state=None, asked=True)) + ".")
        if q.kind is Ask.FIRST:                 # «У кого спочатку був м'яч? — У Тараса.»
            return (self._fill(self.questions["first"], q.about, state=None, asked=True),
                    capitalized(self._fill(self.answers["first"], q.about, state=None, asked=True)) + ".")
        if q.kind is Ask.WHO and f"who_{q.about.pred}" in self.questions:
            # a question of its own: «Хто сестра Тараса?», not «Хто — сестра Тараса?»
            return (capitalized(self._fill(self.questions[f"who_{q.about.pred}"], q.about,
                                           state=None, asked=True)),
                    capitalized(self.noun(q.entity, "nom")) + ".")
        if q.kind is Ask.WHO:
            headless = replace(q.about, args={role: e for role, e in q.about.args.items()
                                              if role not in ("agent", "experiencer")})
            without_subject = self._fill(
                re.sub(r"\{(agent|experiencer)(:\w+)*\}", "",
                       self._told_as(q.about, told)), headless, state=None, asked=True)
            return (capitalized(self._form("who", q.about).format(rest=without_subject)),
                    capitalized(self.noun(q.entity, "nom")) + ".")
        if q.kind is Ask.YESNO:
            return (self._direct(q.about, told, salt) or self._framed("yesno", q.about, told, salt),
                    self.answers["yes"] if q.yes else self.answers["no"])
        if q.kind is Ask.NAME:                  # «Як звати кота? — Вусик.»
            return (capitalized(self._fill(self.questions["name"], q.about, state=None, asked=True)),
                    capitalized(self._fill(self.answers["name"], q.about, state=None, asked=True)) + ".")
        if q.kind is Ask.GREETED:               # «Хто привітався першим? — Оля.»
            return self.questions["greeted"], capitalized(self.noun(q.entity, "nom")) + "."
        who = q.about.arg("experiencer")
        return (capitalized(self._form("feel", q.about).format(who=self.noun(who, "nom"))),
                self._feeling(q, told))

    def _feeling(self, q: Question, told: dict[int, str] | None = None) -> str:
        """The feeling a story named, by the verb its wording said it
        with: «Він засмутився» — «Сумує.», «Вона зраділа» — «Радіє.»
        (`answers.feelings`, by gender where it agrees). A talk says how
        one is itself, «Дуже добре!», and so does the answer: «Добре.»;
        "Angry." where a language has it, and so "Disappointed." and
        "Relieved." for the words the text said."""
        if q.about.tense != "pres":
            named = self.answers.get("feelings", {})
            verbs = re.findall(r"\{V:(\w+):experiencer\}", self._told_as(q.about, told))
            said = next((named[v] for v in verbs if v in named), None)
            if said is not None:
                return said if isinstance(said, str) else said[self.gender(q.about.arg("experiencer"))]
        return (self.answers.get(q.about.pred.removeprefix("feel_"))
                or self.answers["good" if q.good else "bad"])


def steps(props: list[Prop]) -> tuple[list[Prop], list[list[Prop]]]:
    """The opening — what holds before anything happens — and the steps of
    what happened, in the order it happened (`Language.listed`): each
    starts with an event (`stepping`) and keeps what comes after it until
    the next one — «Олег шукав парасольку», «не знайшов її», «здивувався».
    What happens before the first event is a step of its own."""
    start = next((i for i, p in enumerate(props) if p.action), len(props))
    lines: list[list[Prop]] = []
    moment = None                       # the moment of the line's event
    for prop in sorted(props[start:], key=attrgetter("moment")):
        if not lines or stepping(prop) and prop.moment != moment:
            lines.append([])
        if stepping(prop):
            moment = prop.moment
        lines[-1].append(prop)
    return props[:start], lines


@dataclass(slots=True)
class _State:
    """What has been mentioned — for pronouns and subject dropping."""

    sentence: int = 0
    mentions: dict[str, Mention] = field(default_factory=dict)
    subject_key: str = ""
    subject: Entity | None = None
    rng: random.Random = field(default_factory=random.Random)
    # a scene told in two languages (core/translate.py): the draws that
    # change what is said — a variant, an event left unsaid, a detail,
    # what a want is for, the narrator's question — are made by what
    # they are about, so both tellings make the same ones
    parallel: str = ""
    order: dict[int, int] = field(default_factory=dict)   # a proposition's id → its place in the scene
    recent_subjects: list[Entity] = field(default_factory=list)
    last_template: dict[str, str] = field(default_factory=dict)
    current: int = 0                  # id of the proposition being told
    told: dict[int, str] = field(default_factory=dict)   # its id → the variant used
    fresh: dict[int, frozenset[str]] = field(default_factory=dict)   # its id → named first
    pronoun_at: dict[str, int] = field(default_factory=dict)
    line: int = 0                     # sentence number, not proposition
    opened: str = ""                  # the link the sentence began with
    clause_forms: dict[str, str] = field(default_factory=dict)   # form → whose
    active: list[Entity] = field(default_factory=list)
    seen: dict[str, Entity] = field(default_factory=dict)
    drop_run: int = 0                # subjectless sentences in a row
    pending_drop: bool = False
    last_pred: str = ""              # the predicate of the previous clause
    last_keys: frozenset = frozenset()   # …and whom and what it was about
    last_action: str = ""            # the action it tells, if it tells one
    last_link: str = ""              # its link: «now» for «Тепер у неї була груша»
    last_clause: str = ""            # its text: «, і» after «…, де він»
    wondered: bool = False           # the story has asked itself a question
    asking: bool = False             # …and says it once this sentence ends
    # who is said as a person, not by name: "1" — the one who speaks
    # («я шукав»), "3" — whom reported speech is about («що не знайшов його»)
    persons: dict[str, str] = field(default_factory=dict)
    # words a joined clause may say again: the auxiliary of reported
    # speech's tense — «que había buscado…, pero no la había encontrado»
    light: frozenset[str] = frozenset()
    # a story or a talk, not a dictionary record: a want may say what for
    # («хотіла почитати книжку»), and what the scene knows of a thing may
    # be said beside it, once a text (`core/details.py`)
    rich: bool = False
    purposed: frozenset[str] = frozenset()   # things a want said what for
    details: tuple[Detail, ...] = ()
    detailed: Detail | None = None   # the one said, once a text
    detail_line: int = -1            # the sentence it closed: nothing joins it
    # a retelling in as few sentences as it takes (`forms.summary`): every
    # join the language allows is made, with no «when» and no device
    brief: bool = False
    # the text a retelling says again: of a predicate's variants, one whose
    # words the text says — «обняв її» after it, not «міцно обняв її»
    echo: str = ""
    # a story's or a talk's telling: its sentences are put together by the
    # choices of `core/compose.py`, in a rhythm drawn once a text (`style`)
    composed: bool = False
    style: compose.Style | None = None
    said_subject: str = ""           # the subject the last clause started with
    conceded: bool = False           # the clause is a contrast that concedes (`compose.concessive`)
    must_join: bool = False          # the clause is told only joined to the last

    def draw(self, kind: str, about: str, at: int | None = None) -> random.Random:
        """The draws of a choice of `kind` about `about`: the telling's
        own, or in a scene told in two languages (`parallel`) one of
        their own, by the choice and the place in the scene of the
        proposition it is made for (`at`, the one being told by
        default), so both tellings make it alike however often each
        asks."""
        if not self.parallel:
            return self.rng
        place = self.order.get(self.current if at is None else at, -1)
        return random.Random(f"{self.parallel}/{kind}/{about}/{place}")

    def can_drop(self, entity: Entity) -> bool:
        # after a list like «А хотів це. Б хотів це.» a dropped subject
        # reads as either of the two, so we keep the name
        if any(other.key != entity.key for other in self.recent_subjects[:1]
               if other.concept is Concept.PERSON):
            return False
        """Same subject, and no other candidates in nearby sentences — then
        Ukrainian simply does not repeat it. A chain of more than two
        subjectless sentences makes the text impersonal."""
        # «У Назара був кіт. Ще не мав імені»: a subject said last, after
        # its owner, is not one a reader carries on — «Він ще не мав»
        if self.last_pred in NAMED_LAST:
            return False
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

    def pronominalizable(self, entity: Entity, gender_of, persons: bool = True) -> bool:
        """A pronoun fits if the entity was just mentioned and the adjacent
        sentence did not give the pronoun to someone else.

        «Тарас узяв його. Після цього в нього було яблуко» — «його» and
        «нього» are different things here, and the reader stumbles. So in
        adjacent sentences a pronoun of one gender sticks to one and the
        same character; «їй» for Оля and «він» for the ball do not clash.
        `persons=False` — a slot only a thing can fill («не бачила його»):
        a person's pronoun next door does not hold it."""
        seen = self.mentions.get(entity.key)
        if seen is None or self.sentence != seen.sentence or self.renamed(entity):
            return False
        held = [key for key, line in self.pronoun_at.items()
                if line == self.line - 1 and key != entity.key
                and gender_of(self.seen[key]) == gender_of(entity)
                and (persons or self.seen[key].concept is not Concept.PERSON)]
        return not held

    def renamed(self, entity: Entity) -> bool:
        """Called by another word than last time — «груша», now «фрукт»: a
        pronoun would point at a word the reader has not met yet."""
        last = self.seen.get(entity.key)
        return last is not None and last.object != entity.object

    def snapshot(self) -> tuple[_State, object]:
        """Everything a telling changes, to take it back (`restore`)."""
        clone = _State(*_STATE_FIELDS(self))
        for name in _STATE_NAMES:
            value = getattr(clone, name)
            if isinstance(value, (dict, list)):
                setattr(clone, name, type(value)(value))
        return clone, self.rng.getstate()

    def restore(self, saved: tuple[_State, object]) -> None:
        """Back to a `snapshot`, which stays as it was for another restore."""
        clone, rng = saved
        for name in _STATE_NAMES:
            value = getattr(clone, name)
            setattr(self, name, type(value)(value) if isinstance(value, (dict, list)) else value)
        self.rng.setstate(rng)

    def copy(self) -> _State:
        """A copy for a trial rendering: `_fill` changes only these fields."""
        clone = _State(*_STATE_FIELDS(self))        # `replace(self)`, but faster
        clone.clause_forms = dict(self.clause_forms)
        clone.pronoun_at = dict(self.pronoun_at)
        return clone

    def advance(self, prop: Prop, subject_role: str,
                rendered: dict[str, Entity]) -> None:
        self.fresh[self.current] = frozenset(rendered.keys() - self.mentions.keys())
        self.sentence += 1
        self.last_pred = prop.pred
        self.last_keys = frozenset(e.key for e in prop.args.values())
        self.last_action = prop.action
        self.last_link = prop.link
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
                                                entity.key == self.subject_key, self.line)
            self.seen[entity.key] = entity


@dataclass(slots=True)
class _Text:
    """The sentences told so far (`Language.narrate`)."""

    lines: list[str]
    starts: list                       # the proposition each sentence starts with
    joins: list[str] = field(default_factory=list)   # how the last sentence was joined
    wonder: str = ""                   # a question the story asks itself, after the sentence

    def copy(self) -> _Text:
        return _Text(list(self.lines), list(self.starts), list(self.joins), self.wonder)

    def restore(self, other: _Text) -> None:
        self.lines[:], self.starts[:] = other.lines, other.starts
        self.joins, self.wonder = list(other.joins), other.wonder


def _repeats(before: str, clause: str, pronouns: set[str] = frozenset(),
             nouns: frozenset = frozenset()) -> bool:
    """Whether the subordinate clause repeats a word of the main one.

    «Данило сховав м'яч, тому Микола не міг бачити м'яча» — within one
    sentence a word is not used twice; two sentences are better. A pronoun
    may come back: «сховав його, тож Оля не бачила його». A short word is
    the same word only if it is a noun said again: «took the egg and put
    the egg» repeats, «the … the» does not.
    """
    words = [w.strip(PUNCT).lower() for w in before.split()]
    # one word if the first STEM letters are the same: «яблуко», «яблука»
    stems = {w[:STEM] for w in words if len(w) >= STEM}
    said = set(words)
    return any((len(word) >= STEM and word[:STEM] in stems) or (word in nouns and word in said)
               for word in (w.strip(PUNCT).lower() for w in clause.split())
               if word not in pronouns)


def _speech(text: str) -> bool:
    """Whether the text quotes someone: «…» (uk, es), “…” (en), „…” (pl)."""
    return any(mark in text for mark in QUOTES)


@cache
def _slots(template: str) -> tuple[tuple[str, str, str], ...]:
    """A template's slots as (name, case, mod), read once per template."""
    return tuple(SLOT.findall(template))


def _first_object(template: str, subject_role: str) -> str:
    """The first object in the template — the only one allowed a pronoun.

    «дав Олі його», «дала йому його»: a second pronoun in a sentence reads
    as yet another person. Only what is named first becomes a pronoun.
    """
    for name, case, mod in _slots(template):
        if name not in ("V", "A", subject_role) and mod not in FULL_MODS and case not in SPOTS:
            return name
    return ""


def _case_of(template: str, target: str) -> str:
    for name, case, _ in _slots(template):
        if name == target:
            return case or "nom"
    return "nom"


def _leads(template: str, role: str) -> bool:
    """Whether the clause opens with this slot — only then can it go unsaid."""
    return bool(role) and template.startswith("{" + role)


def _subject_role(template: str) -> str:
    """The subject is the first slot in the nominative case.

    "In the nominative", not "first": with inverted word order («в Миколи
    була ця річ») the owner comes first, and if it were taken as the
    subject, dropping the subject would eat a participant, giving
    «в була ця річ».
    """
    for name, case, _ in _slots(template):
        if name != "V" and case in ("", "nom"):
            return name
    return ""


def _rules(grammar: dict) -> list[tuple[str, str]]:
    """Rewrites of the finished text: word order first (`order`: where a
    weak pronoun lands), then euphony; `{C}`, `{V}` stand for the
    grammar's letter classes."""
    classes = {f"{{{name}}}": f"[{letters}]"
               for name, letters in grammar.get("letters", {}).items()}
    rules = []
    for pattern, replacement in [*grammar.get("order", ()), *grammar.get("euphony", ())]:
        for name, letters in classes.items():
            pattern = pattern.replace(name, letters)
        rules.append((pattern, replacement))
    return rules


try:                              # CPython's regex parser; optional, Python 3.10 has sre_parse
    from re import _parser as _re_parser
except ImportError:               # pragma: no cover
    try:
        import sre_parse as _re_parser
    except ImportError:
        _re_parser = None


def _guard(pattern: re.Pattern) -> tuple[tuple[str, ...], ...]:
    """Literal clauses that every match of `pattern` must contain one of.

    A rule whose clauses do not all occur in a text cannot match it, so
    `_euphonic` skips its regex. The clauses are sound for any regex: a
    sequence requires what its parts require, alternatives require one
    literal of every branch, and a positive assertion says its text does
    occur around the match. Adjacent literals are combined across a
    branch or a positive lookahead, so « в(?=дома|…)» asks for « вдома»
    or another whole form rather than « в» and «дома» separately. If
    parsing is not available, there are no clauses and the rule always
    runs.
    """
    parser = _re_parser
    if parser is None or pattern.flags & re.IGNORECASE:
        return ()
    try:
        body = parser.parse(pattern.pattern)
    except Exception:             # pragma: no cover - a compiled pattern parses
        return ()

    atomic = getattr(parser, "ATOMIC_GROUP", None)
    repeat_ops = tuple(op for op in (parser.MAX_REPEAT, parser.MIN_REPEAT,
                                     getattr(parser, "POSSESSIVE_REPEAT", None)) if op is not None)

    def literals(node, ignore_case: bool = False) -> tuple[str, ...] | None:
        """Every complete match of `node`, if all of them are fixed strings."""
        if ignore_case:
            return None
        out = [""]
        for op, value in node:
            if op is parser.LITERAL:
                out = [s + chr(value) for s in out]
            elif op is parser.SUBPATTERN:
                sub = literals(value[3], bool(value[1] & re.IGNORECASE))
                if sub is None:
                    return None
                out = [a + b for a in out for b in sub]
            elif op is parser.BRANCH:
                found = []
                for branch in value[1]:
                    sub = literals(branch, ignore_case)
                    if sub is None:
                        return None
                    found += list(sub)
                out = [a + b for a in out for b in found]
            elif atomic is not None and op is atomic:
                sub = literals(value, ignore_case)
                if sub is None:
                    return None
                out = [a + b for a in out for b in sub]
            elif op in repeat_ops and value[0] == value[1] == 1:
                sub = literals(value[2], ignore_case)
                if sub is None:
                    return None
                out = [a + b for a in out for b in sub]
            elif op is parser.AT:
                continue
            else:
                return None
        if not out or "" in out:
            return None
        return tuple(dict.fromkeys(out))

    def prefixes(node, ignore_case: bool = False) -> tuple[str, ...] | None:
        """Literal strings one of which every match of `node` begins with."""
        if ignore_case:
            return None
        out = [""]
        for op, value in node:
            if op is parser.AT:
                continue
            if op is parser.LITERAL:
                out = [s + chr(value) for s in out]
                continue
            # A group's or an atomic group's literals are the whole of what it
            # matches, so what follows it still extends the prefix. A branch or
            # a repeat gives only how its match begins: «b+» in «ab+c» begins
            # «b» but may go on «bb», so nothing after it is added.
            fixed, whole = None, True
            if op is parser.SUBPATTERN:
                fixed = literals(value[3], bool(value[1] & re.IGNORECASE))
            elif op is parser.BRANCH:
                whole = False
                found = []
                for branch in value[1]:
                    sub = prefixes(branch, ignore_case)
                    if sub is None:
                        sub = literals(branch, ignore_case)
                    if sub is None:
                        return None
                    found += list(sub)
                fixed = tuple(dict.fromkeys(found))
            elif atomic is not None and op is atomic:
                fixed = literals(value, ignore_case)
            elif op in repeat_ops and value[0] >= 1:
                fixed, whole = prefixes(value[2], ignore_case), False
            if fixed is None:
                break
            out = [a + b for a in out for b in fixed]
            if not whole:
                break
        if not out or "" in out:
            return None
        return tuple(dict.fromkeys(out))

    def clauses(node, ignore_case: bool = False) -> list[tuple[str, ...]]:
        out: list[tuple[str, ...]] = []
        run: list[str] = []

        def flush() -> None:
            if run:
                out.append(tuple(dict.fromkeys(run)))
                run.clear()

        def append(choices: tuple[str, ...]) -> None:
            if run:
                run[:] = [a + b for a in run for b in choices]
            else:
                run.extend(choices)

        def combine(start: tuple[str, ...]) -> None:
            if run:
                out.append(tuple(dict.fromkeys(a + b for a in run for b in start)))
                run.clear()
            else:
                out.append(start)

        for op, value in node:
            if op is parser.AT:
                continue
            if op is parser.LITERAL:
                if ignore_case:
                    flush()
                else:
                    append((chr(value),))
                continue
            if op is parser.SUBPATTERN:
                inner_case = ignore_case or bool(value[1] & re.IGNORECASE)
                fixed = literals(value[3], inner_case)
                if fixed is not None:
                    append(fixed)
                    continue
                start = prefixes(value[3], inner_case)
                if start is not None:
                    combine(start)
                else:
                    flush()
                out += clauses(value[3], inner_case)
            elif op is parser.BRANCH:
                start = prefixes([(op, value)], ignore_case)
                if start is not None:
                    combine(start)
                else:
                    flush()
                branches = [clauses(branch, ignore_case) for branch in value[1]]
                if not branches or any(not branch for branch in branches):
                    continue
                chosen = [max(branch, key=lambda clause: (min(map(len, clause)), len(clause)))
                          for branch in branches]
                out.append(tuple(dict.fromkeys(word for clause in chosen for word in clause)))
            elif op in repeat_ops:
                if value[0] >= 1:
                    start = prefixes(value[2], ignore_case)
                    if start is not None:
                        combine(start)
                    else:
                        flush()
                    out += clauses(value[2], ignore_case)
                else:
                    flush()
            elif atomic is not None and op is atomic:
                fixed = literals(value, ignore_case)
                if fixed is not None:
                    append(fixed)
                else:
                    flush()
                    out += clauses(value, ignore_case)
            elif op is parser.ASSERT:
                direction, asserted = value
                if direction > 0:
                    start = prefixes(asserted, ignore_case)
                    if start is not None:
                        combine(start)
                    else:
                        flush()
                else:
                    flush()
                out += clauses(asserted, ignore_case)
            else:
                flush()
            # ASSERT_NOT, IN, ANY, GROUPREF and categories constrain no literal
        flush()
        return out

    # drop duplicate clauses, and a clause that another clause already implies
    found = clauses(body)
    kept: list[tuple[str, ...]] = []
    for clause in found:
        if clause in kept or any(set(c) <= set(clause) for c in kept):
            continue
        kept = [c for c in kept if not set(clause) <= set(c)] + [clause]
    return tuple(kept)


def _listed(found: str | list[str]) -> list[str]:
    """A template or a list of variants, as a list."""
    return [found] if isinstance(found, str) else found


def _people(folder: Path) -> tuple[dict[str, list[dict]], list[dict]]:
    """First names by gender and surnames by family («Пустовий» and
    «Пустова»; «Smith» for both), from the language's optional
    first_names.yaml and surnames.yaml; every form is the name itself
    where the file gives none."""
    first: dict[str, list[dict]] = {"m": [], "f": []}
    path = folder / "first_names.yaml"
    for n in yamlio.loads(path.read_text("utf-8")) if path.exists() else ():
        first[n["gender"]].append(n)
    families: list[dict] = []
    path = folder / "surnames.yaml"
    for n in yamlio.loads(path.read_text("utf-8")) if path.exists() else ():
        forms = {"name": n["surname"], **{k: v for k, v in n.items()
                                          if k not in ("surname", "gender", "of")}}
        if "of" in n:                     # the woman's, after the man's
            families[-1]["f"] = forms
        else:
            families.append({"m": forms, "f": forms})
    return first, families


def _by_case(value, case: str):
    """A word's own article, said alike in every case («the») or by case
    («der Tisch», «auf dem Tisch»)."""
    if isinstance(value, dict):
        return value.get(case) or value.get(AFTER_PREPOSITION.get(case, case)) or value.get("nom")
    return value


def _plural_matches(rule: dict, n: int) -> bool:
    """A rule of grammar `plural`: `is` — the number itself is one of
    these; `mod10`, `mod100` — its last digit, its last two digits are;
    `not_mod100` — its last two digits are not. A rule with none of
    them matches every number."""
    return ((n in rule["is"] if "is" in rule else True)
            and (n % 10 in rule["mod10"] if "mod10" in rule else True)
            and (n % 100 in rule["mod100"] if "mod100" in rule else True)
            and (n % 100 not in rule.get("not_mod100", ())))


def _one(path: Path) -> dict:
    """A file with a single YAML record."""
    return yamlio.loads(path.read_text(encoding="utf-8"))[0]


# every field of `_State`, in order: its constructor takes them so in `copy`
_STATE_NAMES = tuple(f.name for f in fields(_State))
_STATE_FIELDS = attrgetter(*_STATE_NAMES)
