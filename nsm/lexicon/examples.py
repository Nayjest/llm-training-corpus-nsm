"""Usage examples for a dictionary word, generated instead of hand-written.

A molecule used to carry one frozen sentence: «Оля допомагала Іванові.»
Always the same names, always the same tense — the example taught the
model nothing the definition had not already said.

If the word names an action the world knows, a better example is simply
that action performed. We build a throw-away scenario seeded with exactly
the action's preconditions, run it, and render the result. Every draw
picks different names, so the verb changes gender; different actions put
the object in different cases; where the aspect allows it, the tense
varies too.

The thing an example names is any of the world's objects: «Соломія дала
Вікторові грушу», not «річ» every time. The stories teach these words by
use from the first level, so the dictionary may use them too — the
definition itself stays inside the lexicon, and a record that names a
pear is no lower a level than the pear (`level`). A thing, not a kind
of things: «їв яблуко», not «їв їжу» — and the examples of one answer
name different things.

An example is told in one of several voices (`VOICES`), and the
examples of one answer in different ones: by names, by a word of the
family as by a name («Мама дала Тарасові яблуко»), by the one who did it
(«Я сховала ключ») or to the one spoken to («Ти брехав мені»); «я» and
«ти» are one man or woman each through an answer. Only one
example of an answer keeps the action's follow-up, so «Вона зраділа»
is not said twice.

This is pattern composition: the dictionary pattern states the meaning
once, then delegates to the scene machinery for as many examples as it
wants.

    from nsm.lexicon.examples import Examples
    Examples(lang, library).for_word(word, rng, count=2)
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, replace

from nsm.concepts import level_of, world_ids
from nsm.core.plan import Action
from nsm.core.realize import Language, _State
from nsm.core.story import FAMILY, Library, Scenario, run

# Which participant each role refers to. Two people, one thing and a
# place for it («Ключ на полиці») cover every action we have.
ROLE_KEYS = {"agent": "A", "experiencer": "A", "addressee": "B",
             "recipient": "B", "other": "B", "patient": "X",
             "theme": "X", "stimulus": "X", "place": "P", "rel": "R"}
VERB_SLOT = re.compile(r"\{V:(\w+)")
WORD = re.compile(r"[\w'’-]+")
WITH_CONSEQUENCES = 0.4      # how often an answer keeps one example's follow-up
IN_PRESENT = 0.5             # how often we try the present tense
# who tells the example: `names` — «Оля дала Тарасові грушу»; `family` —
# one of them called by a word of the family; `me` — the one who acts is
# «я»; `you` — the one who acts is «ти», the other, if any, «я». How
# often each, for an answer of one example
VOICES = {"names": 4, "family": 2, "me": 2, "you": 1}


def shown_words(lang: Language) -> frozenset[str]:
    """Every form of the words an example may name besides the lexicon's:
    the world's objects and the family called as by a name («мамі»,
    «грушу»), lower case, as `Lexicon.check` reads a text."""
    return frozenset(_shown(lang))


def _shown(lang: Language) -> dict[str, str]:
    """`shown_words`, each form → the object or role it names."""
    found = {}
    for key, word in lang.objects.items():
        found |= {token: key for token in _tokens(word)}
    for role in FAMILY:
        for person in lang.roles.get(role, []):
            found |= {token: role for token in _tokens(person)}
    return found


def _tokens(value) -> list[str]:
    return [t for form in _strings(value) for t in WORD.findall(form.lower())]


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


@dataclass(frozen=True, slots=True)
class Shown:
    """One example: its text and the level of what it says."""

    text: str
    level: int


@dataclass(frozen=True, slots=True)
class Examples:
    """Renders usage examples for words that name a known action."""

    lang: Language
    library: Library

    def for_word(self, word, rng: random.Random, count: int = 1) -> list[Shown]:
        """`count` sentences showing the word at work, each in a voice of
        its own while there are voices left, one of them — now and then —
        with what follows from it.

        Words that name no action (nouns such as «дім») keep the single
        sentence written by hand.
        """
        action = self.library.actions.get(word.action)
        if action is None:          # «Маленький Тарас боявся великого пса»: a pet's level
            shown = _shown(self.lang)
            named = {shown[t] for t in WORD.findall(word.example.lower()) if t in shown}
            return [Shown(word.example, level_of(named))] if word.example else []
        voices = self._voices(action, rng, count)
        followed = rng.randrange(count) if rng.random() < WITH_CONSEQUENCES else -1
        kinds = set(self.library.parent.values())       # «їжа», «фрукт», «іграшка»
        left = {o for o in self.library.kinds if o not in kinds | self.library.generic}
        # «я» and «ти» keep their gender through the answer
        me, you = rng.choice("mf"), rng.choice("mf")
        genders = {"me": {"A": me}, "you": {"A": you, "B": me}}
        shown = []
        for i, voice in enumerate(voices):
            example, named = self._one(action, rng, voice, i == followed, frozenset(left),
                                       genders.get(voice, {}))
            left -= named
            if example.text:
                shown.append(example)
        return shown

    def scene_for(self, word, rng: random.Random, consequences: bool = False):
        """The raw scene behind an example — callers may want its questions."""
        action = self.library.actions.get(word.action)
        return None if action is None else self._scene(action, rng, consequences, "names")

    def _voices(self, action: Action, rng: random.Random, count: int) -> list[str]:
        """Different voices for the examples of one answer, drawn by
        weight: no voice twice while another is left."""
        left = dict(VOICES)
        voices = []
        for _ in range(count):
            names, weights = zip(*left.items())
            voice = rng.choices(names, weights)[0]
            voices.append(voice)
            if len(left) > 1:
                del left[voice]
        return voices

    def _one(self, action: Action, rng: random.Random, voice: str, consequences: bool,
             objects: frozenset[str], genders: dict[str, str]) -> tuple[Shown, set[str]]:
        """An example and the objects it names."""
        scene = self._scene(action, rng, consequences, voice, objects, genders)
        if scene is None:
            return Shown("", 0), set()
        # its own draws for the telling, as in `build` (nsm/__main__.py):
        # the next scenes do not move when one text is told differently
        told = random.Random(rng.getrandbits(64))
        persons = {"me": {"A": "1"}, "you": {"A": "2", "B": "1"}}.get(voice, {})
        state = _State(rng=told, persons=persons)
        text = self.lang._euphonic(" ".join(self.lang.narrate(scene.props, state)))
        named = {e.object for p in scene.props for e in p.args.values() if e.object}
        return Shown(text, level_of(world_ids(scene))), named

    def _scene(self, action: Action, rng: random.Random, consequences: bool, voice: str,
               objects: frozenset[str] | None = None, genders: dict[str, str] | None = None):
        scenario = replace(self._scenario(action, voice, rng), genders=genders or {})
        scene = run(self.library, [scenario], rng, objects, unknown=False, details=False)
        if not scene.props:
            return None
        # The action's own sentence always; its consequences on demand —
        # that is the optional continuation.
        keep = len(scene.props) if consequences else 1
        # the present has only the third person's forms: «я шукав», never
        # «я шукає»
        props = (scene.props[:keep] if voice in ("me", "you")
                 else self._retensed(scene.props[:keep], rng))
        # the questions follow the example into the present: «Хто їсть їжу?»
        swap = {id(old): new for old, new in zip(scene.props, props)}
        scene.questions = [replace(q, about=swap.get(id(q.about), q.about))
                           for q in scene.questions]
        head = props[0]
        scene.props = [replace(head, link="")] + props[1:]
        return scene

    def _scenario(self, action: Action, voice: str = "names",
                  rng: random.Random | None = None) -> Scenario:
        """A one-step scenario seeded with exactly what the action needs;
        in the `family` voice one of its people is of the family."""
        binding = {role: ROLE_KEYS[role] for role in action.roles}
        things = {ROLE_KEYS[role]: cls for role, cls in action.roles.items()
                  if ROLE_KEYS[role] in ("X", "P")}
        people = sorted({k for k in binding.values() if k in ("A", "B")})
        cast = {}
        if voice == "family" and rng is not None:
            cast = {rng.choice(people): list(FAMILY)}
        return Scenario(
            id=f"example:{action.id}", pack="", people=["A", "B"], things=things,
            start=[list(Action._bind_one(f, binding)) for f in action.requires],
            opening=[], steps=[{"action": action.id, **binding}], vary=[],
            relations={"R": "P"} if "P" in things else {}, cast=cast)

    def _retensed(self, props: list, rng: random.Random) -> list:
        """Switch the whole example to the present tense, or none of it.

        Perfective verbs have no present form, so this fires only where
        every sentence offers the alternative. Per-sentence switching used
        to mix tenses inside one example: «Марічка дала цю річ Данилові.
        Після цього ця річ є в нього.»
        """
        movable = [p for p in props if p.tense == "past"]
        if not movable or rng.random() > IN_PRESENT:
            return props
        if not all(self._has_present(p.pred) for p in movable):
            return props
        return [replace(p, tense="pres") if p.tense == "past" else p for p in props]

    def _has_present(self, pred: str) -> bool:
        keys = VERB_SLOT.findall(self.lang.template_for(pred))
        return bool(keys) and all("pres" in self.lang.verbs.get(key, {})
                                  for key in keys)
