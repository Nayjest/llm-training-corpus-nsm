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

from nsm.core.plan import Action
from nsm.core.realize import Language
from nsm.core.story import Library, Scenario, run
from nsm.lexicon.model import Kind, Lexicon

# Which participant each role refers to. Two people and one thing cover
# every action we have.
ROLE_KEYS = {"agent": "A", "experiencer": "A", "addressee": "B",
             "recipient": "B", "other": "B", "patient": "X",
             "theme": "X", "stimulus": "X"}
VERB_SLOT = re.compile(r"\{V:(\w+)")
WITH_CONSEQUENCES = 0.4      # how often an example keeps its follow-up
IN_PRESENT = 0.5             # how often we try the present tense


def nameable(lang: Language, lex: Lexicon) -> frozenset[str]:
    """Objects whose word the lexicon knows. An example about «м'яч» would
    take a dictionary record outside the dictionary it teaches."""
    top = max((w.layer for w in lex.of_kind(Kind.MOLECULE)), default=0)
    return frozenset(o for o, word in lang.objects.items()
                     if not lex.check(word["nom"], top))


@dataclass(frozen=True, slots=True)
class Examples:
    """Renders usage examples for words that name a known action."""

    lang: Language
    library: Library
    objects: frozenset[str] | None = None    # objects the examples may use

    def for_word(self, word, rng: random.Random, count: int = 1) -> list[str]:
        """`count` sentences showing the word at work.

        Words that name no action (nouns such as «дім») keep the single
        sentence written by hand.
        """
        action = self.library.actions.get(word.action)
        if action is None:
            return [word.example] if word.example else []
        return [text for _ in range(count) if (text := self._one(action, rng))]

    def scene_for(self, word, rng: random.Random, consequences: bool = False):
        """The raw scene behind an example — callers may want its questions."""
        action = self.library.actions.get(word.action)
        return None if action is None else self._scene(action, rng, consequences)

    def _one(self, action: Action, rng: random.Random) -> str:
        scene = self._scene(action, rng, rng.random() < WITH_CONSEQUENCES)
        # its own draws for the telling, as in `build` (nsm/__main__.py):
        # the next scenes do not move when one text is told differently
        told = random.Random(rng.getrandbits(64))
        return self.lang.render(scene, with_questions=False, rng=told) if scene else ""

    def _scene(self, action: Action, rng: random.Random, consequences: bool):
        scene = run(self.library, [self._scenario(action)], rng, self.objects,
                    unknown=False)
        if not scene.props:
            return None
        # The action's own sentence always; its consequences on demand —
        # that is the optional continuation.
        keep = len(scene.props) if consequences else 1
        props = self._retensed(scene.props[:keep], rng)
        # the questions follow the example into the present: «Хто їсть їжу?»
        swap = {id(old): new for old, new in zip(scene.props, props)}
        scene.questions = [replace(q, about=swap.get(id(q.about), q.about))
                           for q in scene.questions]
        head = props[0]
        scene.props = [type(head)(head.pred, head.args, "", head.tense,
                                  head.action, head.because)] + props[1:]
        return scene

    def _scenario(self, action: Action) -> Scenario:
        """A one-step scenario seeded with exactly what the action needs."""
        binding = {role: ROLE_KEYS[role] for role in action.roles}
        kind = next((cls for role, cls in action.roles.items()
                     if ROLE_KEYS[role] == "X"), "")
        return Scenario(
            id=f"example:{action.id}", pack="", people=["A", "B"],
            things={"X": kind} if kind else {},
            start=[list(Action._bind_one(f, binding)) for f in action.requires],
            opening=[], steps=[{"action": action.id, **binding}], vary=[])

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
        return [type(p)(p.pred, p.args, p.link, "pres", p.action, p.because)
                if p.tense == "past" else p for p in props]

    def _has_present(self, pred: str) -> bool:
        keys = VERB_SLOT.findall(self.lang.template_for(pred))
        return bool(keys) and all("pres" in self.lang.verbs.get(key, {})
                                  for key in keys)
