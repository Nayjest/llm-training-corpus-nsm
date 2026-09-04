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
from dataclasses import dataclass

from nsm.core.plan import Action
from nsm.core.realize import Language
from nsm.core.story import Library, Scenario, run

# Which participant each role refers to. Two people and one thing cover
# every action we have.
ROLE_KEYS = {"agent": "A", "experiencer": "A", "addressee": "B",
             "recipient": "B", "other": "B", "patient": "X",
             "theme": "X", "stimulus": "X"}
VERB_SLOT = re.compile(r"\{V:(\w+)")
WITH_CONSEQUENCES = 0.4      # how often an example keeps its follow-up
IN_PRESENT = 0.5             # how often we try the present tense


@dataclass(frozen=True, slots=True)
class Examples:
    """Renders usage examples for words that name a known action."""

    lang: Language
    library: Library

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
        return self.lang.render(scene, with_questions=False, rng=rng) if scene else ""

    def _scene(self, action: Action, rng: random.Random, consequences: bool):
        scene = run(self.library, [self._scenario(action)], rng)
        if not scene.props:
            return None
        # The action's own sentence always; its consequences on demand —
        # that is the optional continuation.
        keep = len(scene.props) if consequences else 1
        props = [self._retensed(p, rng) for p in scene.props[:keep]]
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

    def _retensed(self, prop, rng: random.Random):
        """Switch to the present tense when every verb of the predicate has one.

        Perfective verbs have no present form, so this fires only where
        the language actually offers the alternative.
        """
        if prop.tense != "past" or rng.random() > IN_PRESENT:
            return prop
        keys = VERB_SLOT.findall(self.lang.template_for(prop.pred))
        if keys and all("pres" in self.lang.verbs.get(key, {}) for key in keys):
            return type(prop)(prop.pred, prop.args, prop.link, "pres",
                              prop.action, prop.because)
        return prop
