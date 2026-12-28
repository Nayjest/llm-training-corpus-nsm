"""How the sentences of a text are put together: the choices that make
one scene read in thousands of ways.

A scene is a row of propositions, and the realizer (`core/realize.py`)
tells them one after another. How it puts them into sentences is a set
of choices, each drawn on its own and each from the language's data
(`compose` in grammar.yaml), so they combine freely:

- the rhythm of the text (`Style`): how often a clause joins the
  sentence before, how many clauses and words a sentence may take, how
  often each of the choices below is made — short plain sentences in
  one text, long joined ones in the next;
- the connective of each relation, from the variants the language has:
  «тому», «тож», «через це»; «але», «проте»; «потім», «згодом»;
- which of two related clauses comes first (`reordered`): a cause after
  its effect, «Тарас не бачив її, бо Оля сховала її»; a concession after
  what it concedes, «Він не знайшов її, хоча довго шукав»; or a clause
  told first as the subordinate one, «Коли Ганна повернулася, вона…»,
  «Оскільки Оля сховала її, Тарас не бачив її», «Хоча він довго шукав її,
  він не знайшов її»;
- where a time word stands: before the subject or right after it, «Потім
  Оля повернулася», «Оля потім повернулася» (`after_subject`);
- what someone said, quoted or reported: «Джефф сказав їй: «Дай мені,
  будь ласка, книжку»», «Джефф попросив у неї книжку» (`reported`, more
  variants of the predicate's own).

Nothing here adds a fact or moves one: a clause told first is still the
same proposition, and a question asks it with the words the text said.
A cause is told after its effect only where it is that effect's cause
(`caused`), so «чому» is answered by the clause after «бо»; a clause
goes first only where it is no direct speech and the sentence stays
within the style's length. A choice that cannot be made the way it was
drawn — the clause would not join, would repeat a word or say direct
speech — is taken back, and the text is told plainly (`Language.narrate`).

A text told in two languages (`core/translate.py`) makes the same
choices in both: each is drawn by what it is about (`_State.draw`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from nsm.core.story import BEFORE, Prop

# links a subordinate clause told first leaves unsaid: «Коли Ганна
# повернулася, вона…» says «потім» by itself
TEMPORAL = ("", "then", "after")
# what a predicate is named by when it says what did not happen
NEGATIVE = ("not_", "cannot_")


@dataclass(frozen=True, slots=True)
class Style:
    """The rhythm of one text."""

    join: float       # how often a clause joins the sentence before, where it may
    clauses: int      # the most clauses to a sentence
    words: int        # a sentence this long is joined no further
    front: float      # how often a clause that may go first does: «Коли…, …»
    turn: float       # how often an effect goes before its cause: «…, бо…»
    mid: float        # how often a time word stands after the subject


# a telling with none of these choices: a dictionary's example, a
# retelling in one sentence — joins and «коли» as they always were
PLAIN = Style(join=0.8, clauses=3, words=16, front=0.6, turn=0.0, mid=0.0)
# short plain sentences, the middle, long joined ones: a text draws one,
# so a reader meets every rhythm and none of them every time
STYLES = (
    Style(join=0.5, clauses=2, words=12, front=0.25, turn=0.2, mid=0.3),
    Style(join=0.8, clauses=3, words=16, front=0.45, turn=0.3, mid=0.35),
    Style(join=0.95, clauses=4, words=20, front=0.6, turn=0.4, mid=0.4),
)
# what a sentence with a clause told first may grow to, past the style's
# length: «Хоча Олег довго шукав парасольку, він не знайшов її»
FRONTED_EXTRA = 4
# a subordinate clause told first is short: an event, not a story
FRONTED_WORDS = 9


def style(state) -> Style:
    """The text's rhythm, drawn once a text (`_State.composed`); a
    retelling in one sentence (`brief`) joins all it can anyway."""
    if state.style is None:
        state.style = (state.draw("style", "text", -1).choice(STYLES)
                       if state.composed and not state.brief else PLAIN)
    return state.style


def caused(cause: Prop, effect: Prop) -> bool:
    """Whether `effect` is the consequence of `cause`, the clause right
    before it: its declared cause, or what the same step brought about
    («сховала її, тому Тарас не бачив її»). Only then may it be told
    first, «Тарас не бачив її, бо Оля сховала її», and «чому» still be
    answered by the clause after «бо»."""
    if effect.link != "so":
        return False
    if effect.because:
        return effect.because == cause.pred
    return bool(cause.action) and effect.moment == cause.moment


def concessive(lang, prop: Prop, following: Prop) -> bool:
    """Whether a contrast concedes: one of the two says what did not
    happen or could not be done, against what the other leads one to
    expect of the one it is about — «Хоча він довго шукав її, він не
    знайшов її», «Хоча Ліза попросила в неї яблуко, Мелісса не дала їй
    яблука», «Хоча вона не знала, де книжка, вона знайшла її». A turn of
    the plot is no concession: «Гарік хотів цукерку, але Ізраїль був
    жадібним», "Mom was nearby, but Boris could not reach it" — the one
    the second is about has no part in the first. What did not happen is
    said by the predicates' names, the same in every language."""
    subject = lang.subject_of(following)
    return concedes(prop.pred, {e.key for e in prop.args.values()}, following,
                    subject.key if subject else "")


def concedes(before: str, before_keys: set | frozenset, prop: Prop, subject: str) -> bool:
    """`concessive` of a clause about `subject` and the predicate and
    the participants of the one before it."""
    return (prop.link == "but" and subject in before_keys
            and (before.startswith(NEGATIVE) or prop.pred.startswith(NEGATIVE)))


def reordered(lang, prop: Prop, following: Prop | None, state,
              item: bool = False) -> tuple | None:
    """How two related clauses are told in one sentence, if not in their
    order with the usual connective: `("front", key, sub, main)` — the
    first one told first as a subordinate clause (`when`, `since`,
    `although`); `("turn", first, second)` — the second one told first,
    the first joined after it by `because` or `though`. None for the
    plain order. The props returned are copies with the links the new
    order takes; `Language.narrate` tells them under the original ones'
    ids, so the questions ask what the text said. A telling with none
    of the choices (`_State.composed` unset) has «коли» alone; a line of
    a list (`item`) keeps its event first, so nothing is told after it."""
    if following is None or state.brief:
        return None
    if prop.link == BEFORE or following.link == BEFORE:
        return None
    rhythm = style(state)
    if prop.link in TEMPORAL and (key := _front(lang, prop, following, state.composed)):
        if state.draw("front", key).random() < rhythm.front:
            return "front", key, replace(prop, link=""), replace(following, link="")
    if (rhythm.turn and state.composed and not item and not prop.link
            and (link := _turn(lang, prop, following))):
        if state.draw("turn", link).random() < rhythm.turn:
            return "turn", replace(following, link=""), replace(prop, link=link)
    return None


def _front(lang, prop: Prop, following: Prop, composed: bool) -> str:
    """The key of the subordinate clause `prop` may be told as, before
    `following`: «коли» for a brief event the same person goes on from,
    «оскільки» for a cause, «хоча» for what a contrast goes against."""
    more = lang.compose.get("more", {}) if composed else {}
    # a cause that is how someone was may have words of its own: "Since
    # Tom was hungry, …", but not "Since Grandpa knocked, …", which reads
    # as a time; French «Comme Rafaël ne savait pas écrire, …» has only these
    if following.link == "so" and caused(prop, following):
        key = "since_state" if (not prop.action or prop.state) and "since_state" in more else "since"
        if key in more:
            return key
    if "although" in more and concessive(lang, prop, following):
        return "although"
    if prop.link in ("then", "after") and not following.link and lang.brief_event(prop, following):
        return "when"
    return ""


def _turn(lang, prop: Prop, following: Prop) -> str:
    """The link `prop` takes when told after `following`: `because` for
    the cause of what follows («…, бо Оля сховала її»), `though` for what
    a contrast goes against, said by the same person («Він не знайшов її,
    хоча довго шукав»)."""
    if caused(prop, following) and "join_because" in lang.templates:
        return "because"
    if ("join_though" in lang.compose.get("more", {}) and concessive(lang, prop, following)
            and lang.same_subject(prop, following)):
        return "though"
    return ""


def fits(sentence: str, state) -> bool:
    """Whether a sentence told in another order stays readable."""
    return len(sentence.split()) <= style(state).words + FRONTED_EXTRA


def after_subject(lang, link: str, clause: str, state) -> str:
    """The clause with its time word right after the subject, «Оля потім
    повернулася», where the language puts it there and the clause starts
    with its subject said aloud; "" otherwise."""
    words = lang.compose.get("after_subject", {}).get(link)
    subject = state.said_subject
    if not (words and subject and clause.startswith(subject + " ")):
        return ""
    # not before an auxiliary: "Olga now knew", but "Olga was now…", never
    # "Olga now was"
    rest = clause[len(subject) + 1:]
    if rest.split(" ", 1)[0] in lang.ask.get("auxiliaries", ()):
        return ""
    if state.draw("mid", link).random() >= style(state).mid:
        return ""
    word = state.draw("mid_word", link).choice(words if isinstance(words, list) else [words])
    return f"{subject} {word} {rest}"
