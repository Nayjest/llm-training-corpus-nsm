"""Ask about both directions of an assignment, alone and in a guided exchange."""
from collections import Counter
from functools import cache, lru_cache

from nsm import branch_release
from nsm.chat import messages_of, system_lines_for
from nsm.core import yamlio
from nsm.core.corpus import Item
from nsm.core.realize import LANGS, Language, capitalized


@cache
def words(code):
    data, = yamlio.loads((LANGS / code / "guided.yaml").read_text(encoding="utf-8"))
    return data


def ask(lang, form, thing=None, target=None, rel=""):
    fields = {}
    if thing:
        fields.update(nom=lang.noun(thing, "nom"), obj=lang.noun(thing, "obj"))
    if rel:
        fields["spot"] = lang.spot_phrase(target, "at", rel)
    elif target:
        fields.update(name=lang.noun(target, "nom"), gen=lang.noun(target, "gen"))
    return lang.fill(words(lang.code)[form].format(**fields))


def answer(lang, entity, rel=""):
    text = lang.spot_phrase(entity, "at", rel) if rel else lang.noun(entity, "nom")
    return capitalized(lang.fill(text)) + "."


def record(kind, text, turns, source, tag):
    body = text + "".join(f"\n> {q}\n< {a}" for q, a in turns)
    return Item(kind, layer=source.layer, text=body, plain=body, tags=source.tags | {f"{kind}:{tag}"})


def read_turns(code, item):
    text, *rows = item.text.split("\n> ")
    if not rows:
        raise ValueError("missing question")
    turns = []
    expected = []
    for row in rows:
        q, a = row.split("\n< ")
        turns.append((q, a))
        expected.extend([dict(role="user", content=q if expected else text + "\n" + q),
                         dict(role="assistant", content=a)])
    if messages_of(item.text, system_lines_for(code)) != expected:
        raise ValueError("lossy chat")
    return text, turns


@lru_cache(maxsize=512)
def _answers(code, text):
    """The two displayed moves fix the pairing. Swap only for the hypothetical."""
    lang = Language.load(code)
    _, things, targets, _ = branch_release._read(code, text)
    replies = {}
    for i, thing in enumerate(things):
        _, at, rel = targets[i]
        _, other, alt = targets[1 - i]
        replies[ask(lang, "where" if rel else "holder", thing)] = answer(lang, at, rel)
        replies[ask(lang, "there" if rel else "held", target=at, rel=rel)] = answer(lang, thing)
        replies[ask(lang, "swap_spot" if rel else "swap_holder", thing)] = answer(lang, other, alt)
    if len(replies) != 6:
        raise ValueError("ambiguous assignment")
    return replies


def validate_group(code, items):
    """Every guided turn has a matching standalone question here or in branch."""
    stories = {}
    for item in items:
        text, turns = read_turns(code, item)
        replies = _answers(code, text)
        single, guided, checks = stories.setdefault(text, (Counter(), Counter(), Counter()))
        if item.type != "guided" or len(turns) not in (1, 4):
            raise ValueError("unexpected guided exchange")
        for q, a in turns:
            if q in replies:
                expected = replies[q]
                (single if len(turns) == 1 else guided)[q] += 1
            else:
                expected = branch_release.solve(code, text, q)
                checks[q] += 1
            if a != expected:
                raise ValueError(f"incorrect guided answer {q} {a}")
    if len(stories) != 2 or len(items) != 16:
        raise ValueError("incomplete guided pair")
    left, right = stories
    if (stories[left] != stories[right] or Counter(left.split()) != Counter(right.split())
            or any(a == _answers(code, right)[q] for q, a in _answers(code, left).items())):
        raise ValueError("unmatched guided pair")
    for text, (single, guided, checks) in stories.items():
        if (single != Counter(_answers(code, text).keys()) or single != guided
                or len(checks) != 2 or len({branch_release.solve(code, text, q) for q in checks}) != 2):
            raise ValueError("incomplete guided questions")


def _items(lang, source, paired):
    for scene, (text, turns) in paired:
        # Positive propositions come from World.holds, ordered by the last two actions.
        facts = [q.about for q in scene.questions if q.yes]
        for i, key in enumerate("XY"):
            fact = next(p for p in facts if p.arg("theme").key == key)
            other = next(p for p in facts if p != fact)
            thing = fact.arg("theme")
            role = "place" if fact.rel else "holder"
            direct = (ask(lang, "where" if fact.rel else "holder", thing),
                      answer(lang, fact.arg(role), fact.rel))
            inverse = (ask(lang, "there" if fact.rel else "held",
                           target=facts[i].arg(role), rel=facts[i].rel),
                       answer(lang, facts[i].arg("theme")))
            swap = (ask(lang, "swap_spot" if fact.rel else "swap_holder", thing),
                    answer(lang, other.arg(role), other.rel))
            for tag, turn in (("direct", direct), ("inverse", inverse), ("swap", swap)):
                yield record("guided", text, [turn], source, tag)
            # Finish with the hypothetical so it cannot change the real-world answers.
            yield record("guided", text, [direct, inverse, turns[i], swap], source, "steps")


def groups(code, seed):
    lang = Language.load(code)
    for part, key, source, paired in branch_release.draws(code, seed):
        items = list(_items(lang, source[0], paired))
        validate_group(code, items)
        yield part, key.replace("branch/", "guided/"), items
