"""Complete families of direction problems. Seven tasks train, one composition is held out."""
from dataclasses import replace
from itertools import product
import random

from nsm.chat import messages_of, system_lines_for
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from . import Batch, Pair
from .panel_words import SYMBOLS, label, wording
from .read import validate
from .surface import Case
from .world import Family, Trace, f

# Symbol count, links, possible (observed, requested) pairs and selector, if any.
# A selector chooses between the first two links. Later links are unconditional.
PLANS = {
    "panel-one":       (2, ((0, 1),),                 ((0, 1),),                  None),
    "panel-two":       (3, ((0, 1), (1, 2)),          ((0, 2),),                  None),
    "panel-three":     (4, ((0, 1), (1, 2), (2, 3)), ((0, 3),),                  None),
    "panel-select":    (4, ((0, 2), (1, 2)),          ((0, 2), (1, 2)),           None),
    "panel-exception": (3, ((0, 1), (0, 1)),          ((0, 1),),                  "lamp"),
    "panel-change":    (3, ((0, 1), (0, 1)),          ((0, 1),),                  "time"),
    "panel-partial":   (5, ((0, 3), (1, 0), (2, 4)), ((0, 3), (1, 3), (2, 3)), None),
    "panel-combined":  (3, ((0, 1), (0, 1), (1, 2)), ((0, 2),),                  "lamp"),
}
HELD = "panel-combined"
TRAIN = tuple(task for task in PLANS if task != HELD)
PER_TASK = 432

# Freeze the original audit's unseen sets. All permutations, tasks, seeds and
# translations of a set have one owner. New training sets can never reassign it.
VALID = "HU KY AS LW EL NS FGY NXY ASX BHZ EKL PSW HTUV DHKX ABVZ AGLV ACFU ADUV HLSYZ CFGNZ BEJUX AEJMS JMPRV HMRYZ".split()
PROBE = "FK MW NT HW CJ AN GSZ EHN HPW KLV DFS JST GPTX BGVY DKYZ HPTY EGRY GMNU BLRWZ DKNSX AKMWX ELPVW CDGPU EGMWZ".split()


def split(task, cast):
    if (task not in PLANS or len(cast) != PLANS[task][0] or cast != "".join(sorted(set(cast)))
            or not set(cast) <= set(SYMBOLS)):
        raise ValueError("invalid arrow set")
    owner = "probe" if cast in PROBE else "valid" if cast in VALID else "train"
    if task == HELD and owner != "probe":
        raise ValueError("combined panels belong to the probe only")
    return owner


def quota(task):
    if task not in TRAIN:
        raise ValueError("not a training task")
    _, links, queries, scope = PLANS[task]
    size = 2**len(links) * len(queries) * (4 if scope else 2) * (3 if task == "panel-partial" else 1)
    count, leftover = divmod(PER_TASK, size)
    if leftover:
        raise ValueError("incomplete family budget")
    return count


def propagate(links, source, value, target):
    """Same preserves a bit and opposite flips it. No path means unknown."""
    seen = {source: value}
    while True:
        n = len(seen)
        for u, v, flip in links:
            if v in seen:
                u, v = v, u
            if u in seen:
                if v in seen and seen[v] != (seen[u] ^ flip):
                    raise ValueError("contradiction")
                seen[v] = seen[u] ^ flip
        if n == len(seen):
            return seen.get(target, 2)


def family(task, names, backwards=False, extra_sign=0):
    n, links, queries, scope = PLANS[task]
    if len(names) != n or len(set(names)) != n:
        raise ValueError("invalid arrow set")
    # Keep one unconditional branch fixed across the full selector grid.
    # Only the held question requires composing through this branch.
    extra = ()
    if task in ("panel-select", "panel-exception", "panel-change"):
        extra = (f("link", names[-2], names[-1], extra_sign),)
    members, edges = {}, []
    axes = [f"link-{i+1}" for i in range(len(links))] + ([scope] if scope else []) + ["observation"]
    # Rotate the disconnected input. For every observation/goal pair the
    # partial family then has an equal number of up, down and unknown answers.
    for rotation in range(3 if task == "panel-partial" else 1):
        labels = names[rotation:3] + names[:rotation] + names[3:]
        for q, (u, v) in enumerate(queries):
            if backwards and task != "panel-partial":
                u, v = v, u
            src, goal = labels[u], labels[v]
            for bits in product("01", repeat=len(axes)):
                signs = list(map(int, bits))
                observation = signs.pop()
                mode = signs.pop() if scope else None
                facts = tuple(f("link", labels[a], labels[b], d) for (a, b), d in zip(links, signs, strict=True)) + extra
                active = [fact.args for j, fact in enumerate(facts) if not scope or j == mode or j >= 2]
                gold = propagate(active, src, observation, goal)
                events = (f(scope, mode),) if scope else ()
                member = f"{rotation}{q}" + "".join(bits)
                members[member] = Trace(facts, (*events, f("pin", src, observation)), (),
                                        {f("direction", goal): gold})
                for j, axis in enumerate(axes, start=2):
                    if member[j] == "0":
                        edges.append((member, member[:j]+"1"+member[j+1:], axis))
    return Family((task, "".join(sorted(names))), members, tuple(edges))


def story(code, trace, reverse=False):
    lang = wording(code, trace)
    headers = None
    status = []
    if len(trace.events) > 1:
        scope, _ = trace.events
        heads = [lang["usual"], lang["special"]] if scope.kind == "lamp" else lang["phase"]
        headers = [*heads, lang["always"]]
        status.append(lang[scope.kind][scope.args[0]])
    lines = []
    for i, link in enumerate(trace.facts):
        a, b, d = link.args
        if reverse:
            a, b = b, a
        sentence = lang["link"][d].format(a=label(code, a), b=label(code, b))
        lines.append(headers[i]+"\n"+sentence if headers else sentence)
    if reverse and not headers:
        lines.reverse()
    src, value = trace.events[-1].args
    return "\n".join([lang["intro"], *lines, *status, lang["pin"][value].format(a=label(code, src))])


class PanelBatch(Batch):
    def pairs(self):
        yield from super().pairs()
        # A reversal keeps every fact true, including the scope of each rule.
        first = self.cases[0]
        alt = story(first.code, self.family.members[first.member], reverse=True)
        other = replace(first, story=alt)
        validate(first.code, other.messages)
        yield Pair("mention", first, other)


def render(code, group):
    lang = wording(code, group.key[1])
    task = group.key[0]
    scope = PLANS[task][-1]
    ids = {"lamp", "light"} if scope == "lamp" else {"before", "after"} if scope else set()
    ids = frozenset(ids | {"rule"})
    cases = []
    for member, trace in group.members.items():
        (query, value), = trace.answers.items()
        turn = (lang["ask"].format(a=label(code, query.args[0])), lang["answers"][value])
        case = Case(code, group.id, group.split, task, member, story(code, trace),
                    group.key, ids, (query,), (turn,))
        if messages_of(case.text, system_lines_for(code)) != case.messages:
            raise ValueError("lossy panel chat")
        validate(code, case.messages)
        cases.append(case)
    if reserved(code).shows(Item("instruction", text="\n".join(c.text for c in cases))):
        raise ValueError(f"{code}: release probe in panel family")
    return PanelBatch(group, tuple(cases))


def batches(code, task, seed, part="train"):
    """Stream distinct complete sets, bounded by the fixed per-task quota."""
    rng = random.Random(f"panels-v1:{task}:{seed}")
    n = PLANS[task][0]
    if part == "train":
        limit = quota(task)
        used = set(VALID + PROBE)
        for i in range(limit):
            while True:
                names = rng.sample(SYMBOLS, n)
                key = "".join(sorted(names))
                if key not in used:
                    used.add(key)
                    break
            yield render(code, family(task, names, i % 2, i // 2 % 2))
    elif part in ("valid", "probe") and (task != HELD or part == "probe"):
        casts = PROBE if part == "probe" else VALID
        for i, key in enumerate(k for k in casts if len(k) == n):
            yield render(code, family(task, rng.sample(key, n), i % 2, i // 2 % 2))
    else:
        raise ValueError((task, part))
