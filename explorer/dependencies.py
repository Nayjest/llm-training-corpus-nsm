"""A neighbourhood of the concept graph, grouped by the corpus's computed levels."""

from collections import defaultdict


def graph(concepts, entries, prime_names, prime_index, item, direction, depth):
    if item not in concepts.cards and item not in concepts.primes:
        raise ValueError("Choose a concept or prime ID from the list.")
    if direction not in ("needs", "users"):
        raise ValueError("Unknown direction")
    reverse = direction == "users"
    links = defaultdict(dict)

    def connect(source, target, kind):
        if reverse:
            source, target = target, source
        links[source].setdefault(target, kind)

    for card in concepts.cards.values():
        for target in card.needs:
            connect(card.id, target, "needs")
        for target in card.frames:
            connect(card.id, target, "frame")
    for prime, ids in prime_index.items():
        for cid in ids:
            connect(cid, prime, "prime")

    visible = frontier = {item}
    for _ in range(depth or len(concepts.cards) + 1):
        frontier = {node for parent in frontier for node in links[parent]} - visible
        if not frontier:
            break
        visible = visible | frontier
    edges = [(parent, child, kind) for parent in sorted(visible)
             for child, kind in links[parent].items() if child in visible]
    # Dependencies within one level get separate rows, so arrows do not run
    # through their neighbours. A frame may share the root's level.
    levels = defaultdict(lambda: defaultdict(list))
    for key in sorted(visible):
        entry = entries.get(key)
        name = entry.word if entry else (prime_names.get(key) or [key])[0]
        level = concepts.levels.get(key, 0)
        rank = concepts.depth.get(key, 0)
        levels[level][rank].append(dict(id=key, word=name, level=level,
                                        definition=" · ".join(entry.lines) if entry else key))
    groups = [dict(level=lv, count=sum(map(len, levels[lv].values())),
                   rows=[levels[lv][r] for r in sorted(levels[lv], reverse=not reverse)])
              for lv in sorted(levels, reverse=not reverse)]
    return dict(groups=groups, edges=edges, count=len(visible),
                options=sorted([*concepts.cards, *concepts.primes]))
