"""Pictures and tables of the concept cards, for docs/concepts.md.

    levels.svg    rings are levels, sectors are areas, a dot is a concept
    coupling.svg  areas × areas: scenarios that say concepts of both

Both are drawn from the cards and a fixed sample of scenes, so the same
code gives the same bytes; a test fails when the files in docs/ are
out of date (`python -m nsm.concepts --draw` rewrites them). The
colours are the dataviz reference palette: one blue for what the scenes
say, greys for the rest, a sequential blue ramp for the heat map, and
their own steps for a dark page.
"""

from __future__ import annotations

import math
from collections import defaultdict
from html import escape

from nsm.concepts import Audit, Concepts, Usage

LIGHT = {"surface": "#ffffff", "plane": "#f9f9f9", "ink": "#191919", "muted": "#666666",
         "grid": "#e7e7e7", "base": "#c2c2c2", "said": "#257de0"}
DARK = {"surface": "#191919", "plane": "#0b0b0b", "ink": "#efefef", "muted": "#9c9c9c",
        "grid": "#303030", "base": "#474747", "said": "#338ced"}
RAMP_LIGHT = ["#b6d5f8", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
RAMP_DARK = ["#0f4a96", "#1b64be", "#338ced", "#84b9f3", "#b6d5f8"]
CIRCLES = {1: "the scene", 2: "the person", 3: "the people around",
           4: "cycles and the world", 5: "school basics", 6: "adult life"}

# between level rings: room for the labels where the dots are many,
# less further out, where a few planned concepts sit alone
GAPS = (64, 60, 56, 52, 40, 36, 34, 32, 30, 30, 30, 30)
LABELLED, PLAIN = 10, 5   # arc a dot takes, with its label and without
CHAR = 4.8          # width of a letter of a dot's label
TOP_GAP = 0.16      # radians left free at the top for the level numbers


def _f(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _style(extra: str = "") -> str:
    def rules(c: dict) -> str:
        return (f".surface{{fill:{c['surface']}}} .plane{{fill:{c['plane']}}} "
                f".ink{{fill:{c['ink']}}} .muted{{fill:{c['muted']}}} "
                f".grid{{stroke:{c['grid']};fill:none}} .base{{stroke:{c['base']};fill:none}} "
                f".said{{fill:{c['said']};stroke:{c['surface']}}} "
                f".explained{{fill:{c['surface']};stroke:{c['said']}}} "
                f".planned{{fill:{c['surface']};stroke:{c['muted']}}} "
                f".arc1{{stroke:{c['base']};fill:none}} .arc2{{stroke:{c['muted']};fill:none}}")
    return (f"<style>text{{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}} "
            f"{rules(LIGHT)} {extra} "
            f"@media (prefers-color-scheme: dark){{{rules(DARK)}}}</style>")


def _status(cid: str, concepts: Concepts, use: Usage) -> str:
    if use.scenes[cid]:
        return "said"
    return "planned" if concepts.cards[cid].draft else "explained"


def levels_svg(concepts: Concepts, use: Usage) -> str:
    """Concentric rings by level, sectors by area, one dot per concept."""
    rings = sorted(set(concepts.levels.values()) - {0})     # 0.5, 1, 2, …
    ring = {k: i + 1 for i, k in enumerate(rings)}
    top = rings[-1]
    cells: dict[tuple[str, float], list[str]] = defaultdict(list)
    # the cards written by hand: the book senses' 2,500 dots would bury them
    # (nsm/lexicon/senses.yaml; the tables count them)
    from nsm.lexicon import senses
    book = senses.network()
    for card in concepts.cards.values():
        if card.id not in book:
            cells[card.area, concepts.levels[card.id]].append(card.id)
    order = {"said": 0, "explained": 1, "planned": 2}
    for key, ids in cells.items():
        ids.sort(key=lambda c: (order[_status(c, concepts, use)], c))

    def width(area: str, level: float) -> float:
        return sum(PLAIN if _status(c, concepts, use) == "planned" else LABELLED
                   for c in cells.get((area, level), [])) + 4

    def radius(level: float, first: float) -> float:
        return first + sum(GAPS[:ring[level] - 1])

    areas = list(concepts.areas)
    circle_gaps = sum(1 for a, b in zip(areas, areas[1:])
                      if concepts.areas[a].circle != concepts.areas[b].circle) * 0.025
    room = 2 * math.pi - TOP_GAP - circle_gaps
    first = 80.0
    while True:                     # the smallest first ring where every dot fits
        need = {a: max(width(a, k) / radius(k, first) for k in rings) for a in areas}
        if sum(need.values()) <= room:
            break
        first += 5
    spare = (room - sum(need.values())) / len(areas)
    outer = radius(top, first)
    # how far each sector's dots and labels reach: its name goes right after
    reach = {a: max((radius(k, first) + (7 + CHAR * len(c)
                                         if _status(c, concepts, use) != "planned" else 4)
                     for (area, k), ids in cells.items() if area == a for c in ids),
                    default=first) + 12 for a in areas}
    size = int(2 * max(reach[a] + 7.4 * len(a) + 24 for a in areas))
    head = 120                      # the title and legend above the rings
    cx, cy = size / 2, size / 2 + head

    def at(r: float, a: float) -> tuple[float, float]:
        return cx + r * math.cos(a), cy + r * math.sin(a)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size + head}" '
           f'width="{size}" height="{size + head}" role="img" '
           f'aria-label="Concepts by level and area">', _style(),
           f'<rect class="surface" width="{size}" height="{size + head}"/>']
    # level rings and the primes in the middle
    core = first - 34
    out.append(f'<circle class="plane" cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(core)}"/>')
    for k in rings:
        out.append(f'<circle class="grid" cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(radius(k, first))}"/>')
    out.append(f'<text class="ink" x="{_f(cx)}" y="{_f(cy - 4)}" text-anchor="middle" '
               f'font-size="15" font-weight="600">{len(concepts.primes)} primes</text>')
    out.append(f'<text class="muted" x="{_f(cx)}" y="{_f(cy + 14)}" text-anchor="middle" '
               f'font-size="11">level 0</text>')
    start = -math.pi / 2 + TOP_GAP / 2
    for k in rings:                      # level numbers in the gap at the top
        x, y = at(radius(k, first), -math.pi / 2)
        out.append(f'<text class="muted" x="{_f(x)}" y="{_f(y + 4)}" text-anchor="middle" '
                   f'font-size="10">{k:g}</text>')

    angle = start
    spans: dict[str, tuple[float, float]] = {}
    for i, area in enumerate(areas):
        if i and concepts.areas[area].circle != concepts.areas[areas[i - 1]].circle:
            angle += 0.025
        span = need[area] + spare
        spans[area] = (angle, angle + span)
        angle += span
    for area, (a0, a1) in spans.items():
        x0, y0 = at(core, a0)
        x1, y1 = at(outer + 8, a0)
        out.append(f'<line class="grid" x1="{_f(x0)}" y1="{_f(y0)}" x2="{_f(x1)}" y2="{_f(y1)}"/>')
        for k in rings:
            ids = cells.get((area, k), [])
            r = radius(k, first)
            pad = 3 / r
            step = (a1 - a0 - 2 * pad) / max(len(ids), 1)
            for j, cid in enumerate(ids):
                a = a0 + pad + step * (j + 0.5)
                x, y = at(r, a)
                status = _status(cid, concepts, use)
                card = concepts.cards[cid]
                tip = (f"{cid} — {card.area}, level {k:g}; "
                       + (f"said in {use.scenes[cid]} of {use.total} sampled scenes"
                          if status == "said" else
                          "explained, not said yet" if status == "explained"
                          else "planned: needs " + (", ".join(card.needs) or "primes only")))
                rad = {"said": 4.5, "explained": 4, "planned": 3}[status]
                sw = {"said": 2, "explained": 2, "planned": 1.2}[status]
                out.append(f'<circle class="{status}" cx="{_f(x)}" cy="{_f(y)}" r="{rad}" '
                           f'stroke-width="{sw}"><title>{escape(tip)}</title></circle>')
                if status == "planned":
                    continue
                deg = math.degrees(a)
                flip = math.cos(a) < 0
                lx, ly = at(r + 7, a)
                rot = deg + 180 if flip else deg
                out.append(f'<text class="{"ink" if status == "said" else "muted"}" '
                           f'x="{_f(lx)}" y="{_f(ly)}" font-size="8.5" dominant-baseline="central" '
                           f'text-anchor="{"end" if flip else "start"}" '
                           f'transform="rotate({_f(rot)} {_f(lx)} {_f(ly)})">{escape(cid)}</text>')
        # the area's name, right after what the sector holds
        mid = (a0 + a1) / 2
        lx, ly = at(reach[area], mid)
        flip = math.cos(mid) < 0
        rot = math.degrees(mid) + (180 if flip else 0)
        out.append(f'<text class="ink" x="{_f(lx)}" y="{_f(ly)}" font-size="12" font-weight="600" '
                   f'dominant-baseline="central" text-anchor="{"end" if flip else "start"}" '
                   f'transform="rotate({_f(rot)} {_f(lx)} {_f(ly)})">{escape(area)}</text>')
    # target circles: an arc around the primes under each group of areas,
    # its name along the arc inside the core
    arc_r = core + 14
    for n in sorted({a.circle for a in concepts.areas.values()}):
        group = [a for a in areas if concepts.areas[a].circle == n]
        a0, a1 = spans[group[0]][0] + 0.004, spans[group[-1]][1] - 0.004
        x0, y0 = at(arc_r, a0)
        x1, y1 = at(arc_r, a1)
        large = 1 if a1 - a0 > math.pi else 0
        out.append(f'<path class="arc{1 + n % 2}" stroke-width="5" stroke-linecap="butt" '
                   f'd="M{_f(x0)} {_f(y0)} A{_f(arc_r)} {_f(arc_r)} 0 {large} 1 {_f(x1)} {_f(y1)}"/>')
        # upright on the lower half too
        mid = (a0 + a1) / 2
        tr = core - 12
        lower = math.sin(mid) > 0
        p0, p1 = (at(tr, a1), at(tr, a0)) if lower else (at(tr, a0), at(tr, a1))
        sweep = 0 if lower else 1
        out.append(f'<path id="circle{n}" fill="none" d="M{_f(p0[0])} {_f(p0[1])} '
                   f'A{_f(tr)} {_f(tr)} 0 {large} {sweep} {_f(p1[0])} {_f(p1[1])}"/>')
        out.append(f'<text class="muted" font-size="11" font-weight="600" '
                   f'dominant-baseline="central"><textPath href="#circle{n}" '
                   f'startOffset="50%" text-anchor="middle">{n}</textPath></text>')
    # legend
    lx, ly = 24, 30
    out.append(f'<text class="ink" x="{lx}" y="{ly}" font-size="16" font-weight="600">'
               f'Concepts by level and area</text>')
    out.append(f'<text class="muted" x="{lx}" y="{ly + 20}" font-size="11">rings: levels, '
               f'computed from the explications · sectors: areas</text>')
    out.append(f'<text class="muted" x="{lx}" y="{ly + 36}" font-size="11">arcs round the '
               f'primes: target circles — '
               + escape(" · ".join(f"{n} {name}" for n, name in CIRCLES.items())) + '</text>')
    for i, (status, text) in enumerate((("said", "said by the scenes"),
                                        ("explained", "explained, not said yet"),
                                        ("planned", "planned (draft needs)"))):
        y = ly + 60 + i * 18
        rad = {"said": 4.5, "explained": 4, "planned": 3}[status]
        out.append(f'<circle class="{status}" cx="{lx + 6}" cy="{y}" r="{rad}" '
                   f'stroke-width="{2 if status != "planned" else 1.2}"/>')
        n = sum(1 for c in concepts.cards if _status(c, concepts, use) == status)
        out.append(f'<text class="ink" x="{lx + 18}" y="{y}" font-size="11" '
                   f'dominant-baseline="central">{text} — {n}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def coupling_svg(concepts: Concepts, use: Usage, found: Audit) -> str:
    """Heat map: how many scenarios say concepts of both areas, a row
    counted outside its area's home packs."""
    areas = [a for a in concepts.areas if a in found.entry]
    own = {a: sum(1 for items in use.by_scenario.values()
                  if any(concepts.area_of(i) == a for i in items)) for a in areas}
    top = max([found.matrix.get((a, b), 0) for a in areas for b in areas if a != b] or [1])
    edges = [1 + (top - 1) * i / 5 for i in range(1, 5)]

    def bucket(v: int) -> int:
        return sum(1 for e in edges if v > e)

    cell, left, head = 34, 110, 110
    n = len(areas)
    width, height = left + n * cell + 24, head + n * cell + 92
    ramp = " ".join(f".h{i}{{fill:{c}}}" for i, c in enumerate(RAMP_LIGHT))
    ramp_dark = " ".join(f".h{i}{{fill:{c}}}" for i, c in enumerate(RAMP_DARK))
    text_on = (".t0,.t1,.t2{fill:#191919} .t3,.t4{fill:#ffffff} "
               "@media (prefers-color-scheme: dark){.t0,.t1{fill:#ffffff} .t2,.t3,.t4{fill:#191919}}")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" role="img" aria-label="Coupling of areas">',
           _style(f"{ramp} {text_on} @media (prefers-color-scheme: dark){{{ramp_dark}}}"),
           f'<rect class="surface" width="{width}" height="{height}"/>',
           '<text class="ink" x="16" y="26" font-size="15" font-weight="600">'
           'Scenarios that say concepts of both areas</text>',
           f'<text class="muted" x="16" y="44" font-size="11">of {len(use.by_scenario)} '
           f'scenarios, outside the home packs of the row area; the diagonal: '
           f'scenarios that say the area at all</text>']
    for i, a in enumerate(areas):
        y = head + i * cell + cell / 2
        out.append(f'<text class="ink" x="{left - 8}" y="{_f(y)}" font-size="11" '
                   f'text-anchor="end" dominant-baseline="central">{escape(a)}</text>')
        x = left + i * cell + cell / 2
        out.append(f'<text class="ink" x="{_f(x)}" y="{head - 8}" font-size="11" '
                   f'transform="rotate(-50 {_f(x)} {head - 8})">{escape(a)}</text>')
    for i, a in enumerate(areas):
        for j, b in enumerate(areas):
            x, y = left + j * cell, head + i * cell
            if a == b:
                v, cls, tcls = own[a], "plane", "muted"
                tip = f"{a}: said by {v} scenarios"
            else:
                v = found.matrix.get((a, b), 0)
                cls = f"h{bucket(v)}" if v else "surface"
                tcls = f"t{bucket(v)}" if v else "muted"
                tip = f"{a} × {b}: {v} scenarios"
            out.append(f'<rect class="{cls}" x="{x + 1}" y="{y + 1}" width="{cell - 2}" '
                       f'height="{cell - 2}" rx="3"><title>{escape(tip)}</title></rect>')
            if a == b:
                out.append(f'<rect class="base" x="{x + 1}" y="{y + 1}" width="{cell - 2}" '
                           f'height="{cell - 2}" rx="3" stroke-width="1"/>')
            out.append(f'<text class="{tcls}" x="{x + cell / 2}" y="{y + cell / 2}" '
                       f'font-size="11" text-anchor="middle" dominant-baseline="central">'
                       f'{v if v else "·"}</text>')
    # legend: the buckets of the ramp
    ly = head + n * cell + 30
    bounds = [1] + [math.floor(e) + 1 for e in edges] + [top + 1]
    out.append(f'<text class="muted" x="{left}" y="{ly - 10}" font-size="11">scenarios</text>')
    for i in range(5):
        lo, hi = bounds[i], bounds[i + 1] - 1
        x = left + i * 64
        out.append(f'<rect class="h{i}" x="{x}" y="{ly}" width="58" height="14" rx="3"/>')
        out.append(f'<text class="muted" x="{x + 29}" y="{ly + 28}" font-size="10" '
                   f'text-anchor="middle">{lo if lo >= hi else f"{lo}–{hi}"}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def tables(concepts: Concepts, use: Usage, found: Audit) -> dict[str, str]:
    """The generated parts of docs/concepts.md, by marker name."""
    status = {c: _status(c, concepts, use) for c in concepts.cards}
    rows = ["| Area | Circle | Cards | Said | Explained | Planned | Levels |",
            "|---|---|---|---|---|---|---|"]
    for area in concepts.areas.values():
        cards = [c for c in concepts.cards.values() if c.area == area.id]
        levels = [concepts.levels[c.id] for c in cards]
        count = {s: sum(1 for c in cards if status[c.id] == s)
                 for s in ("said", "explained", "planned")}
        span = (f"{min(levels):g}–{max(levels):g}" if min(levels) != max(levels)
                else f"{min(levels):g}")
        rows.append(f"| {area.id} — {area.title} | {area.circle} | {len(cards)} | "
                    f"{count['said'] or ''} | {count['explained'] or ''} | "
                    f"{count['planned'] or ''} | {span} |")
    by_level = ["| Level | Cards | Said | Sampled scenes at this level |", "|---|---|---|---|"]
    by_level.append(f"| 0 | {len(concepts.primes)} primes | | "
                    f"{use.levels[0]} ({100 * use.levels[0] / use.total:.1f}%) |")
    for k in sorted(set(concepts.levels.values()) - {0}):
        ids = [c for c, l in concepts.levels.items() if l == k]
        said = sum(1 for c in ids if status[c] == "said")
        scenes = use.levels[k]
        by_level.append(f"| {k:g} | {len(ids)} | {said or ''} | "
                        + (f"{scenes} ({100 * scenes / use.total:.1f}%)" if scenes else "") + " |")
    gaps = ["| Not said yet | Level | Said concepts that stand on it |", "|---|---|---|"]
    for need, users in sorted(found.gaps.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        gaps.append(f"| {need} | {concepts.levels[need]:g} | {', '.join(users)} |")
    one = ", ".join(f"{c} ({', '.join(sorted(use.packs[c]))})" for c in found.one_pack)
    weak = [a for a, partners in found.held.items() if len(partners) < 2]
    notes = [f"- **Said by one pack only:** {one or 'none'}.",
             f"- **Areas held from below by fewer than two areas:** {', '.join(weak) or 'none'}."]
    return {"areas": "\n".join(rows), "levels": "\n".join(by_level),
            "gaps": "\n".join(gaps), "notes": "\n".join(notes)}


def fill(doc: str, parts: dict[str, str]) -> str:
    """The doc with each `<!-- begin:NAME -->…<!-- end:NAME -->` block
    replaced by its generated part."""
    for name, body in parts.items():
        begin, end = f"<!-- begin:{name} -->", f"<!-- end:{name} -->"
        head, found, rest = doc.partition(begin)
        if not found:
            raise ValueError(f"docs/concepts.md has no {begin}")
        _, found, tail = rest.partition(end)
        if not found:
            raise ValueError(f"docs/concepts.md has no {end}")
        doc = f"{head}{begin}\n{body}\n{end}{tail}"
    return doc
