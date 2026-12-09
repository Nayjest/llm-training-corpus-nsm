"""python -m nsm.concepts [--audit] [--draw] — see nsm/concepts/__init__.py."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from nsm.concepts import K, Concepts, audit, release_counts, usage

DOCS = Path(__file__).resolve().parents[2] / "docs"
PICTURES = {"levels.svg": "levels_svg", "coupling.svg": "coupling_svg"}


def outputs(concepts, use, found) -> dict[Path, str]:
    """Every file `--draw` writes, with its text."""
    from nsm.concepts import draw
    doc = DOCS / "concepts.md"
    return {DOCS / "img" / "levels.svg": draw.levels_svg(concepts, use),
            DOCS / "img" / "coupling.svg": draw.coupling_svg(concepts, use, found),
            doc: draw.fill(doc.read_text(encoding="utf-8"), draw.tables(concepts, use, found))}


def problems(concepts: Concepts, use) -> list[str]:
    return (concepts.errors + concepts.check_lexicon()
            + [f"world id «{wid}» (scenarios {', '.join(sorted(where))}) has no card "
               f"and no line in world.yaml" for wid, where in sorted(use.unknown.items())])


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audit", action="store_true", help="coupling of areas and packs")
    ap.add_argument("--draw", action="store_true", help="rewrite the pictures and docs/concepts.md")
    a = ap.parse_args()

    concepts = Concepts.load()
    use = usage(concepts)
    errors = problems(concepts, use)
    for e in errors:
        print("ERROR", e)
    if errors:
        sys.exit(1)
    found = audit(concepts, use)
    status = Counter("said" if use.scenes[c] else "planned" if card.draft else "explained"
                     for c, card in concepts.cards.items())
    print(f"{len(concepts.cards)} cards in {len(concepts.areas)} areas: "
          f"{status['said']} said, {status['explained']} explained, {status['planned']} planned")
    levels = Counter(concepts.levels.values())
    print("cards per level: " + ", ".join(f"{k}: {levels[k]}" for k in sorted(levels)))
    print(f"sampled scenes per level ({use.total}): "
          + ", ".join(f"{k}: {n}" for k, n in sorted(use.levels.items())))
    if a.audit:
        print("\nareas held from below (partners entering at the same or a lower level, "
              "through scenarios outside the area's home packs):")
        for area, partners in found.held.items():
            mark = "" if len(partners) >= 2 else "   <- fewer than two"
            print(f"  {area} (level {found.entry[area]}, home {', '.join(found.home[area])}): "
                  f"{', '.join(partners) or '—'}{mark}")
        print("\nsaid by one pack only: " + (", ".join(
            f"{c} ({', '.join(sorted(use.packs[c]))})" for c in found.one_pack) or "none"))
        said = release_counts("en")
        rare = sorted((n, c) for c, n in said.items() if c in found.said and n < K)
        print(f"\nsaid in fewer than {K} en train records outside definitions "
              f"({len(rare)} of {sum(1 for c in said if c in found.said)} defined said cards): "
              + (", ".join(f"{c} ({n})" for n, c in rare) or "none"))
        print("\nnot said, but said concepts stand on them:")
        for need, users in sorted(found.gaps.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            print(f"  {need} (level {concepts.levels[need]}): {', '.join(users)}")
    if a.draw:
        for path, text in outputs(concepts, use, found).items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            print("wrote", path.relative_to(DOCS.parent))


if __name__ == "__main__":
    main()
