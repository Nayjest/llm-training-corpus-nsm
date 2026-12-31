"""Read-only web explorer: datasets, scenes, templates, checks, dictionary.

    python -m explorer                # → http://127.0.0.1:8765

Data is read from the repository on first use and kept in memory. Workshop
drafts run in a temporary directory. FastAPI lives here so `nsm/` stays standard
library only. The pages call the generator's own functions — no logic of
the generator is repeated here.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
from functools import cache, lru_cache
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from explorer import answers, blocks, books, dependencies, graph_data, guide, lesson, reference, releases
from explorer.graph_pages import FALSE_BELIEF, example_url, router as graph_router
from nsm import audit, chat, validate
from nsm.__main__ import SelectionError, build
from nsm.concepts import loaded, usage
from nsm.core import kinds, meaning, yamlio
from nsm.core.plan import PACKS
from nsm.core.realize import Language
from nsm.core.story import Ask, Library, Prop, Question, Scene, generate
from nsm.lexicon.model import TOKEN, Kind, Lexicon, Word, normalize

ROOT = Path(__file__).resolve().parent
DATASETS = ROOT.parent / "datasets"
LANGS = Language.available()
PER_PAGE = 50                     # dataset records per page
MAX_SCENES = 50                   # scenes per playground request
MAX_RECORDS = 10                  # records of a type per /generate/records request
WORD_FIELDS = ("layer", "prime", "group", "classes", "definition", "rule",
               "action", "example", "source", "also")

app = FastAPI(title="nsm explorer")
templates = Jinja2Templates(ROOT / "templates")
templates.env.globals.update(doc_url=reference.doc_url, type_doc=guide.type_doc)
templates.env.filters["blocks"] = blocks.split
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.include_router(graph_router)          # the Graph tab: graph_pages.py


@app.exception_handler(404)
def not_found(request: Request, exc: HTTPException):
    return templates.TemplateResponse(request, "notfound.html",
                                      {"langs": LANGS, "path": request.url.path,
                                       "detail": getattr(exc, "detail", "")},
                                      status_code=404)


# ---- data: loaded on first use, then cached --------------------------------
@cache
def records(lang: str) -> list[dict]:
    return yamlio.loads((DATASETS / lang / "records.yaml").read_text(encoding="utf-8"))


@cache
def stats() -> dict:
    return json.loads((DATASETS / "stats.json").read_text(encoding="utf-8"))


@cache
def language(code: str) -> Language:
    return Language.load(code)


@cache
def library(packs: tuple[str, ...] = ()) -> Library:
    return Library.load(list(packs) or None)


@cache
def lexicon() -> Lexicon:
    return Lexicon.load()


@cache
def concepts_core():
    """(Concepts, usage sample), computed once: the sample draws 40 scenes of
    every scenario, so it is not instant.
    """
    concepts = loaded()
    return concepts, usage(concepts)


@cache
def entries_by_lang() -> dict[str, dict[str, meaning.Entry]]:
    """Every defined card's word and definition lines, per language."""
    return {code: {e.id: e for e in meaning.entries(code)} for code in LANGS}


@cache
def prime_words(code: str) -> dict[str, list[str]]:
    """A prime's exponents in one language, phrases included. English reads
    concepts/english.yaml, the others their definitions.yaml (as in
    `meaning.mentions`).
    """
    if code == "en":
        records = yamlio.loads((ROOT.parent / "nsm" / "concepts" / "english.yaml")
                               .read_text(encoding="utf-8"))
    else:
        records = meaning.source(code)
    return {r["prime"]: [*r.get("words", []), *r.get("phrases", [])]
            for r in records if "prime" in r}


@cache
def prime_rows() -> list[tuple[str, str, str]]:
    """(prime, uk exponent, group) in canonical primes.tsv order."""
    rows = []
    for line in (ROOT.parent / "nsm" / "lexicon" / "sources" / "primes.tsv") \
            .read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            prime, uk, _allolexes, group = (line.split("\t") + ["", "", "", ""])[:4]
            rows.append((prime, uk, group))
    return rows


def concepts_data(lang: str = "en") -> dict:
    """The full semantic foundation in one language's words: every prime and
    concept card by computed level and area, with the said / explained /
    planned status that the sampled scenes give (`nsm.concepts.usage`, as in
    docs/concepts.md). The sample is shared across languages (concepts_core);
    switching language only changes the words shown.
    """
    from collections import Counter, defaultdict

    concepts, used = concepts_core()
    words = entries_by_lang()[lang]
    exponents = prime_words(lang)

    def status(card) -> str:
        return "planned" if card.draft else "said" if used.scenes[card.id] else "explained"

    def word(card) -> str:
        entry = words.get(card.id)
        return entry.word if entry else card.id

    def title(card) -> str:
        area = concepts.areas[card.area]
        head = f"{word(card)} ({card.id}) — {card.area} (circle {area.circle}), level {concepts.levels[card.id]}, {status(card)}"
        entry = words.get(card.id)
        if card.draft:
            body = "planned (draft, no explication yet); needs: " + ", ".join(card.needs)
        else:
            body = f"explication ({lang}): " + " · ".join(entry.lines if entry else card.explication)
            if card.needs:
                body += f" · needs {{{', '.join(card.needs)}}}"
        if concepts.deeper.get(card.id):
            body += " · deeper at level " + ", ".join(
                f"{concepts.deeper_level(d):g}" for d in concepts.deeper[card.id])
        if card.lexicon:
            body += f" · uk lexicon: {', '.join(card.lexicon)}"
        body += (f" · said in {used.scenes[card.id]} sampled scenes" if status(card) == "said"
                 else " · not said by scenes yet")
        return head + " — " + body

    primes: dict[str, list[dict]] = {}
    for prime, uk, group in prime_rows():
        shown = exponents.get(prime, [prime])
        primes.setdefault(group, []).append(
            {"prime": prime, "uk": uk, "word": shown[0], "all": shown})

    levels = []
    for level in sorted(set(concepts.levels.values()) - {0}):
        cards = [c for c in concepts.cards.values() if concepts.levels[c.id] == level]
        counts = Counter(status(c) for c in cards)
        groups: dict[str, list[dict]] = defaultdict(list)
        for card in cards:
            groups[card.area].append({"id": card.id, "word": word(card), "status": status(card),
                                      "title": title(card)})
        levels.append({
            "level": f"{level:g}", "css": str(level).replace(".", "_"), "said": counts["said"], "explained": counts["explained"],
            "planned": counts["planned"],
            "groups": [(area, concepts.areas[area].circle,
                        sorted(rows, key=lambda r: r["id"]))
                       for area, rows in sorted(groups.items(),
                                                 key=lambda kv: (concepts.areas[kv[0]].circle, kv[0]))]})
    totals = Counter(status(c) for c in concepts.cards.values())
    return {"primes": list(primes.items()), "levels": levels, "sampled": used.total, "lang": lang,
            "cards": len(concepts.cards), "said": totals["said"], "explained": totals["explained"], "planned": totals["planned"]}


@cache
def world_reverse() -> dict[str, list[str]]:
    """Concept or prime -> the world ids that say it. A card id that world.yaml
    does not list says itself (`Concepts.says`), so card ids are wid candidates too.
    """
    from collections import defaultdict

    concepts = loaded()
    rev: dict[str, list[str]] = defaultdict(list)
    for wid in [*concepts.world, *[c for c in concepts.cards if c not in concepts.world]]:
        for item in concepts.says(wid) or ():
            rev[item].append(wid)
    return {k: sorted(v) for k, v in rev.items()}


def yaml_record(path: Path, key: str, value: str) -> str | None:
    """One list record of a YAML file as written: the chunk starting at a
    `- ` line whose parsed record has key == value (the /packs pattern)."""
    if not path.exists():
        return None
    for chunk in re.split(r"(?m)(?=^- )", path.read_text(encoding="utf-8")):
        parsed = yamlio.loads(chunk)
        if parsed and parsed[0].get(key) == value:
            return chunk.strip()
    return None


@cache
def prime_pattern(lang: str):
    """(regex, word->prime) for linking prime exponents in definition lines:
    every exponent form of the language, longest first, first prime wins."""
    mapping: dict[str, str] = {}
    for prime, forms in prime_words(lang).items():
        for form in forms:
            mapping.setdefault(form.lower(), prime)
    if not mapping:
        return None, mapping
    pattern = re.compile(r"(?<![\w'])(?:"
                         + "|".join(sorted((re.escape(w) for w in mapping), key=len, reverse=True))
                         + r")(?![\w'])", re.I)
    return pattern, mapping


def prime_linked(text: str, lang: str) -> Markup:
    pattern, mapping = prime_pattern(lang)
    if pattern is None:
        return escape(text)
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(escape(text[last:m.start()]))
        out.append(Markup('<a href="/concepts/%s?lang=%s">%s</a>')
                   % (quote(mapping[m.group(0).lower()], safe=""), lang, escape(m.group(0))))
        last = m.end()
    out.append(escape(text[last:]))
    return Markup("").join(out)


def linked(line: str, lang: str) -> Markup:
    """A definition line as HTML: {molecules} and prime exponents become links
    to their pages in the same language, the rest is escaped text."""
    out, last = [], 0
    for m in meaning.BRACE.finditer(line):
        out.append(prime_linked(line[last:m.start()], lang))
        shown, cid = (m.group(1).split(":", 1) + [m.group(1).split(":")[-1].strip()])[:2] \
            if ":" in m.group(1) else (m.group(1), m.group(1).strip())
        out.append(Markup('<a href="/concepts/%s?lang=%s">%s</a>')
                   % (quote(cid.strip(), safe=""), lang, escape(shown)))
        last = m.end()
    out.append(prime_linked(line[last:], lang))
    return Markup("").join(out)


@cache
def cards_by_prime() -> dict[str, list[str]]:
    """Prime -> cards whose (English) explication uses that prime, outside braces."""
    from collections import defaultdict

    concepts = loaded()
    pattern, mapping = prime_pattern("en")
    found: dict[str, list[str]] = defaultdict(list)
    if pattern:
        for card in concepts.cards.values():
            if card.draft:
                continue
            text = " ".join(meaning.BRACE.sub(" ", line) for line in card.explication)
            for prime in {mapping[m.group(0).lower()] for m in pattern.finditer(text)}:
                found[prime].append(card.id)
    return {p: sorted(ids, key=lambda cid: (concepts.levels[cid], cid)) for p, ids in found.items()}


def concept_detail(item: str, lang: str) -> dict:
    """Everything aggregated about one prime or card, in one language's words:
    words in all languages, the explanation with molecule links, what it
    needs, what needs it, the packs and scenarios that say it, its uk
    lexicon lemmas. Raises HTTPException(404) for an unknown item.
    """
    concepts, used = concepts_core()
    all_words = entries_by_lang()
    uk_of = {prime: (uk, group) for prime, uk, group in prime_rows()}
    base = {"lang": lang, "item": item,
            "words_all": [(code, all_words[code].get(item)) for code in LANGS]}

    def chips(ids) -> list[dict]:
        return [{"id": i, "word": (all_words[lang].get(i).word if all_words[lang].get(i) else i)}
                for i in ids]

    def usage_of(key: str) -> dict:
        # the sample also counts record kinds as pseudo-scenarios (arithmetic:add):
        # real packs and scenarios get their own links, the kinds link to Datasets by type
        lib = library()
        return {"scenes": used.scenes[key],
                "packs": sorted(p for p in used.packs[key] if p in lib.packs),
                "kinds": sorted(p for p in used.packs[key] if p not in lib.packs),
                "scenarios": sorted(s for s in used.scenarios[key] if s in lib.scenarios)}

    def saying(key: str) -> dict:
        """Pack actions and grammar templates that say this item, through the
        world ids that say it (world_reverse)."""
        wids = set(world_reverse().get(key, []))
        templates = language(lang).templates
        preds = []
        for wid in sorted(wids):
            if wid in templates:
                text = templates[wid]
                text = text if isinstance(text, str) else next(iter(text), "")
                preds.append({"pred": wid, "preview": (text[:140] + "…") if len(text) > 140 else text})
        actions = []
        for name, act in sorted(library().actions.items()):
            via = sorted({act.say, *(e.pred for e in act.entails)} & wids)
            if via:
                actions.append({"name": name, "via": ", ".join(via)})
        return {"actions": actions, "templates": preds}

    def example_for(key: str) -> dict | None:
        """One telling of the first real scenario that says this item, drawn
        with a seed from the item so the page is stable. None when no story
        scenario says it (record kinds only, or not said yet)."""
        lib = library()
        for name in sorted(s for s in used.scenarios[key] if s in lib.scenarios):
            if not language(lang).supports(lib.scenarios[name], lib.actions):
                continue
            try:
                scene = generate(lib, random.Random(f"concept:{key}:{name}"), name)
                text = language(lang).render(scene, rng=random.Random(f"concept:{key}:{name}:render"))
            except Exception:
                continue
            return {"scenario": name, "text": text}
        return None

    def together(key: str, n: int = 12) -> list[dict]:
        """Concepts and primes said in the same sampled scenes as this item,
        most often first (from the sample's per-scenario item sets)."""
        from collections import Counter

        co: Counter = Counter()
        for items in used.by_scenario.values():
            if key in items:
                co.update(i for i in items if i != key)
        out = []
        for cid, cnt in sorted(co.items(), key=lambda kv: (-kv[1], kv[0]))[:n]:
            entry = all_words[lang].get(cid)
            word = entry.word if entry else prime_words(lang).get(cid, [cid])[0]
            out.append({"id": cid, "word": word, "count": cnt})
        return out

    def sources_for_prime(key: str) -> list[tuple[str, str]]:
        out = []
        tsv = ROOT.parent / "nsm" / "lexicon" / "sources" / "primes.tsv"
        line = next((ln for ln in tsv.read_text(encoding="utf-8").splitlines()
                     if ln.startswith(key + "\t")), None)
        if line:
            out.append(("nsm/lexicon/sources/primes.tsv", line))
        for path, rel in [(ROOT.parent / "nsm" / "concepts" / "english.yaml", "nsm/concepts/english.yaml"),
                          (ROOT.parent / "nsm" / "langs" / lang / "definitions.yaml",
                           f"nsm/langs/{lang}/definitions.yaml")]:
            chunk = yaml_record(path, "prime", key)
            if chunk:
                out.append((rel, chunk))
        return out

    def sources_for_card(card) -> list[tuple[str, str]]:
        out = []
        candidates = [
            (ROOT.parent / "nsm" / "concepts" / f"{card.area}.yaml", f"nsm/concepts/{card.area}.yaml", "id", card.id),
            (ROOT.parent / "nsm" / "langs" / lang / "definitions.yaml", f"nsm/langs/{lang}/definitions.yaml", "id", card.id),
            (ROOT.parent / "nsm" / "langs" / lang / "molecules.yaml", f"nsm/langs/{lang}/molecules.yaml", "key", card.id),
            (ROOT.parent / "nsm" / "langs" / lang / "molecules.yaml", f"nsm/langs/{lang}/molecules.yaml", "action", card.id),
        ]
        for path, rel, key, value in candidates:
            chunk = yaml_record(path, key, value)
            if chunk and all(chunk != c for _, c in out):
                out.append((rel, chunk))
        objects = ROOT.parent / "nsm" / "core" / "objects.yaml"
        line = next((ln for ln in objects.read_text(encoding="utf-8").splitlines()
                     if ln.startswith(f"- {{object: {card.id},") or ln.startswith(f"- {{object: {card.id}}}")), None)
        if line:
            out.append(("nsm/core/objects.yaml", line.strip()))
        return out

    if item in concepts.primes:
        uk, group = uk_of[item]
        siblings = [{"id": p, "word": prime_words(lang).get(p, [p])[0]}
                    for p, _uk, g in prime_rows() if g == group and p != item]
        return {**base, "kind": "prime", "group": group, "uk": uk,
                "exponents": [(code, prime_words(code).get(item, [])) for code in LANGS],
                "lexicon": sorted(w.lemma for w in lexicon().words.values()
                                  if w.kind is Kind.PRIME and w.prime == item),
                "siblings": siblings, "siblings_title": f"Same prime group — {group}",
                "sources": sources_for_prime(item),
                "cards_using": chips(cards_by_prime().get(item, [])),
                "example": example_for(item),
                "together": together(item),
                **usage_of(item), **saying(item)}

    card = concepts.cards.get(item)
    if card is None:
        raise HTTPException(404, f"no prime or concept card «{item}»")
    area = concepts.areas[card.area]
    entry = all_words[lang].get(item)
    needed_by = concepts.needed_by().get(item, [])
    level_of = lambda cid: concepts.levels.get(cid, 0)  # noqa: E731
    siblings = [{"id": c.id, "word": (all_words[lang].get(c.id).word if all_words[lang].get(c.id) else c.id),
                 "level": concepts.levels[c.id]}
                for c in sorted((c for c in concepts.cards.values()
                                 if c.area == card.area and c.id != item),
                                key=lambda c: (concepts.levels[c.id], c.id))]
    nb = concepts.needed_by()
    closure: set[str] = set()
    stack = [item]
    while stack:
        for nxt in nb.get(stack.pop(), ()):
            if nxt not in closure:
                closure.add(nxt)
                stack.append(nxt)
    closure_chips = [{"id": c, "word": (all_words[lang].get(c).word if all_words[lang].get(c) else c),
                      "level": concepts.levels[c]}
                     for c in sorted(closure, key=lambda c: (concepts.levels[c], c))]
    closure_said = sum(1 for c in closure if used.scenes[c])
    item_status = "planned" if card.draft else "said" if used.scenes[item] else "explained"
    return {**base, "kind": "card", "card": card, "entry": entry,
            "siblings": siblings, "siblings_title": f"Same area — {card.area}",
            "sources": sources_for_card(card),
            "level": concepts.levels[item], "area_circle": area.circle,
            "circle_title": area.title,
            "status": "planned" if card.draft else "said" if used.scenes[item] else "explained",
            "lines": [linked(line, lang) for line in (entry.lines if entry else ())],
            "english_lines": [linked(line, lang) for line in card.explication],
            "deeper": deeper_of(concepts, item, lang, chips),
            "needs": chips(sorted(card.needs, key=lambda cid: (level_of(cid), cid))),
            "frames": chips(sorted(card.frames, key=lambda cid: (level_of(cid), cid))),
            "needed_by": chips(sorted(needed_by, key=lambda cid: (level_of(cid), cid))),
            "closure": closure_chips, "closure_said": closure_said,
            "foundation": item_status != "said" and closure_said > 0,
            "example": example_for(item),
            "together": together(item),
            **usage_of(item), **saying(item)}


def deeper_of(concepts, item: str, lang: str, chips) -> list[dict]:
    """The card's deeper definitions (`deeper:` records): each said again
    with higher cards, at the level of the highest card it names, in this
    language's words and, outside English, in the canonical English."""
    said = meaning.deeper_lines(lang).get(item, [])
    found = []
    for n, d in enumerate(concepts.deeper.get(item, ())):
        lines = said[n] if n < len(said) else ()
        found.append({"level": f"{concepts.deeper_level(d):g}",
                      "needs": chips(d.needs),
                      "lines": [linked(line, lang) for line in lines],
                      "english_lines": [linked(line, "en") for line in d.explication]})
    return found


@cache
def pack_sources() -> list[dict]:
    """Every pack with its records, each next to its own source text.

    The source is shown as written, comments included, because that is
    what one edits; the parsed record only feeds the summary line.
    """
    packs = []
    for path in sorted(PACKS.glob("*.yaml")):
        chunks = re.split(r"\n\s*\n(?=(?:#.*\n)*- )", path.read_text(encoding="utf-8"))
        entries = [(parsed[0], chunk.strip()) for chunk in chunks
                   if (parsed := yamlio.loads(chunk))]
        packs.append({"name": path.stem,
                      "about": next((r["about"] for r, _ in entries if "about" in r), ""),
                      "docs": next((r["docs"] for r, _ in entries if "docs" in r), ""),
                      "actions": [e for e in entries if "action" in e[0]],
                      "scenarios": [e for e in entries if "scenario" in e[0]]})
    return packs


# ---- helpers ---------------------------------------------------------------
def show(request: Request, name: str, **context):
    return templates.TemplateResponse(request, name, {"langs": LANGS, **context})


def known(lang: str) -> None:
    # the code becomes a path under datasets/, so only known ones pass
    if lang not in LANGS:
        raise HTTPException(404, f"no language «{lang}», only {', '.join(LANGS)}")


def tags_of(record: dict) -> list[str]:
    """A record's `tags` (records.yaml, open to every type); none in older releases."""
    tags = record.get("tags") or []
    return [tags] if isinstance(tags, str) else list(tags)


def messages(text: str, lang: str) -> list[dict]:
    """A record's chat view, as training reads it (`nsm.chat.messages_of`)."""
    systems = (chat.system_lines_for(lang),) if hasattr(chat, "system_lines_for") else ()
    return chat.messages_of(text, *systems)


def mark(text: str, pattern: re.Pattern | None, keep=lambda found: True) -> Markup:
    """The text as HTML, with the matches of `pattern` that `keep` accepts marked.

    Pieces are escaped one by one, so a search for «<» cannot break the page.
    """
    out, last = [], 0
    for m in pattern.finditer(text) if pattern else ():
        if m.end() > m.start() and keep(m.group()):
            out += [escape(text[last:m.start()]), Markup("<mark>%s</mark>") % m.group()]
            last = m.end()
    return Markup("").join([*out, escape(text[last:])])


def proposition(p: Prop) -> str:
    """`so give(agent=A, recipient=B, patient=X)`: a scene line before any language."""
    args = ", ".join(f"{role}={e.key}" for role, e in p.args.items())
    return " ".join(filter(None, [p.link, f"{p.pred}({args})",
                                  "" if p.tense == "past" else p.tense]))


def question(q: Question) -> str:
    answer = (proposition(q.cause) if q.cause else q.entity.key if q.entity
              else ("good" if q.good else "bad") if q.kind is Ask.FEEL
              else "yes" if q.yes else "no")
    return f"{q.kind.value}: {proposition(q.about)} → {answer}"


def cast(scene: Scene, lang: Language) -> str:
    """Who the scene keys stand for, in the first chosen language; a skill
    («читати») by its infinitive, since it has no nominative."""
    seen = {e.key: e for p in scene.props for e in p.args.values()}
    return ", ".join(f"{key}={lang.word(e).get('inf') or lang.noun(e, 'nom')}"
                     for key, e in sorted(seen.items()))


def card(word: Word) -> list[tuple[str, str]]:
    rows = [("kind", word.kind.value)]
    for name in WORD_FIELDS:
        value = getattr(word, name)
        if value or value == 0:
            rows.append((name, ", ".join(sorted(value))
                         if isinstance(value, (frozenset, tuple)) else str(value)))
    return rows


# ---- pages -----------------------------------------------------------------
@app.get("/releases")
def releases_page(request: Request, before: str = "", after: str = "", lang: str = "uk",
                  kind: str = "", page: int = 1):
    try:
        data = releases.compare(before, after, lang, kind, page)
        data["notes"] = [(v, reference.render_text("datasets/CHANGELOG.md", note)[0])
                         for v, note in data.get("notes", ())]
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (OSError, subprocess.SubprocessError):
        data = {"versions": {}, "unavailable": True}
    return show(request, "releases.html", current_cards=loaded().cards, **data)


@app.get("/dependencies")
def dependency_page(request: Request, item: str = "country", lang: str = "uk",
                    direction: str = "needs", depth: int = Query(2, ge=0, le=6),
                    primes: bool = False):
    known(lang)
    item = item.strip()
    include = primes or item in loaded().primes
    try:
        data = dependencies.graph(loaded(), entries_by_lang()[lang], prime_words(lang),
                                  cards_by_prime() if include else {}, item, direction, depth)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return show(request, "dependencies.html", item=item, lang=lang, direction=direction,
                depth=depth, primes=include, **data)


@app.get("/learn")
def learn_page(request: Request, base: str = "hide_find", lang: str = "uk",
               source: str | None = Query(None, max_length=6000), seed: int = 7):
    known(lang)
    if base not in lesson.STARTERS:
        raise HTTPException(404, "Unknown starter scenario")
    lib = library()
    result = {}
    if source is not None:
        result = lesson.try_story(source, seed, lib, language(lang))
        if scene := result.get("scene"):
            result.update(props=[proposition(p) for p in scene.props],
                          questions=[question(q) for q in scene.questions])
    return show(request, "learn.html", lang=lang, seed=seed, base=base, starters=lesson.STARTERS,
                source=lesson.starter(base) if source is None else source,
                actions=lib.actions, objects=sorted(lib.objects), result=result)


@app.get("/answers")
def answers_page(request: Request, mode: str = "", a: str = "", b: str = "", lang: str = "uk",
                 case: str = "", skill: str = "", outcome: str = "", page: int = 1):
    try:
        data = answers.compare(mode, a, b, lang, case, skill, outcome, page)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return show(request, "answers.html", **data)


@app.get("/guide")
def guide_page(request: Request, lang: str = "uk"):
    known(lang)
    data = stats()
    types = data["languages"][lang]["types"]
    return show(request, "guide.html", data=data, lang=lang, bench_langs=guide.case_languages(),
                record_types=guide.record_types(data["languages"], library().scenarios),
                proof_url=example_url(FALSE_BELIEF),
                featured=[k for k in guide.FEATURED if k in types],
                documents=sorted(reference.documents()))


@app.get("/read/{path:path}")
def read_page(request: Request, path: str):
    if path not in reference.documents():
        raise HTTPException(404, "no such document")
    content, headings = reference.render(path)
    return show(request, "read.html", path=path, content=content, headings=headings)


@app.get("/figure/{path:path}")
def figure(path: str):
    if path not in reference.figures():
        raise HTTPException(404, "no such diagram")
    return FileResponse(reference.figures()[path], headers={"Content-Security-Policy": "sandbox"})


@app.get("/civilisation_books", include_in_schema=False)
@app.get("/civilization_books", include_in_schema=False)
@app.get("/books")
def books_page(request: Request, lang: str = "", group: str = "", q: str = "", page: int = 1):
    return show(request, "books.html", lang=lang, group=group, q=q,
                **books.overview(q, lang, group, page))


@app.get("/books/{document_id}")
def book_page(request: Request, document_id: str, window: int = 0):
    data = books.edition(document_id, window)
    if data is None:
        raise HTTPException(404, "no such edition or sample window")
    return show(request, "book.html", **data)


@app.get("/vocabulary")
def vocabulary_page(request: Request, lang: str = "uk"):
    """Link the vocabulary exercises to their selected senses and local headwords."""
    from nsm.core import words

    known(lang)
    if hasattr(words, "headwords"):
        from nsm.book_coverage import ranked
        senses = ranked()
        names = words.headwords(language(lang))
        ranked_list = True
    elif hasattr(words, "choices"):
        # Earlier releases have the word-choice groups, before the ranked index.
        senses = {key: key for group in words.choices() for key in group}
        names = {e.id: e.word for e in meaning.entries(lang)}
        ranked_list = False
    else:
        senses, names, ranked_list = {}, {}, False
    rows = [(key, names.get(key, key), sense, loaded().levels.get(sense, 0))
            for key, sense in senses.items()]
    return show(request, "vocabulary.html", lang=lang, rows=rows, ranked=ranked_list)


@app.get("/bench")
def bench_page(request: Request, lang: str = "uk", skill: str = "", kind: str = ""):
    known(lang)
    return show(request, "bench.html", lang=lang, skill=skill, kind=kind, archives=answers.archives(),
                types=stats()["languages"][lang]["types"], **guide.benchmarks(lang, skill, kind))


@app.get("/training")
def training_page(request: Request, version: str = "", model: str = ""):
    return show(request, "training.html", version=version, model=model, archives=answers.archives(),
                **guide.training(version, model))


@app.get("/docs/{path:path}")
def doc_page(path: str):
    """A documentation page from docs/ (the `docs:` field of a pack
    header, or a record type's page), read as markdown text."""
    target = reference.documents().get("docs/" + path)
    if target is None:
        raise HTTPException(status_code=404, detail="no such document")
    return PlainTextResponse(target.read_text(encoding="utf-8"),
                             media_type="text/markdown; charset=utf-8")


@app.get("/")
def datasets(request: Request, lang: str = "uk", kind: str = "", split: str = "",
             word: str = "", tag: str = "", q: str = "", regex: bool = False, page: int = 1):
    known(lang)
    pattern, error = None, ""
    try:
        pattern = re.compile(q if regex else re.escape(q), re.I) if q else None
    except re.error as e:
        error = f"bad regex: {e}"
    found = [] if error else [
        r for r in records(lang)
        if (not kind or r["type"] == kind) and (not split or r["split"] == split)
        and (not word or r.get("word") == word)
        and (not tag or tag in tags_of(r))
        and (not pattern or pattern.search(r["text"]))]
    pages = max(1, -(-len(found) // PER_PAGE))
    page = min(max(page, 1), pages)
    shown = found[(page - 1) * PER_PAGE:page * PER_PAGE]
    scenarios = library().scenarios
    return show(request, "datasets.html", lang=lang, kind=kind, split=split,
                word=word, q=q, regex=regex, error=error, total=len(found),
                page=page, pages=pages, info=stats()["languages"][lang],
                words=sorted({r["word"] for r in records(lang) if "word" in r}),
                tag=tag, tags=sorted({t for r in records(lang) if not kind or r["type"] == kind
                                      for t in tags_of(r)}),
                generated=kinds.RECORDS,
                scenarios=scenarios, version=stats()["version"],
                related=kind and any(kind in case.get("related", []) for case in guide.cases(lang)),
                rows=[(r, mark(r["text"], pattern), messages(r["text"], lang)) for r in shown])


@app.get("/generate")
def playground(request: Request, lang: list[str] = Query([]), scenario: str = "",
               packs: list[str] = Query([]), seed: str = "", n: int = 3):
    codes = [c for c in LANGS if c in lang] or LANGS
    chosen = tuple(p for p in library().packs if p in packs)
    lib = library(chosen)
    number = int(seed) if seed.strip().isdigit() else random.randrange(10 ** 6)
    n = min(max(n, 1), MAX_SCENES)
    pool =[name for name, s in lib.scenarios.items()
            if all(language(c).supports(s, lib.actions) for c in codes)]
    if scenario:
        pool = [scenario] if scenario in pool else []
    rng = random.Random(number)
    scenes = []
    for i in range(n if pool else 0):
        scene = generate(lib, rng, rng.choice(pool))
        # every language renders with its own generator, so adding or
        # removing a language leaves the other columns as they were
        scenes.append({"pattern": scene.pattern,
                       "texts": {c: language(c).render(scene, rng=random.Random(f"{number}:{i}"))
                                 for c in codes},
                       "props": [proposition(p) for p in scene.props],
                       "questions": [question(q) for q in scene.questions],
                       "cast": cast(scene, language(codes[0]))})
    return show(request, "generate.html", codes=codes, scenario=scenario, n=n,
                seed=number, chosen=chosen, all_packs=library().packs,
                scenarios=sorted(library().scenarios), scenes=scenes)


@app.get("/generate/contrast")
def contrast_page(request: Request, lang: str = "uk", domain: str = "transfer",
                  split: str = "train", seed: int = 7):
    from nsm.contrast import extra_pairs, selected
    from nsm.core.contrast import DOMAINS, SPLITS, binding, journal, panels, stream
    known(lang)
    domains = (*DOMAINS, "journal", *panels.TRAIN, *binding.TASKS)
    if split == "probe":
        domains = (*domains, panels.HELD)
    if domain not in domains or split not in SPLITS:
        raise HTTPException(404, "Unknown contrast domain or split")
    if domain == "journal":
        batches = journal.journals(lang, seed, split)
    elif domain in panels.PLANS:
        batches = panels.batches(lang, domain, seed, split)
    elif domain in binding.TASKS:
        batches = binding.batches(lang, domain, seed, split)
    else:
        batches = stream(lang, domain, seed, split)
    batch = next(batches, None)
    if batch is None:
        raise HTTPException(404, "No available family for this selection")
    return show(request, "contrast.html", lang=lang, domains=domains, domain=domain, splits=SPLITS,
                split=split, seed=seed, family=batch.family.id, pairs=[*selected(batch), *extra_pairs(batch)],
                conversations=[case for case in batch.cases if len(case.turns) > 1])


@lru_cache(maxsize=256)
def drawn(kind: str, code: str, seed: int, n: int) -> tuple[tuple, str]:
    """The first `n` records of a type in one language, as `python -m nsm
    --types <kind> --each <n> --seed <seed>` draws them, or why there are none."""
    try:
        items = build([kind], code, n, 99, seed, each=n, loaded=(language(code), library(), None))
    except SelectionError as error:
        return (), str(error)
    return tuple(items), ""


@lru_cache(maxsize=64)
def verdict(kind: str, code: str, seed: int) -> tuple[str, ...]:
    """What `python -m nsm.validate --lang <code> --scenario <kind>` finds:
    the type's own check, over all its records in the language."""
    return tuple(validate.CHECKS[kind](language(code), library(), seed))


@app.get("/generate/records")
def records_page(request: Request, kind: str = Query(kinds.RECORDS[0], alias="type"),
                 lang: list[str] = Query([]), seed: str = "", n: int = 3, check: bool = False):
    """Any record type that is no story, drawn in each chosen language side by side."""
    if kind not in kinds.RECORDS:
        raise HTTPException(404, f"no record type «{kind}»")
    codes = [c for c in LANGS if c in lang] or LANGS
    number = int(seed) if seed.strip().isdigit() else random.randrange(10 ** 6)
    n = min(max(n, 1), MAX_RECORDS)
    columns = {c: drawn(kind, c, number, n) for c in codes}
    rows = [[(c, items[i] if i < len(items) else None,
              messages(items[i].text, c) if i < len(items) else [])
             for c, (items, _) in columns.items()]
            for i in range(max(len(items) for items, _ in columns.values()))]
    return show(request, "generate_records.html", kind=kind, kinds=kinds.RECORDS, codes=codes,
                seed=number, n=n, check=check, rows=rows,
                missing={c: why or "no records" for c, (items, why) in columns.items() if not items},
                findings={c: verdict(kind, c, number) for c in codes} if check else {})


@app.get("/packs")
def packs(request: Request):
    lib = library()
    support = {name: [c for c in LANGS if language(c).supports(s, lib.actions)]
               for name, s in lib.scenarios.items()}
    return show(request, "packs.html", packs=pack_sources(), support=support)


@app.get("/grammar")
def grammar(request: Request):
    """Templates, questions and answers of every language, row by row."""
    tables = [{**language(c).templates,
               **{f"question {k}": v for k, v in language(c).questions.items()},
               **{f"answer {k}": v for k, v in language(c).answers.items()}}
              for c in LANGS]
    preds = dict.fromkeys(p for table in tables for p in table)   # file order
    rows = [(pred, [[t] if isinstance(t := table.get(pred, []), str) else t
                    for table in tables]) for pred in preds]
    concepts = loaded()
    by_pred: dict[str, list[str]] = {}
    for item, wids in world_reverse().items():
        for wid in wids:
            by_pred.setdefault(wid, []).append(item)
    level_of = lambda cid: concepts.levels.get(cid, 0)  # noqa: E731
    return show(request, "grammar.html", rows=rows,
                concepts_by_pred={p: sorted(ids, key=lambda cid: (level_of(cid), cid))
                                  for p, ids in by_pred.items()})


@app.get("/concepts")
def concepts_page(request: Request, lang: str = "en"):
    known(lang)
    return show(request, "concepts.html", **concepts_data(lang))


@app.get("/concepts/{item:path}")
def concept_page(request: Request, item: str, lang: str = "en"):
    known(lang)
    return show(request, "concept.html", **concept_detail(item, lang), in_graph=graph_data.has_card(item))


@app.get("/checks")
def checks(request: Request, run: str = ""):
    results: dict[str, list[str]] = {}
    if run == "audit":
        results = {c: audit.check(c) for c in LANGS}
    elif run == "validate":
        lib, shared = library(), {}
        results = {c: [f"{name}: {finding}" for name, s in lib.scenarios.items()
                       if language(c).supports(s, lib.actions)
                       for finding in validate.check(language(c), lib, name, 0, shared)]
                   for c in LANGS}
    elif run == "closure":
        results = {"uk": [f"no paradigm: {w}" for w in lexicon().without_forms()]}
    return show(request, "checks.html", run=run, results=results)


@cache
def lemma_cards() -> dict[str, str]:
    """Ukrainian lexicon lemma -> concept card id, for words a card claims."""
    concepts = loaded()
    return {lemma: c.id for c in concepts.cards.values() for lemma in c.lexicon}


@cache
def prime_order() -> dict[str, int]:
    return {prime: i for i, prime in enumerate(loaded().primes)}


@app.get("/dictionary")
def dictionary(request: Request, word: str = "", text: str | None = None, layer: int = 0):
    lex = lexicon()
    found = sorted(lex.by_form.get(normalize(word.strip()), ()))
    max_layer = max(w.layer for w in lex.words.values())
    layer_error = "" if 0 <= layer <= max_layer else f"no such layer: the dictionary has layers 0–{max_layer}"
    outside = lex.check(text, layer) if text and not layer_error else []
    order = prime_order()
    prime_groups: dict[str, list] = {}
    for w in sorted(lex.of_kind(Kind.PRIME), key=lambda w: order.get(w.prime, 999)):
        prime_groups.setdefault(w.group, []).append(w)
    return show(request, "dictionary.html", word=word, text=text or "", layer=layer,
                checked=text is not None, layer_error=layer_error, lemma_card=lemma_cards(),
                cards=[(lex.words[lemma], card(lex.words[lemma])) for lemma in found],
                outside=outside,
                marked=mark(text or "", TOKEN, lambda token: normalize(token) in outside),
                layers=range(max_layer + 1),
                kinds={k.value: sorted(w.lemma for w in lex.of_kind(k)) for k in Kind},
                prime_groups=list(prime_groups.items()),
                molecules_by_layer=[(lv, sorted(w.lemma for w in lex.at_layer(lv)))
                                    for lv in range(max_layer + 1)],
                lemmas=sorted(lex.words))
