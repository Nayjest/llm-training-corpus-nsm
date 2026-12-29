"""Local documentation with navigable headings, tables, diagrams and relative links."""

from __future__ import annotations

import posixpath
import re
from functools import cache
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt
from markupsafe import Markup

from explorer import books

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/Nayjest/llm-training-corpus-nsm"
PATTERNS = ("README.md", "PRINCIPLES.md", "THIRD-PARTY.md", "docs/*.md", "docs/proposals/*.md",
            "datasets/*.md", "graph/*.md", "bench/README.md", "bench/books/*.md",
            "training/*.md", "training/*/README.md",
            "training/paper/*.md", "training/paper/tables/*.md", "training/foundations/*.md",
            "training/skills_over_text/*.md",
            "experiments/*.md", "experiments/*/*.md", "experiments/*/results/summary.md",
            "graph/scenarios/*/README.md", "tools/names/SOURCES.md", "civilization_books/*.md",
            "civilization_books/revision/REPORT.md", "tiny_nsm_ua/README.md")


@cache
def documents() -> dict[str, Path]:
    return {p.relative_to(ROOT).as_posix(): p for pattern in PATTERNS for p in ROOT.glob(pattern)
            if p.is_file() and p.resolve().is_relative_to(ROOT)}


def doc_url(path: str) -> str:
    file, _, anchor = path.partition("#")
    if file not in documents():
        return ""
    return "/read/" + quote(file) + ("#" + quote(anchor) if anchor else "")


@cache
def figures() -> dict[str, Path]:
    return {p.relative_to(ROOT).as_posix(): p
            for pattern in ("docs/img/*", "training/*/img/*", "experiments/*/img/*")
            for p in ROOT.glob(pattern)
            if p.suffix in (".svg", ".png", ".jpg") and p.is_file() and p.resolve().is_relative_to(ROOT)}


def resolve_link(file: str, link: str, image: bool) -> str:
    url = urlsplit(link)
    if url.scheme or url.netloc:
        return link if not image and url.scheme in ("https", "http", "mailto") else ""
    if not url.path:
        return link
    target = posixpath.normpath(posixpath.join(posixpath.dirname(file), unquote(url.path)))
    if target.startswith(("/", "../")) or "\\" in target:
        return ""
    fragment = f"#{url.fragment}" if url.fragment else ""
    if target in figures():
        return "/figure/" + quote(target) + fragment
    if image:
        return ""
    if target in documents():
        return doc_url(target) + fragment
    if target + "/README.md" in documents():
        return doc_url(target + "/README.md") + fragment
    if target.startswith("civilization_books/") and target.endswith(".txt"):
        _, entries = books.catalogue(books.ROOT)
        for key, row in entries.items():
            if row["clean_path"] == target.removeprefix("civilization_books/"):
                return "/books/" + quote(key, safe="")
    kind = "tree" if url.path.endswith("/") else "blob"
    return f"{GITHUB}/{kind}/main/{quote(target)}{fragment}"


def render(file: str) -> tuple[Markup, list[tuple[str, str]]]:
    return render_text(file, documents()[file].read_text(encoding="utf-8"))


def render_text(file: str, text: str) -> tuple[Markup, list[tuple[str, str]]]:
    md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
    # Strip generated-table markers and turn GitHub disclosure titles into headings.
    text = re.sub(r"(?m)^(?:<!-- (?:begin|end):.*? -->|</?details>)$", "", text)
    text = re.sub(r"(?m)^<summary>(.+?)</summary>$",
                  lambda m: "### " + re.sub(r"</?code>", chr(96), m[1]), text)
    tokens = md.parse(text)
    headings, ids = [], set()
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            title = "".join(t.content for t in tokens[i + 1].children)
            slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            anchor, n = slug, 0
            while anchor in ids:
                n += 1
                anchor = f"{slug}-{n}"
            ids.add(anchor)
            token.attrSet("id", anchor)
            if token.tag == "h2":
                headings.append((anchor, title))
        for child in token.children or ():
            if child.type in ("link_open", "image"):
                attr = "src" if child.type == "image" else "href"
                link = resolve_link(file, child.attrGet(attr), attr == "src")
                if link:
                    child.attrSet(attr, link)
                else:
                    child.attrs.pop(attr, None)
    return Markup(md.renderer.render(tokens, md.options, {})), headings
