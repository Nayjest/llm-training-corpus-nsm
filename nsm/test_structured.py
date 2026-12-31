"""python -m unittest nsm.test_structured

The structured records' worlds and writers (nsm/core/structured): every
language names what the schemas need, a drawn table keeps its keys
apart and its values in range, and each format's text, read back with
the standard library alone, gives the rows it was written from, with
no empty line, no space at a line's end and no line that starts like
a turn.

The `read` records: each is read back by `nsm.structured_check` from its
text alone and every answer found again; an answer broken on purpose is
caught; and a reader who sees only the questions gains nothing (§5): a
yes-no is yes about half the time, a filter's rows are not the first row
more often than chance, a looked-up cell is not one value in most
records of its column.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
import unittest
from html.parser import HTMLParser

from itertools import islice

from nsm import structured_check
from nsm.core import structured, yamlio
from nsm.core.realize import Language
from nsm.core.structured import read, world, write

CODES = ("uk", "en", "de", "fr", "es", "pl")
DRAWS = 10


def tables(seed: int = 0):
    """Tables of every schema, in every size train has."""
    rng = random.Random(seed)
    for i in range(DRAWS):
        for schema in world.SCHEMAS.values():
            rows = min(rng.randint(*world.ROWS), schema.most_rows)
            yield world.draw(rng, schema.id, rows, rng.randint(*world.COLUMNS), i % 7 == 0)


def written(lang: Language):
    """(table told, format, style, names, text) for each drawn table in
    each format that holds its shape and each style."""
    for t in tables():
        told = world.told(lang, t)
        if told is None:
            continue
        for f in world.FORMATS.values():
            if t.shape not in f.holds:
                continue
            names = list(told.keys) if f.data else list(told.headers)
            for style in f.styles:
                yield told, f.id, style, names, write.write(f.id, style, told, names, "Title")


def expected(told, fmt: str) -> list[list]:
    """The rows as a format holds them: JSON and YAML their values, CSV
    and TSV their text with a yes-no as `true`, the rest as people
    write them («так», «Оля, Тарас»)."""
    if fmt in ("json", "yaml"):
        return [[c.data for c in row] for row in told.rows]
    if fmt in ("csv", "tsv"):
        return [[str(c.data).lower() if isinstance(c.data, bool) else str(c.data) for c in row]
                for row in told.rows]
    return [[told.human(c) for c in row] for row in told.rows]


class Cells(HTMLParser):
    """The text of each cell or item, and whether every tag closed."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.open: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        self.open.append(tag)
        if tag in ("tr", "li"):
            self.rows.append([] if tag == "tr" else [""])
        elif tag in ("td", "th"):
            self.rows[-1].append("")

    def handle_endtag(self, tag) -> None:
        if not self.open or self.open.pop() != tag:
            raise ValueError(f"crossed tag {tag}")

    def handle_data(self, data) -> None:
        if self.rows and self.open and self.open[-1] in ("td", "th", "li"):
            self.rows[-1][-1] += data


class Languages(unittest.TestCase):
    def test_every_language_names_what_the_schemas_need(self):
        for code in CODES:
            with self.subTest(code=code):
                self.assertEqual(structured.problems(Language.load(code)), [])

    def test_the_held_combinations_are_of_known_parts(self):
        kinds = {"sum", "filter", "sort_rows", "rename", "short_row", "count"}
        self.assertLessEqual(set(world.HELD["schemas"]), set(world.SCHEMAS))
        pairs = world.HELD["pairs"]
        self.assertEqual(sorted(a for a, _ in pairs), sorted(world.FORMATS))
        self.assertEqual(sorted(b for _, b in pairs), sorted(world.FORMATS))
        self.assertFalse({(b, a) for a, b in pairs} & {tuple(p) for p in pairs})
        order = list(world.FORMATS)
        for a, b in pairs:
            self.assertEqual(order.index(b), (order.index(a) + 5) % len(order))
        for task, fmt in world.HELD["cells"]:
            self.assertIn(task, kinds)
            self.assertIn(fmt, world.FORMATS)


class Worlds(unittest.TestCase):
    def test_a_table_is_drawn_the_same_from_the_same_seed(self):
        self.assertEqual(list(tables(3)), list(tables(3)))

    def test_keys_apart_and_values_in_range(self):
        for t in tables():
            s = world.SCHEMAS[t.schema]
            self.assertEqual(t.columns[0], s.key)
            keys = [r[0] for r in t.rows]
            self.assertEqual(len(set(keys)), len(keys), t)
            for i, cid in enumerate(t.columns):
                col = s.column(cid)
                for r in t.rows:
                    if col.kind == "number":
                        self.assertTrue(col.lo <= r[i] <= col.hi, (t, cid))
                    if col.of:
                        parts = r[i] if col.kind == "pair" else (r[i],)
                        self.assertLessEqual(set(parts), set(col.of))

    def test_an_empty_shelf_holds_nothing(self):
        for t in tables():
            if t.schema == "shelves" and "empty" in t.columns:
                e = t.columns.index("empty")
                for r in t.rows:
                    counts = [r[t.columns.index(c)] for c in ("books", "cups") if c in t.columns]
                    if counts:
                        self.assertEqual(r[e], all(n == 0 for n in counts), t)

    def test_no_two_people_share_a_form(self):
        for code in CODES:
            lang = Language.load(code)
            for t in tables():
                told = world.told(lang, t)
                if told is None:
                    continue
                people = {c.data for row in told.rows for c, k in zip(row, t.kinds) if k == "person"}
                firsts = [c.forms for row in told.rows for c, k in zip(row, t.kinds) if k == "person"]
                forms = {}
                for f in firsts:
                    for v in f.values():
                        forms.setdefault(v.lower(), set()).add(f["nom"])
                self.assertTrue(all(len(n) == 1 for n in forms.values()), (code, people))

    def test_a_colour_agrees_with_its_thing(self):
        lang = Language.load("uk")
        for t in tables():
            if t.schema == "things" and "colour" in t.columns:
                told = world.told(lang, t)
                c = t.columns.index("colour")
                for raw, row in zip(t.rows, told.rows):
                    g = lang.objects[raw[0]]["gender"]
                    self.assertEqual(row[c].data, lang.structured["values"]["colour"][raw[c]][g])


class Writers(unittest.TestCase):
    def test_the_corpus_format_rules(self):
        for code in CODES:
            for told, fmt, style, names, text in written(Language.load(code)):
                for line in text.split("\n"):
                    with self.subTest(code=code, fmt=fmt, style=style, line=line):
                        self.assertTrue(line.strip(), text)
                        self.assertEqual(line, line.rstrip(), text)
                        self.assertFalse(line.startswith(("> ", "< ")), text)

    def test_each_format_reads_back_to_its_rows(self):
        for code in ("uk", "en", "de"):
            for told, fmt, style, names, text in written(Language.load(code)):
                with self.subTest(code=code, fmt=fmt, style=style):
                    self.assertEqual(self.read(fmt, style, text, names), expected(told, fmt))

    def read(self, fmt: str, style: str, text: str, names: list[str]) -> list[list]:
        """The rows of a text, by the standard library and yamlio alone."""
        if fmt == "json":
            value = json.loads(text)
            objs = value if isinstance(value, list) else [value]
            self.assertTrue(all(list(o) == names for o in objs))
            return [list(o.values()) for o in objs]
        if fmt == "yaml":
            body = text if text.startswith("- ") else "- " + text.replace("\n", "\n  ")
            objs = yamlio.loads(body)
            self.assertTrue(all(list(o) == names for o in objs))
            return [list(o.values()) for o in objs]
        if fmt in ("csv", "tsv"):
            sep = "\t" if fmt == "tsv" else ";" if style == "semicolon" else ","
            rows = list(csv.reader(io.StringIO(text), delimiter=sep))
            self.assertEqual(rows[0], names)
            return rows[1:]
        if fmt in ("html_table", "html_list"):
            p = Cells()
            p.feed(text)
            p.close()
            self.assertEqual(p.open, [])
            if fmt == "html_table":
                self.assertEqual(p.rows[0], names)
                return p.rows[1:]
            return [self.line(r[0], len(names)) for r in p.rows]
        lines = text.split("\n")
        if fmt == "md_table":
            self.assertTrue(re.fullmatch(r"\|(?: ?:?-+:? ?\|)+", lines[1].replace(" ", "")))
            rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines]
            self.assertEqual(rows[0], names)
            return rows[2:]
        if fmt == "fixed":
            rows = [re.split(r" {2,}", line.strip()) for line in lines]
            self.assertEqual(rows[0], names)
            return rows[1:]
        if fmt == "kv":
            out = []
            for block in text.split("\n---\n"):
                pairs = [line.split(": ", 1) for line in block.split("\n")]
                self.assertEqual([k for k, _ in pairs], names)
                out.append([v for _, v in pairs])
            return out
        if fmt == "md_numbered":
            return [self.line(re.sub(r"^\d+[.)] ", "", line), len(names)) for line in lines]
        if fmt == "md_list" and not style.endswith("nested"):
            return [self.line(line[2:], len(names)) for line in lines]
        out = []                       # headings, or a list nested two spaces in
        for line in lines:
            if line.startswith("# "):
                continue
            if line.startswith("## ") or fmt == "md_list" and line[:2] in ("- ", "* "):
                out.append([line.split(" ", 1)[1]])
            else:
                label, value = line.strip()[2:].split(": ", 1)
                self.assertEqual(label, names[len(out[-1])])
                out[-1].append(value)
        return out

    @staticmethod
    def line(text: str, n: int) -> list[str]:
        return text.split(" — ") if n == 2 else text.split(", ", n - 1) if n > 1 else [text]

    def test_a_record_fits_the_cap_in_its_cheap_formats(self):
        lang = Language.load("uk")
        longest = max(len(text) for _, fmt, _, _, text in written(lang) if fmt in ("md_table", "csv"))
        self.assertLess(longest, world.CAP)


SAMPLE = 150            # read records a language the checker reads in these tests


def sample(code: str) -> list[tuple]:
    return list(islice(structured.iter_records(Language.load(code)), SAMPLE))


class Reads(unittest.TestCase):
    def test_every_record_reads_back(self):
        for code in CODES:
            lang = Language.load(code)
            for _, text in sample(code):
                with self.subTest(code=code, text=text[:60]):
                    self.assertEqual(structured_check.problems(lang, text), [])

    def test_a_broken_answer_is_caught(self):
        lang = Language.load("uk")
        broken = 0
        for _, text in sample("uk")[:60]:
            lines = text.split("\n")
            last = max(i for i, line in enumerate(lines) if line.startswith("< "))
            for wrong in ("< Ні.", "< Так.", "< 7.", "< Три.", "< Тарас, 41."):
                if lines[last] != wrong:
                    lines[last] = wrong
                    break
            self.assertTrue(structured_check.problems(lang, "\n".join(lines)), text)
            broken += 1
        self.assertEqual(broken, 60)

    def test_a_swapped_row_is_caught(self):
        lang = Language.load("en")
        for r, text in sample("en")[:80]:
            if r.fmt != "csv" or len(r.table.rows) < 3 or r.fence or r.before:
                continue
            lines = text.split("\n")
            start = 1 if not lines[0].count(",") else 0
            first, second = start + 1, start + 2
            lines[first], lines[second] = lines[second], lines[first]
            changed = "\n".join(lines)
            if structured_check.problems(lang, changed):
                return
        self.fail("no swapped row was caught")

    def test_the_cap_and_the_tags(self):
        for r, text in sample("uk"):
            self.assertLessEqual(len(text), world.CAP)
            self.assertIn("structured:read", r.tags)
            self.assertEqual("structured:held" in r.tags, bool(r.held))

    def test_train_shows_no_held_combination(self):
        for r in read.made():
            if r.held:
                continue
            self.assertFalse(world.SCHEMAS[r.table.schema].held)
            self.assertLessEqual(len(r.table.rows), world.ROWS[1])
            self.assertFalse(r.table.held_names)
            self.assertFalse(any((a.kind, r.fmt) in read.CELLS for a in r.asks))

    def test_every_kind_and_format_comes(self):
        made = read.made()
        self.assertEqual({a.kind for r in made for a in r.asks}, set(read.tasks.READ))
        self.assertEqual({r.fmt for r in made}, {*world.FORMATS, "text"})
        self.assertEqual({r.held for r in made} - {""}, set(read.GROUPS))


class Guess(unittest.TestCase):
    """What a reader could answer from the question alone."""

    def test_yes_and_no_come_about_as_often(self):
        answers = [read.tasks.truth(r.table, a) for r in read.made() for a in r.asks if a.kind == "yesno"]
        self.assertGreater(len(answers), 200)
        self.assertLess(abs(sum(answers) / len(answers) - 0.5), 0.1)

    def test_a_filter_does_not_find_the_first_row_most_often(self):
        firsts = [read.tasks.found(r.table, a)[:1] == [0] for r in read.made() for a in r.asks
                  if a.kind == "filter"]
        self.assertLess(sum(firsts) / len(firsts), 0.6)

    def test_a_lookup_is_not_one_value_in_most_records(self):
        by_column: dict[tuple, list] = {}
        for r in read.made():
            for a in r.asks:
                if a.kind == "lookup":
                    by_column.setdefault((r.table.schema, r.table.columns[a.column]), []).append(
                        r.table.rows[a.row][a.column])
        for key, values in by_column.items():
            if len(values) >= 50:           # as nsm.guess counts a pattern (LEAST)
                top = max(values.count(v) for v in values)
                self.assertLess(top / len(values), 0.5, key)



class Transforms(unittest.TestCase):
    """The `transform` records: each read back by `nsm.structured_change`
    and its answer found again; a wrong answer caught."""

    def records(self, code: str, n: int = 120):
        from nsm.core.structured import transform
        lang = Language.load(code)
        out = []
        for t in transform.made():
            text = transform.render(lang, t)
            if text:
                out.append((t, text))
            if len(out) >= n:
                break
        return lang, out

    def test_every_record_reads_back(self):
        from nsm import structured_change
        for code in CODES:
            lang, found = self.records(code)
            for _, text in found:
                with self.subTest(code=code, text=text[:60]):
                    self.assertEqual(structured_change.problems(lang, text), [])

    def test_a_wrong_answer_is_caught(self):
        from nsm import structured_change
        lang, found = self.records("uk", 60)
        caught = 0
        for t, text in found:
            lines = text.split("\n")
            block = lines.index(next(line for line in lines if line.startswith("< ")))
            body = lines[block + 1:-1]
            if len(body) < 3:
                continue
            # the last two lines of the block swapped, or the last one gone
            changed = body[:-2] + [body[-1], body[-2]] if body[-1] != body[-2] else body[:-1]
            wrong = "\n".join(lines[:block + 1] + changed + ["```"])
            if wrong != text:
                self.assertTrue(structured_change.problems(lang, wrong), wrong)
                caught += 1
        self.assertGreater(caught, 20)

    def test_every_operation_comes(self):
        from nsm.core.structured import transform
        made = transform.made()
        self.assertEqual({o.op for t in made for o in t.ops}, set(transform.SINGLE))
        self.assertTrue(any(len(t.ops) == 2 for t in made))
        for t in made:
            if not t.held:
                self.assertFalse(any((transform.KIND.get(o.op), t.fmt) in transform.CELLS for o in t.ops))

    def test_sorting_follows_the_alphabet(self):
        from nsm.core.structured import transform
        lang = Language.load("uk")
        words = ["яблука", "інжир", "груша"]
        self.assertEqual(sorted(words, key=lambda w: transform.alphabet_key(lang, w)),
                         ["груша", "інжир", "яблука"])



class Converts(unittest.TestCase):
    """The `convert` records: each read back by `nsm.structured_change`;
    a wrong answer caught; the held pairs only in probe."""

    def records(self, code: str, n: int = 120):
        from nsm.core.structured import convert
        lang = Language.load(code)
        out = []
        for r in convert.made():
            text = convert.render(lang, r)
            if text:
                out.append((r, text))
            if len(out) >= n:
                break
        return lang, out

    def test_every_record_reads_back(self):
        from nsm import structured_change
        for code in CODES:
            lang, found = self.records(code)
            for _, text in found:
                with self.subTest(code=code, text=text[:60]):
                    self.assertEqual(structured_change.problems(lang, text), [])

    def test_a_wrong_answer_is_caught(self):
        from nsm import structured_change
        lang, found = self.records("en", 60)
        caught = 0
        for r, text in found:
            lines = text.split("\n")
            block = max(i for i, line in enumerate(lines) if line.startswith("< "))
            body = lines[block + 1:-1]
            if len(body) > 2 and body[-1] != body[-2]:
                wrong = "\n".join(lines[:block + 1] + body[:-2] + [body[-1], body[-2], "```"])
                self.assertTrue(structured_change.problems(lang, wrong), wrong)
                caught += 1
        self.assertGreater(caught, 10)

    def test_pairs_and_hold_outs(self):
        from nsm.core.structured import convert
        made = convert.made()
        for r in made:
            self.assertNotEqual(r.source, r.target)
            self.assertEqual((r.source, r.target) in convert.PAIRS, r.held == "pair")
        self.assertGreater(len({(r.source, r.target) for r in made}), 100)



class Repairs(unittest.TestCase):
    """The `repair` records: each read back by `nsm.structured_repair`;
    valid and broken about half and half; a fix in the wrong place or an
    answer that points elsewhere caught."""

    def records(self, code: str, n: int = 150):
        from nsm.core.structured import repair
        lang = Language.load(code)
        out = []
        for r in repair.made():
            text = repair.render(lang, r)
            if text:
                out.append((r, text))
            if len(out) >= n:
                break
        return lang, out

    def test_every_record_reads_back(self):
        from nsm import structured_repair
        for code in CODES:
            lang, found = self.records(code)
            for _, text in found:
                with self.subTest(code=code, text=text[:60]):
                    self.assertEqual(structured_repair.problems(lang, text), [])

    def test_valid_and_broken_half_and_half(self):
        from nsm.core.structured import repair
        made = repair.made()
        broken = sum(bool(r.mistake) for r in made)
        self.assertLess(abs(broken / len(made) - 0.5), 0.1)
        self.assertEqual({r.mistake for r in made} - {""}, {m for ms in repair.MISTAKES.values() for m in ms})
        self.assertEqual({r.way for r in made} - {""}, set(repair.WAYS))

    def test_a_wrong_place_is_caught(self):
        from nsm import structured_repair
        lang, found = self.records("uk", 400)
        caught = 0
        for r, text in found:
            if r.way not in ("line", "line_col") or r.plan not in ("no", "wrong"):
                continue
            wrong = re.sub(r"(рядку |рядок )(\d+)", lambda m: m.group(1) + str(int(m.group(2)) + 1), text, count=1)
            if wrong != text:
                self.assertTrue(structured_repair.problems(lang, wrong), wrong)
                caught += 1
        self.assertGreater(caught, 3)

    def test_a_fix_elsewhere_is_caught(self):
        from nsm import structured_repair
        lang, found = self.records("en", 80)
        for r, text in found:
            if r.mistake == "comma":
                lines = text.split("\n")
                last = max(i for i, line in enumerate(lines) if line.startswith("< "))
                fixed = "\n".join(lines[last + 1:-1])
                moved = fixed.replace(", ", " ", 1)
                if moved != fixed:
                    wrong = "\n".join(lines[:last + 1] + moved.split("\n") + ["```"])
                    self.assertTrue(structured_repair.problems(lang, wrong), wrong)
                    return
        self.fail("no comma record to break")



class Splits(unittest.TestCase):
    """A record that shows a hold-out goes to probe, by its tag; the
    others as every type's: probe for a held fact or name, else by the
    hash of their text."""

    def test_held_records_go_to_probe(self):
        from nsm import release
        from nsm.core.corpus import Item
        lang = Language.load("uk")
        held = release.Held.of(lang)
        records = structured.records(lang)
        shown = [r for r, _ in records if "structured:held" in r.tags]
        self.assertTrue(shown)
        for r, text in records[:400]:
            part = release.split_of(Item(type="structured", text=text, plain=text, tags=r.tags), held)
            if "structured:held" in r.tags:
                self.assertEqual(part, "probe", text)
            else:           # unless it says a held fact (2 + 6) or name, as any record
                plain = Item(type="structured", text=text, plain=text)
                self.assertEqual(part == "probe", held.shows(plain), text)


class Fresh(unittest.TestCase):
    """The stream training draws (`structured.fresh`, §8): records of every
    family in the release's shares, none that shows a hold-out, none the
    release has, other records for another seed."""

    COUNT = 1500

    @classmethod
    def setUpClass(cls):
        cls.lang = Language.load("uk")
        cls.drawn = list(islice(structured.iter_records(cls.lang, 0), cls.COUNT))

    def test_no_record_shows_a_hold_out(self):
        for r, text in self.drawn:
            self.assertFalse(structured.holds_out(r), text)
            self.assertNotIn("structured:held", r.tags, text)

    def test_the_key_finds_what_the_release_holds_out(self):
        # each held record of the release shows its hold-out in its key,
        # whatever group it was drawn for; the release's others show none
        from dataclasses import replace

        from nsm.core.structured import convert, repair, text, transform
        for family in (read, transform, convert, repair):
            for r in family.made():
                if not r.held:
                    self.assertFalse(structured.holds_out(r), r.draw)
                elif not (isinstance(r, text.TextRead) and r.held == "cell"):  # a text has no cells
                    self.assertTrue(structured.holds_out(replace(r, held="")), r.draw)

    def test_none_is_the_release_s_and_a_seed_draws_its_own(self):
        release = {t for _, t in structured.records(self.lang)}
        texts = [t for _, t in self.drawn]
        self.assertEqual(len(set(texts)), len(texts))
        self.assertFalse(release & set(texts))
        other = {t for _, t in islice(structured.iter_records(self.lang, 1), self.COUNT)}
        self.assertLess(len(other & set(texts)), self.COUNT // 100)
        again = [t for _, t in islice(structured.iter_records(self.lang, 0), 50)]
        self.assertEqual(again, texts[:50])

    def test_the_families_come_in_the_release_s_shares(self):
        from collections import Counter

        from nsm.core.structured import convert, repair, transform
        found = Counter(r.tags & {"structured:read", "structured:transform", "structured:convert",
                                  "structured:repair"} for r, _ in self.drawn)
        found = {next(iter(k)).split(":")[1]: n for k, n in found.items()}
        total = sum(f.RECORDS for f in (read, transform, convert, repair))
        for f in (read, transform, convert, repair):
            self.assertAlmostEqual(found[f.__name__.rsplit(".", 1)[1]] / self.COUNT, f.RECORDS / total, delta=0.01)

    def test_the_release_is_the_same(self):
        # a seed changes nothing of what the release draws
        self.assertEqual(read._draw(7), read._draw(7, None))
        self.assertEqual(read._draw(7).draw, "structured:read:7")
        self.assertNotEqual(read._draw(7, 0), read._draw(7))



class Commas(unittest.TestCase):
    """A value with a comma: CSV quotes it, and the two CSV mistakes of it."""

    def test_csv_quotes_a_value_with_a_comma(self):
        lang = Language.load("uk")
        found = [t for _, t in structured.records(lang) if '"' in t and "Мови" in t and ";" not in t]
        self.assertTrue(found)

    def test_an_open_quote_does_not_read(self):
        from nsm import structured_read as sr
        good = ["name,speaks", 'Оля,"українська, польська"']
        self.assertEqual(sr.read(good).rows, [["Оля", "українська, польська"]])
        for broken in (["name,speaks", 'Оля,"українська, польська'], ["name,speaks", "Оля,українська, польська"]):
            with self.assertRaises(sr.Unread):
                sr.read_as("csv", broken)



class Texts(unittest.TestCase):
    """Text as a source: every table told reads back to its rows in every
    language, and a sentence changed does not."""

    def test_sentences_read_back(self):
        from nsm.core.structured import text
        from nsm.structured_text import read_text
        tables = [r.table for r in read.made() if r.fmt == "text"]
        self.assertGreater(len(tables), 50)
        for code in CODES:
            lang = Language.load(code)
            for table in tables[:40]:
                told = world.told(lang, table)
                said = text.sentences(lang, table, told)
                d = read_text(lang, [said])
                with self.subTest(code=code, text=said):
                    self.assertEqual(d.names, list(table.columns))
                    self.assertEqual(d.rows, [[c.data for c in row] for row in told.rows])

    def test_an_age_changed_is_caught(self):
        from nsm import structured_check
        lang = Language.load("uk")
        for r, text_ in structured.records(lang):
            if getattr(r, "fmt", "") == "text" and any(a.op == "sum" for a in r.asks):
                lines = text_.split("\n")
                at = next(i for i, line in enumerate(lines) if not line.startswith(("> ", "< ")))
                lines[at] = lines[at].replace("1", "2", 1) if "1" in lines[at] else lines[at].replace("2", "3", 1)
                self.assertTrue(structured_check.problems(lang, "\n".join(lines)))
                return
        self.fail("no text record with a sum")


if __name__ == "__main__":
    unittest.main()
