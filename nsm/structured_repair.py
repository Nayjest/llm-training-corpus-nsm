"""The check of the `repair` records: valid data, or data broken by one
mistake, read from the text alone (docs/proposals/formats.md §5).

Valid data must read in its format and be called valid. Broken data must
not read, and the fix (the last answer) must: the two differ in one
place, the mistake's, and nothing else. What the mistake is and where
it is are found here from the two texts — the line, the column, the
record, the field, the text around it, what a JSON parser says — by
code of this module, not the generator's. Each answer must then say it
in one of the ways the language has (`repair.answers`), and a value a
fix fills in must be the one the sentence before the data gives.
"""

from __future__ import annotations

import csv
import json
import re

from nsm import chat
from nsm import structured_read as sr
from nsm.core.structured import read as R
from nsm.core.structured import repair as P
from nsm.core.structured.world import CAP, FORMATS


def differ(a: str, b: str) -> tuple[int, int, int]:
    """The first place two texts differ, and where the rest is the same
    again in each: `a[i:j]` became `b[i:k]`."""
    i = next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    tail = 0
    while tail < min(len(a), len(b)) - i and a[len(a) - 1 - tail] == b[len(b) - 1 - tail]:
        tail += 1
    return i, len(a) - tail, len(b) - tail


def kind_of(fmt: str, gone: str, added: str, broken: str, i: int) -> str:
    """The mistake a change fixes, by what it puts back or takes out."""
    if fmt == "json":
        if (gone, added) == ("", ","):
            return "comma"
        if (gone, added) == (",", ""):
            return "trailing"
        if (gone, added) == ("", '"'):
            return "quote"
        if gone.startswith("'") and added.startswith('"') and gone.strip("'") == added.strip('"'):
            return "single"
        if gone == "" and added.strip() in ("]", "}") and i >= len(broken.rstrip()):
            return "bracket"
    if gone == " " and added == "" and (i == 0 or broken[i - 1] in " \n"):
        return "indent"
    if (gone, added) == ("", " ") and broken[i - 1:i] == ":":
        return "colon"
    if fmt == "md_table" and gone == "" and re.fullmatch(r"\n?\|[-:|]+\|\n?", added):
        return "rule_row"
    if fmt == "csv" and added == f'"{gone}"' and "," in gone:
        return "unquoted"
    if fmt == "csv" and (gone, added) == ("", '"'):
        return "open_quote"
    if fmt in ("html_table", "html_list") and gone == "" and added in ("</td>", "</li>"):
        return "unclosed"
    if fmt in ("csv", "tsv", "md_table", "html_table") and gone == "" and added:
        return "short_row"
    return ""


def facts_of(fmt: str, kind: str, broken: str, fixed: str, names: list[str]) -> P.Slip:
    """What the text shows of the mistake, from the two texts alone."""
    i, j, k = differ(broken, fixed)
    blines, flines = broken.split("\n"), fixed.split("\n")
    line = min(broken.count("\n", 0, i) + 1, len(blines))
    start = broken.rfind("\n", 0, i) + 1
    text = blines[line - 1]
    col = i - start + 1
    if kind == "indent":
        col = len(text) - len(text.lstrip(" ")) + 1
    if kind == "colon":
        col = text.index(":") + 2
    fields = {}
    if kind in ("comma", "trailing"):
        last = re.findall(r'"([a-z_]+)": ([^,{\[\n]*?)\s*$', broken[:i])
        if last:
            key, value = last[-1]
            fields.update(key=key, value=value, before=f'"{key}": {value}',
                          fragment=f'"{key}": {value}' + ("," if kind == "comma" else ""))
        nxt = re.match(r'\s*("[a-z_]+")', broken[i:])
        fields["after"] = nxt.group(1) if nxt else ""
        if kind == "trailing" and broken[i + 1:].lstrip()[:1] in ("}", "]"):
            fields["edge"] = "close"
    if kind in ("quote", "single"):
        opened = fixed.rfind('"', 0, i) if kind == "quote" else i
        whole = re.match(r'"[^"\n]*"', fixed[opened:])
        fields["fragment"] = whole.group(0) if whole else ""
        key = re.findall(r'"([a-z_]+)": $', fixed[:opened])
        fields["key"] = key[-1] if key else ""
    if kind in ("indent", "colon"):
        key = text.strip().lstrip("-* ").split(":", 1)[0]
        fields["key"] = key
        fields["fragment"] = flines[line - 1] if kind == "indent" else flines[line - 1].strip().lstrip("-* ")
        if kind == "colon":
            fields["before"] = key + ":"
    if kind in ("short_row", "unclosed"):
        fields["fragment"] = flines[line - 1]
    if kind in ("unquoted", "open_quote"):
        quoted = re.search(r'"[^"]*,[^"]*"', flines[line - 1])
        fields["fragment"] = quoted.group(0) if quoted else ""
        before = flines[line - 1][:quoted.start()] if quoted else ""
        fields["key"] = cells(fmt, flines[0], flines[0])[len(cells(fmt, before + "x", flines[0])) - 1]
    if kind == "rule_row":
        fields["fragment"] = flines[1]
    if kind == "bracket":
        fields["edge"] = "end"
    message, pline, pcol = "", 0, 0
    if fmt == "json":
        try:
            json.loads(broken)
        except json.JSONDecodeError as e:
            message, pline, pcol = str(e), e.lineno, e.colno
    if kind == "indent" and fmt == "yaml":
        pline, pcol = line, col
    row = record(fmt, blines, line)
    slots = {}
    if kind == "short_row":
        rows = {"md_table": len(blines) - 2, "html_table": len(blines) - 3}.get(fmt, len(blines) - 1)
        if row == rows - 1:
            fields["edge"] = "last"
        slots = {"values": count(fmt, text, blines[0]), "columns": len(names)}
    if kind == "unclosed":
        slots = {"tag": "td" if fmt == "html_table" else "li"}
    return P.Slip(kind, line, col, "" if kind in ("rule_row", "bracket") else text,
                  flines[1] if kind == "rule_row" else flines[-1] if kind == "bracket" else flines[line - 1],
                  row=row, message=message, pline=pline, pcol=pcol, slots=slots, **fields)


def cells(fmt: str, line: str, header: str = "") -> list[str]:
    """A row's cells; CSV's by the separator its header uses."""
    if fmt == "html_table":
        return re.findall(r"<td>(.*?)</td>", line)
    if fmt == "md_table":
        return [c.strip() for c in line.strip()[1:-1].split("|")]
    sep = "\t" if fmt == "tsv" else ";" if ";" in (header or line) else ","
    return next(csv.reader([line], delimiter=sep))


def filled(fmt: str, broken: str, fixed: str, header: str) -> str | None:
    """The value a fixed row has where the broken one has none."""
    a, b = cells(fmt, broken, header), cells(fmt, fixed, header)
    if len(b) != len(a) + 1:
        return None
    n = next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    return b[n] if a == b[:n] + b[n + 1:] else None


def count(fmt: str, line: str, header: str) -> int:
    return len(cells(fmt, line, header))


def record(fmt: str, lines: list[str], line: int) -> int:
    """Which record the line is in, from 0; -1 none."""
    upto = lines[:line]
    if fmt == "json":
        if not lines[0].startswith("["):
            return -1
        opened = "\n".join(upto).count("{")
        return opened - 1
    if fmt == "yaml":
        return sum(1 for x in upto if x.startswith("- ")) - 1 if lines[0].startswith("- ") else -1
    if fmt == "kv":
        return upto.count("---")
    if fmt == "md_list":
        return sum(1 for x in upto if not x.startswith(" ")) - 1
    return line - (3 if fmt in ("md_table", "html_table") else 2)


def asks_repair(lang, question: str) -> bool:
    """Whether a record's first question is a repair record's: is it
    valid, what is wrong, what a parser's message means."""
    rep = lang.structured.get("repair", {})
    if not rep:
        return False
    asks = {R.say(lang, v.replace("{this}", this)) for v in rep["valid"]
            for this in lang.structured["convert"]["this"].values()}
    asks |= {R.say(lang, v) for v in rep["wrong"]}
    pythons = [re.compile("^" + re.escape(R.say(lang, v)).replace(re.escape("{message}"), ".+") + "$")
               for v in rep["python"]]
    return question in asks or any(p.match(question) for p in pythons)


def problems(lang, text: str) -> list[str]:
    """What is wrong with one repair record, read from its text alone."""
    from nsm.structured_check import forms_of, lead_of
    from nsm.structured_change import facts
    w = lang.structured
    rep = w["repair"]
    lines = text.split("\n")
    bad = [f"«{line}»: an empty line or a space at its end" for line in lines
           if not line.strip() or line != line.rstrip()]
    if len(text) > CAP:
        bad.append(f"{len(text)} characters, over the cap of {CAP}")
    spans = chat.answer_spans(lines)
    owned = {n for a, b in spans for n in range(a, b)}
    asks = [i for i, line in enumerate(lines) if line.startswith("> ") and i not in owned]
    data = [line for i, line in enumerate(lines) if i not in owned and i not in asks]
    pairs = [(lines[q][2:], lines[a:b]) for q, (a, b) in zip(asks, spans)]
    if len(pairs) != len(asks) or not pairs:
        return bad + ["a question without its answer"]
    told = None
    if data and lead_of(lang, data[0]) is None and data[0].endswith(".") and len(data) > 1 \
            and not data[0].startswith(("|", "<", "[", "{", "-", "*", "#", "`")):
        told, data = data[0], data[1:]
    lead = lead_of(lang, data[0])
    data, _ = sr.unfenced(data[1:] if lead else data)
    broken = "\n".join(data)
    last_q, last_a = pairs[-1]
    if len(pairs) == 1 and len(last_a) == 1:
        try:
            fmt = sr.read(data).fmt
        except sr.Unread as e:
            return bad + [f"called valid, but it does not read: {e}"]
        this = w["convert"]["this"][fmt]
        if last_q not in {R.say(lang, v.replace("{this}", this)) for v in rep["valid"]}:
            return bad + [f"«{last_q}» is no question whether {fmt} is valid"]
        if last_a[0][2:] not in rep["yes"]:
            return bad + [f"valid data answered «{last_a[0][2:]}»"]
        return bad
    if len(last_a) < 3:
        return bad + ["broken data with no fix"]
    tag = last_a[0][2:][3:]
    fix_lines = last_a[1:-1]
    try:
        fmt = sr.read(fix_lines).fmt
        fixed_data = sr.read_as(fmt, fix_lines)
    except sr.Unread as e:
        return bad + [f"the fix does not read: {e}"]
    if tag and tag != FORMATS[fmt].fence:
        bad.append(f"a fix fenced as {tag} for {fmt}")
    try:
        sr.read_as(fmt, data)
        return bad + ["the data reads: it has no mistake to fix"]
    except sr.Unread:
        pass
    fixed = "\n".join(fix_lines)
    i, j, k = differ(broken, fixed)
    kind = kind_of(fmt, broken[i:j], fixed[i:k], broken, i)
    if fmt == "md_table" and fix_lines[:1] + fix_lines[2:] == data:
        kind = "rule_row"
    if fmt in ("html_table", "html_list") and len(fix_lines) == len(data):
        changed = [(b, f) for b, f in zip(data, fix_lines) if b != f]
        tag = "</td>" if fmt == "html_table" else "</li>"
        if len(changed) == 1 and any(changed[0][1][:m.start()] + changed[0][1][m.end():] == changed[0][0]
                                     for m in re.finditer(re.escape(tag), changed[0][1])):
            kind = "unclosed"
    if fmt == "json" and fix_lines[:-1] == data and fix_lines[-1] in ("]", "}"):
        kind = "bracket"
    if not kind:
        return bad + [f"the fix changes «{broken[i:j]}» to «{fixed[i:k]}»: no one mistake of {fmt}"]
    names = [n for n in fixed_data.names if n] or fixed_data.names
    s = facts_of(fmt, kind, broken, fixed, names)
    if kind == "short_row":
        city = facts(lang, told or "", [str(r[0]) for r in fixed_data.rows][s.row:s.row + 1])
        if city is None or filled(fmt, s.broken_line, s.fixed_line, fix_lines[0]) != city[1][0].data:
            return bad + ["the value filled in is not the one the text gives"]
    keys = [str(r[0]) if not isinstance(r, str) else r for r in fixed_data.rows]
    key = keys[s.row] if 0 <= s.row < len(keys) else None
    forms = [f for f, _ in forms_of(lang, key)] if key else [{}]
    this = w["convert"]["this"][fmt]
    said: set[str] = set()
    blocks: set[str] = set()
    for way, fits in P.WAYS.items():
        if kind not in fits:
            continue
        if way == "caret":
            blocks.add("\n".join(P.caret_block(lang, s)))
        elif way == "diff":
            blocks.add("\n".join(P.diff_block(s)))
        else:
            for f in forms:
                said.update(P.answers(lang, way, s, fmt, f))
    lines_said = {P.sentence(lang, a) for a in said}
    valid_q = {R.say(lang, v.replace("{this}", this)) for v in rep["valid"]}
    wrong_q = {R.say(lang, v) for v in rep["wrong"]}
    python_q = {R.say(lang, v.replace("{message}", s.message)) for v in rep["python"]} if s.message else set()
    fix_q = {R.say(lang, v) for v in rep["fill" if kind == "short_row" else "fix"]}
    if last_q not in fix_q:
        bad.append(f"«{last_q}» is no request to fix it")
    for q, answer in pairs[:-1]:
        a = answer[0][2:] if len(answer) == 1 else None
        if q in valid_q:
            prefix = rep["no"].split("{")[0]
            ok = a == rep["no_bare"] or a is not None and a.startswith(prefix) and \
                a[len(prefix):] in {P.lowered(x) for x in lines_said}
        elif q in wrong_q:
            ok = a in lines_said if a is not None else "\n".join(answer) in blocks
        elif q in python_q:
            ok = a in lines_said and a.startswith("`")
        else:
            ok = False
        if not ok:
            bad.append(f"«{q}» answered «{chr(10).join(answer)}»: not where the mistake is")
    return bad
