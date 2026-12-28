"""A tiny YAML: exactly the subset we write ourselves.

Readability is the main requirement here — the dictionary, language data
and corpus must be easy to edit by hand. Hence not JSON or TSV, but not
an external library either. Supported: a list of records, nested maps of
any depth, inline lists, block lists of scalars (quoted when they hold
«: ») and multi-line text as a `|-` block scalar.

    - lemma: людина
      classes: [person]
      forms:
        nom: людина
        gen: людини
"""

from __future__ import annotations

import re

INDENT = "  "
# plain words another YAML reader takes for something else: YAML 1.1
# reads «on», «no» and «y» as booleans; quoted, they stay words anywhere
DECIMAL = re.compile(r"-?\d+\.\d+")   # 0.5 is a number, «1.» or «.5» stay words
NOT_WORDS = frozenset({"true", "false", "yes", "no", "on", "off", "y", "n", "null", "~"})


def scalar(value: object, inline: bool = False) -> str:
    """Value to string; quotes only where it would be ambiguous without:
    inside an inline list or map (`inline`), a comma or a bracket too."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (set, frozenset)):
        return "[" + ", ".join(sorted(scalar(v, True) for v in value)) + "]"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(scalar(v, True) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {scalar(v, True)}" for k, v in value.items()) + "}"
    text = str(value)
    risky = (not text or text[0] in "-?:,[]{}#&*!|>'\"%@`"
             or text != text.strip() or ": " in text
             or text.lower() in NOT_WORDS or text.replace(".", "", 1).isdigit()
             or inline and any(ch in text for ch in ",[]{}"))
    return f'"{text}"' if risky else text


def _emit(value: dict, depth: int, block_keys: frozenset[str],
          first_prefix: str = "") -> list[str]:
    out: list[str] = []
    for i, (key, item) in enumerate(value.items()):
        lead = first_prefix if i == 0 and first_prefix else INDENT * depth
        if key in block_keys:
            out.append(f"{lead}{key}: |-")
            out += [INDENT * (depth + 1) + line for line in str(item).split("\n")]
        elif isinstance(item, dict):
            out.append(f"{lead}{key}:")
            out += _emit(item, depth + 1, block_keys)
        else:
            out.append(f"{lead}{key}: {scalar(item)}")
    return out


def dumps(records: list[dict], block_keys: frozenset[str] = frozenset()) -> str:
    """List of records → YAML. Keys in `block_keys` hold multi-line text."""
    out: list[str] = []
    for record in records:
        out += _emit(record, 1, block_keys, first_prefix="- ")
    return "\n".join(out) + "\n"


def _split_top(text: str) -> list[str]:
    """Split «a, [b, c], {d: e}» into top-level items."""
    # Most name records are flat maps. Only quotes and nesting can
    # make a comma part of an item.
    if '"' not in text and '[' not in text and '{' not in text and ']' not in text and '}' not in text:
        return [item for part in text.split(",") if (item := part.strip())]
    parts, depth, start, quoted = [], 0, 0, False
    for i, ch in enumerate(text):
        if ch == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _parse(text: str) -> object:
    """A scalar, inline list or inline map — with arbitrary nesting."""
    text = text.strip()
    if text[:1] == '"' == text[-1:]:
        return text[1:-1]
    if text == "true":
        return True
    if text == "false":
        return False
    if text and text[0].isalpha():
        return text
    if text.lstrip("-").isdigit():
        return int(text)
    if DECIMAL.fullmatch(text):
        return float(text)
    if text.startswith("[") and text.endswith("]"):
        return [_parse(part) for part in _split_top(text[1:-1])]
    if text.startswith("{") and text.endswith("}"):
        pairs = (part.split(":", 1) for part in _split_top(text[1:-1]))
        return {k.strip(): _parse(v) for k, v in pairs}
    return text


def loads(text: str) -> list[dict]:
    """YAML written by `dumps` back into a list of records.

    A container's depth is the indent of its direct children. The child
    type (map or list) is set by the first line under the key, so a key
    without a value is first left "pending".
    """
    root: list = []
    stack: list[tuple[int, object]] = [(0, root)]
    pending: tuple[dict, str] | None = None
    block: list[str] | None = None
    block_key, block_depth, block_owner = "", 0, None

    def close_block() -> None:
        nonlocal block
        if block is not None:
            block_owner[block_key] = "\n".join(block)
            block = None

    for raw in text.splitlines():
        if block is not None:
            if not raw.strip() or raw.startswith(INDENT * block_depth):
                block.append(raw[len(INDENT) * block_depth:])
                continue
            close_block()
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue

        depth = (len(raw) - len(raw.lstrip(" "))) // len(INDENT)
        is_item = stripped.startswith("- ")
        if is_item:
            stripped = stripped[2:]
        if pending is not None:
            parent, key = pending
            parent[key] = [] if is_item else {}
            stack.append((depth, parent[key]))
            pending = None
        while len(stack) > 1 and stack[-1][0] > depth:
            stack.pop()

        container = stack[-1][1]
        if is_item:
            if not isinstance(container, list):
                raise ValueError(f"list where a map was expected: {raw!r}")
            # an inline map, a quoted string (it may hold «: ») or a scalar
            if stripped.startswith(("{", '"')) or ": " not in stripped:
                container.append(_parse(stripped))
                continue
            item: dict = {}
            container.append(item)
            stack.append((depth + 1, item))
            container = item

        key, _, value = stripped.partition(": ")
        key = key.rstrip(":")
        if value == "|-":
            block, block_key = [], key
            block_depth, block_owner = depth + 1, container
        elif not value:
            pending = (container, key)
        else:
            container[key] = _parse(value)
    close_block()
    return root
