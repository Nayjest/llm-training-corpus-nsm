"""Крихітний YAML: рівно та підмножина, яку ми самі пишемо.

Читабельність тут головна вимога — словник, мовні дані й корпус мають
бути такими, щоб їх правити руками. Тому не JSON і не TSV, але й не
зовнішня бібліотека. Підтримуємо: список записів, вкладені мапи будь-якої
глибини, списки в рядок і багаторядковий текст блоковим скаляром `|-`.

    - lemma: людина
      classes: [person]
      forms:
        nom: людина
        gen: людини
"""

from __future__ import annotations

INDENT = "  "


def scalar(value: object) -> str:
    """Значення в рядок; лапки — лише там, де без них неоднозначно."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return "[" + ", ".join(sorted(scalar(v) for v in value)) + "]"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(scalar(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {scalar(v)}" for k, v in value.items()) + "}"
    text = str(value)
    risky = (not text or text[0] in "-?:,[]{}#&*!|>'\"%@`"
             or text != text.strip() or ": " in text)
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
    """Список записів → YAML. Ключі з `block_keys` — багаторядковий текст."""
    out: list[str] = []
    for record in records:
        out += _emit(record, 1, block_keys, first_prefix="- ")
    return "\n".join(out) + "\n"


def _split_top(text: str) -> list[str]:
    """Розбити «a, [b, c], {d: e}» на елементи верхнього рівня."""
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
    """Скаляр, список або мапа в рядок — з довільним вкладенням."""
    text = text.strip()
    if text[:1] == '"' == text[-1:]:
        return text[1:-1]
    if text == "true":
        return True
    if text == "false":
        return False
    if text.lstrip("-").isdigit():
        return int(text)
    if text.startswith("[") and text.endswith("]"):
        return [_parse(part) for part in _split_top(text[1:-1])]
    if text.startswith("{") and text.endswith("}"):
        pairs = (part.split(":", 1) for part in _split_top(text[1:-1]))
        return {k.strip(): _parse(v) for k, v in pairs}
    return text


def loads(text: str) -> list[dict]:
    """YAML, що написав `dumps`, назад у список записів.

    Глибина контейнера — це відступ його безпосередніх нащадків. Тип
    нащадка (мапа чи список) визначає перший рядок під ключем, тому
    ключ без значення спершу лишається «в очікуванні».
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
                raise ValueError(f"список там, де очікувалась мапа: {raw!r}")
            if stripped.startswith("{") or ": " not in stripped:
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
