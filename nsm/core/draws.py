"""The draws of the one-pass record types, and fresh passes of them.

A one-pass type (`kinds.ONE_PASS`, `arithmetic`, `words`, `meaning`)
draws nothing from the run: each record seeds its generator with a key of
its own («hello:17», «geography:countries:…»), so the release has the
same records with any seed. `rng(key)` is that generator, and `key(text)`
the string a hash-based pick reads (a frame by crc32, the first names by
a hash).

Inside `salted(n)`, n > 0, every key gets the prefix «s<n>/»: the same
generators, the same shapes and the same constants, other draws. So a
pass in `salted(n)` is a fresh pass. A type whose records are drawn gives
other records; a type that enumerates its data (every hour of the dial,
every fact in every wording) gives the same ones, and a release or pool
that keeps each text once finds nothing new in it. `nsm.supply` measures
what each type gives this way, and `training.pool` draws its fresh
records so. A check (`nsm.validate.CHECKS`) run in the same `salted(n)`
reads that pass's records, so the fresh records are checked as the
release's are.

Some types keep what they drew in a cache. `salted` empties the caches of
every loaded `nsm` module on the way in and out, so no record of one pass
is served in another.
"""

from __future__ import annotations

import random
import sys
from contextlib import contextmanager

_salt = ""


def key(text: str) -> str:
    """`text`, the key of a draw, as the current pass reads it."""
    return f"{_salt}{text}" if _salt else text


def rng(text: str) -> random.Random:
    """The generator of the draw `text`: `random.Random(text)` in the release's pass."""
    return random.Random(key(text))


def salt() -> int:
    """The fresh pass running: 0 outside `salted`."""
    return int(_salt[1:-1]) if _salt else 0


def clear() -> None:
    """Empty the caches (`functools.cache`, `lru_cache`) of every loaded `nsm` module."""
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "nsm" or name.startswith("nsm.")):
            continue
        for value in list(vars(module).values()):
            if callable(getattr(value, "cache_clear", None)) and getattr(value, "__module__", None) == name:
                value.cache_clear()


@contextmanager
def salted(n: int):
    """Draw the one-pass types' fresh pass `n` (0 is the release's) inside the block."""
    global _salt
    if type(n) is not int or n < 0:
        raise ValueError(f"a fresh pass is a whole number from 0, not {n!r}")
    before = _salt
    _salt = f"s{n}/" if n else ""
    if _salt != before:
        clear()
    try:
        yield
    finally:
        if _salt != before:
            _salt = before
            clear()
