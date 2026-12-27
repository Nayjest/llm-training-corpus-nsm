"""Records built once for the tests of one process.

    setUpModule, tearDownModule = shared.start, shared.stop

A one-pass type has no way to make a few of its records: asked for four
it makes them all. Several test modules read all of them, the same ones
(`names.marked` of the same language), and building them is nearly all
the time those tests take. Between `start` and `stop` a type's
`records(lang)` is built the first time and given again after that, in
every test module of the process that asks for it; `nsm.ci` runs those
modules in one (`TOGETHER`).

Only for tests that read the records as the corpus has them. A test that
changes how they are made (`mock.patch` of a module's insides) must not
use it, so outside `start` and `stop` every call builds anew.
"""

from __future__ import annotations

import functools
import importlib
from types import ModuleType
from typing import Callable

from nsm.core.kinds import ONE_PASS

MODULES = (*ONE_PASS, "meaning", "chatfacts")     # `chatfacts` makes four of the types
_BUILT: dict[tuple, tuple] = {}                   # the call → the language, held so its id stays its own; the records
_OWN: dict[ModuleType, Callable] = {}             # the functions set aside while sharing


def _once(name: str, own: Callable) -> Callable:
    @functools.wraps(own)
    def records(lang, *more):
        if not all(isinstance(m, str) for m in more):       # a random stream: another call, other draws
            return own(lang, *more)
        key = (name, id(lang), more)
        if key not in _BUILT:
            _BUILT[key] = (lang, tuple(own(lang, *more)))
        return list(_BUILT[key][1])                         # a list of the caller's own
    return records


def start() -> None:
    for name in MODULES:
        module = importlib.import_module(f"nsm.core.{name}")
        if module not in _OWN:
            _OWN[module] = module.records
            module.records = _once(name, module.records)


def stop() -> None:
    while _OWN:
        module, own = _OWN.popitem()
        module.records = own
