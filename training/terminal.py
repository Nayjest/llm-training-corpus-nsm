"""The terminal side of the loops of `training.ask` and `training.chat`:
colours, the prompt and line editing. No torch here, so the loops'
tests run where it is not installed."""

from __future__ import annotations

import importlib
import os
import re
import sys

COLOUR_CODE = re.compile(r"\033\[[0-9;]*m")


class Colours:
    def __init__(self, on: bool):
        code = (lambda c: f"\033[{c}m") if on else (lambda c: "")
        self.user, self.model, self.mark = code("36"), code("32"), code("33")
        self.dim, self.bold, self.reset = code("2"), code("1"), code("0")


def colours_on() -> bool:
    """ANSI colours, where the terminal shows them (NO_COLOR turns them off)."""
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle, mode = kernel.GetStdHandle(-11), ctypes.c_uint32()
        if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        kernel.SetConsoleMode(handle, mode.value | 0x0004)   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    return True


def line_editing(windows: bool = os.name == "nt") -> bool:
    """Arrow keys and history for `input()` from readline, where Python
    has it: not on Windows. There the console edits the line itself
    (arrows; up and down for history, F7 for a list of it), while
    pyreadline3, where installed, takes `input()` over and places the
    prompt by the console's cursor, which in terminals that print through
    VT sequences (an IDE's, Windows Terminal) lags behind what was
    printed: the prompt lands on a line above and writes over the
    model's last reply."""
    if windows:
        return False
    try:
        importlib.import_module("readline")
    except ImportError:
        return False
    return True


def prompt(text: str, editing: bool) -> str:
    """`text` as an `input()` prompt. With readline each colour code is
    marked as taking no room (\\001…\\002), or readline counts it in the
    prompt's width and redraws an edited line in the wrong place."""
    return COLOUR_CODE.sub(lambda code: f"\001{code.group()}\002", text) if editing else text


def quiet_loading() -> None:
    """No progress bar while the weights load: a loop's screen is the
    conversation."""
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()
