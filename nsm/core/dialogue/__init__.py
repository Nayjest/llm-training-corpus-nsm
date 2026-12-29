"""Fresh, independently replayed chat instructions. No change to release record kinds."""
from collections import Counter
from dataclasses import dataclass
from functools import cache
import hashlib
import random

from nsm import release
from nsm.chat import corpus_of
from nsm.core.corpus import Item
from nsm.core.realize import Language
from . import replay, scenes
from .words import CODES

OPS = ("continue", "switch", "reverse", "more", "correct", "translate", "what_if",
       "clarify", "time", "recall")


@dataclass(frozen=True)
class Case:
    code: str
    op: str
    scene: tuple
    turns: tuple
    focus: int
    frames: tuple
    dest: str

    @property
    def messages(self):
        return [dict(role=role, content=text) for pair in self.turns
                for role, text in zip(("user", "assistant"), pair)]

    @property
    def text(self):
        return corpus_of(self.messages)

    def record(self):
        return dict(code=self.code, operation=self.op, scene=self.scene, focus=self.focus,
                    messages=self.messages, answer_language=self.dest or self.code)


def held(scene):
    # No seed, language, operation, direction, wording, names or focus in this split.
    return hashlib.sha256(("dialogue-v1:" + repr(scene)).encode()).digest()[0] < 48


@cache
def reserved(code):
    return release.Held.of(Language.load(code))


def safe(case):
    return not (reserved(case.code).shows(Item("instruction", text=case.text)) or
                case.dest and reserved(case.dest).shows(Item("instruction", text=case.turns[-1][1])))


def world(op, rng):
    if op == "continue":
        return scenes.sequence
    if op in ("switch", "correct") and rng.randrange(3) == 0:
        return scenes.trains
    if op in ("translate", "more", "reverse") and rng.randrange(3) == 0:
        return scenes.route
    if op in ("translate", "more", "reverse") or op == "recall" and rng.randrange(2):
        return scenes.listing
    return scenes.transfer


def draw(code, op, seed, testing=False, mirror=False):
    rng = random.Random(seed)
    thread = scenes.Thread(code, op, rng, testing)
    world(op, rng)(thread, mirror)
    if thread.focus < 0 or held(thread.scene) != testing:
        return None
    questions, replies = zip(*thread.turns)
    try:
        checked, frames = replay.read(code, questions)
    except Exception as error:
        raise ValueError(f"{code}/{op} seed {seed}: {thread.turns}") from error
    if checked != list(replies):
        raise ValueError(f"{code}/{op} seed {seed}: {thread.turns} vs {checked}")
    return Case(code, op, thread.scene, tuple(thread.turns), thread.focus, frames, thread.dest)


def stream(code, op, seed, *, testing=False, stats=None, contrast=False):
    """Independent per-cell streams. A new seed redraws the scenes; larger quotas extend a prefix."""
    if code not in CODES or op not in OPS:
        raise ValueError((code, op))
    rng = random.Random(f"dialogue-v1:{code}:{op}:{seed}")
    seen = set()
    stats = stats if stats is not None else Counter()
    while True:
        for _ in range(2000):
            nonce = rng.getrandbits(64)
            case = draw(code, op, nonce, testing)
            if not case:
                stats["wrong_split_or_degenerate"] += 1
                continue
            key = case.scene
            if key[0] == "week":
                # Only seven week anchors. Require a different sequence of advances as well.
                key += tuple(reply.count(",") + 1 for _, reply in case.turns)
            if key in seen:
                stats["duplicate"] += 1
                continue
            if not safe(case):
                stats["release_probe"] += 1
                continue
            if contrast:
                other = draw(code, op, nonce, testing, True)
                i = case.focus
                if (not other or not safe(other) or case.turns[i][0] != other.turns[i][0]
                        or case.turns[i][1] == other.turns[i][1]):
                    continue
            seen.add(key)
            yield (case, other) if contrast else case
            break
        else:
            raise ValueError(f"Exhausted dialogue draws for {code}/{op} after {len(seen)}")
