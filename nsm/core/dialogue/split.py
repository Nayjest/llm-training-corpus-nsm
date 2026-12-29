"""Language-independent scene families for both the sampler and the probes."""
import hashlib


def transfer_key(x, y, amount):
    # A new noun or swapping the two balances does not make a new problem.
    return ("transfer", min(x, y), max(x, y), amount)


def family(scene):
    if scene[0] == "series":
        # Group overlapping windows of any length, including reversed runs.
        step = abs(scene[2] - scene[1])
        return ("series", step, scene[1] % step)
    return scene


def held(scene):
    return hashlib.sha256(("dialogue-v1:" + repr(family(scene))).encode()).digest()[0] < 48
