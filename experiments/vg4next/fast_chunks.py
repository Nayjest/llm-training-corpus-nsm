"""Evaluate alternate schedules for the same vg4 delta recurrence."""
import torch
from experiments.vg4lab.delta import _chunks


def parallel(q, k, e, z, log_decay, state, chunk=64):
    """Keep the chunk boundaries serial. Batch all independent reads."""
    batch, heads, length, dim = q.shape
    if length == 1 or length % chunk:
        return _chunks(q, k, e, z, log_decay, state, chunk)
    n = length // chunk

    def split(t):
        return t.reshape(batch, heads, n, chunk, dim)

    gamma = split(log_decay).cumsum(-2).exp()
    keys = (split(k) / gamma).transpose(-2, -1)
    erase = split(e) * gamma
    query = split(q) * gamma
    # unitriangular=True ignores the diagonal and upper triangle.
    solved = torch.linalg.solve_triangular(erase @ keys, torch.cat((split(z), erase), -1),
                                           upper=False, unitriangular=True)
    values, reads = solved.chunk(2, dim=-1)
    scores = (query @ keys).tril()
    states, edits = [], []
    ends = gamma[:, :, :, -1].unsqueeze(-1)
    for u, r, end, k_i in zip(values.unbind(2), reads.unbind(2), ends.unbind(2), keys.unbind(2)):
        states.append(state)
        change = u - r @ state
        edits.append(change)
        state = end * (state + k_i @ change)
    y = query @ torch.stack(states, 2) + scores @ torch.stack(edits, 2)
    return y.flatten(2, 3), state


def grouped(q, k, e, z, log_decay, state, chunk=64):
    """Pair the two reads from the same boundary state and the two writes."""
    batch, heads, length, dim = q.shape
    if length == 1 or length % chunk:
        return _chunks(q, k, e, z, log_decay, state, chunk)
    n = length // chunk

    def split(t):
        return t.reshape(batch, heads, n, chunk, dim)

    gamma = split(log_decay).cumsum(-2).exp()
    keys = (split(k) / gamma).transpose(-2, -1)
    erase = split(e) * gamma
    query = split(q) * gamma
    solved = torch.linalg.solve_triangular(erase @ keys, torch.cat((split(z), erase), -1),
                                           upper=False, unitriangular=True)
    values, reads = solved.chunk(2, dim=-1)
    scores = (query @ keys).tril()
    ends = gamma[:, :, :, -1].unsqueeze(-1)
    outputs = []
    left, right = torch.cat((reads, query), -2), torch.cat((scores, keys), -2)
    for u, a, b, end in zip(values.unbind(2), left.unbind(2), right.unbind(2), ends.unbind(2)):
        correction, held = (a @ state).chunk(2, dim=-2)
        out, write = (b @ (u - correction)).split((chunk, dim), dim=-2)
        outputs.append(held + out)
        state = end * (state + write)
    return torch.cat(outputs, dim=-2), state


def wide(q, k, e, z, log_decay, state, chunk=64):
    """Same schedule with four 128-token chunks. Do not select if error grows."""
    return _chunks(q, k, e, z, log_decay, state, 128)

