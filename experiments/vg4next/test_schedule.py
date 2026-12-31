import unittest

import torch

from experiments.vg4lab.delta import _chunks
from experiments.vg4next.fast_chunks import parallel, grouped, wide


class SchedulingTests(unittest.TestCase):
    def test_equivalence_to_vg4(self):
        for length in (1, 67, 512):
            torch.manual_seed(length)
            q, k, e, z, g = (torch.randn(2, 3, length, 16, dtype=torch.float64, requires_grad=True)
                             for _ in range(5))
            k = torch.nn.functional.normalize(k, dim=-1)
            e = e.sigmoid() * k
            state = torch.randn(2, 3, 16, 16, dtype=q.dtype, requires_grad=True)
            decay = -torch.nn.functional.softplus(g - 4.0).clamp_max(.125)
            inputs = (q, k, e, z, decay, state)
            want = _chunks(*inputs)
            upstream = tuple(torch.randn_like(t) for t in want)
            grad = torch.autograd.grad(want, inputs, upstream, retain_graph=True)
            for op in (parallel, grouped, wide):
                with self.subTest(op=op.__name__, length=length):
                    got = op(*inputs)
                    torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-8)
                    actual_grad = torch.autograd.grad(got, inputs, upstream, retain_graph=True)
                    torch.testing.assert_close(actual_grad, grad, atol=1e-9, rtol=1e-8)

