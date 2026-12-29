"""CPU contract checks for the same-GPU activation timing harness."""
import unittest
from collections import Counter

import torch

from . import speed


class Speed(unittest.TestCase):
    def test_schedule(self):
        names = list(speed.REFERENCE)
        orders = list(speed.schedule(names))
        self.assertEqual(len(orders), 2 * len(names))
        for i, order in enumerate(orders):
            self.assertCountEqual(order, names)
            if i % 2:
                self.assertEqual(order, orders[i-1][::-1])
        for column in zip(*orders):
            self.assertEqual(Counter(column), Counter(names * 2))

    def test_ffn(self):
        self.assertEqual([speed.shape(s) for s in "sml"], [
            (32, 512, 256, 768), (32, 512, 384, 1024), (32, 512, 512, 1408)])
        data = speed.tensors((2, 8, 32, 96), "cpu")
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(data, speed.tensors((2, 8, 32, 96), "cpu"))))
        y = speed.step(speed.geglu, data)
        self.assertEqual([v.shape for v in y], [data[0].shape] + [v.shape for v in data[:3]])
        self.assertEqual(max(speed.compare(y, speed.step(speed.geglu, data)).values()), 0)
        with self.assertRaises(ValueError):
            speed.compare(y, speed.step(speed.swiglu, data))
        self.assertFalse(any(t.grad is not None for t in data))

    def test_fused_equations(self):
        # Check the kernel's CDF, product and two derivatives without a GPU.
        rng = torch.Generator().manual_seed(7)
        x = torch.randn(4, 10, 2 * 1408, generator=rng, dtype=torch.float64, requires_grad=True)
        dy = torch.randn(4, 10, 1408, generator=rng, dtype=torch.float64)
        y = speed.geglu(x)
        dx, = torch.autograd.grad(y, x, dy)
        g, u = x.detach().chunk(2, dim=-1)
        cdf = .5 * (1 + torch.erf(g * .7071067811865476))
        pdf = torch.exp(-.5 * g * g) * .3989422804014327
        torch.testing.assert_close(y, g * cdf * u)
        torch.testing.assert_close(dx, torch.cat([dy * u * (cdf + g * pdf), dy * g * cdf], dim=-1))

    def test_summary(self):
        report = speed.summarize([dict(vg2=10, other=5), dict(vg2=20, other=30), dict(vg2=8, other=4)])
        self.assertEqual(report["vg2"]["paired_time_change_pct"], 0)
        self.assertEqual(report["other"], {"median_ms": 5, "paired_time_change_pct": -50})

    @unittest.skipUnless(speed.triton and torch.cuda.is_available(), "CUDA and Triton required")
    def test_cuda(self):
        data = speed.tensors((2, 8, 32, 96), "cuda")
        for arm, fn in speed.kernels().items():
            speed.compare(speed.step(fn, data), speed.step(speed.REFERENCE[arm], data))


if __name__ == "__main__":
    unittest.main()
