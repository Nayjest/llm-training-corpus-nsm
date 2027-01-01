"""CPU correctness tests for the dense vg5 RMSNorm + Canon experiment."""
import importlib.util
import sys
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.vg6lab import fused
from training.model import build
from training.test_value_gated import IDS, MASK, recipe
from training.value_gated import _canon


class _Pointer:
    def __init__(self, tensor, offset=0):
        self.data = tensor.view(-1)
        self.offset = offset

    def __add__(self, offset):
        return _Pointer(self.data, self.offset + offset)

    def valid(self, mask):
        index = self.offset[mask]
        assert torch.all((index >= 0) & (index < self.data.numel()))
        return index


def _load(ptr, mask, other):
    result = torch.full(mask.shape, other, dtype=ptr.data.dtype)
    result[mask] = ptr.data[ptr.valid(mask)]
    return result


def _store(ptr, value, mask):
    ptr.data[ptr.valid(mask)] = value[mask]


def _cpu_kernels():
    """Execute the actual kernels as Python on CPU, including the tile boundary masks."""
    tl = SimpleNamespace(constexpr=int, float32=torch.float32, load=_load, store=_store,
                         arange=torch.arange, rsqrt=torch.rsqrt, sum=torch.sum,
                         full=lambda shape, val, dtype: torch.full(shape, val, dtype=dtype))

    class Jit:
        def __init__(self, fn):
            self.fn = fn

        def __call__(self, *args):
            return self.fn(*args)

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                args = [_Pointer(x) if torch.is_tensor(x) else x for x in args]
                for i in range(grid[0]):
                    tl.program_id = lambda axis, pid=i: torch.tensor(pid)
                    self(*args)
            return launch

    triton = SimpleNamespace(language=tl, jit=Jit, cdiv=lambda x, y: (x + y - 1) // y,
                             next_power_of_2=lambda x: 1 << (x - 1).bit_length())
    spec = importlib.util.spec_from_file_location("_cpu_fused", fused.__file__)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"triton": triton, "triton.language": tl}):
        spec.loader.exec_module(module)
    return module


class FusionTests(unittest.TestCase):
    def test_kernel_outputs_and_gradients(self):
        sim = _cpu_kernels()
        torch.manual_seed(4902)
        for width, length in ((320, 1), (448, 3), (576, 16), (320, 17), (448, 31), (576, 51)):
            with self.subTest(width=width, length=length):
                x = torch.randn(2, length, width, requires_grad=True)
                norm = torch.nn.RMSNorm(width, eps=1e-6)
                norm.weight.detach().uniform_(.5, 1.5)
                taps = torch.empty(4, width).normal_(std=.2).requires_grad_()
                got = sim.Fused.apply(x, norm.weight, taps, norm.eps)
                want = _canon(norm(x), taps)
                torch.testing.assert_close(got, want)
                args = (x, norm.weight, taps)
                # A non-contiguous upstream gradient must work, too.
                dy = torch.randn(2, width, length).transpose(1, 2)
                torch.testing.assert_close(torch.autograd.grad(got, args, dy),
                                           torch.autograd.grad(want, args, dy),
                                           rtol=2e-5, atol=2e-5)

    def test_fallback_dense_compiled_and_cached(self):
        net = build(recipe(), 97, 0, 7).train()
        for layer in net.model.layers:
            layer.taps.detach().normal_(std=.2)
        ref = deepcopy(net)
        ids = tuple(map(id, net.parameters()))
        self.assertIs(fused.adapt(net), net)
        self.assertEqual(ids, tuple(map(id, net.parameters())))
        self.assertEqual(tuple(net.state_dict()), tuple(ref.state_dict()))
        compiled = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
        got = compiled(IDS, use_cache=False).last_hidden_state
        mask = torch.ones(2, 1, 5, 5, dtype=torch.bool).tril()
        want = ref.model(IDS, attention_mask=mask, use_cache=False).last_hidden_state
        torch.testing.assert_close(got, want)
        dy = torch.randn_like(got)
        got.backward(dy)
        want.backward(dy)
        for actual, expected in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-4, rtol=1e-4)
        with torch.no_grad():
            args = dict(attention_mask=MASK, use_cache=True, do_sample=False, max_new_tokens=3)
            torch.testing.assert_close(net.eval().generate(IDS, **args), ref.eval().generate(IDS, **args))


if __name__ == "__main__":
    unittest.main()
