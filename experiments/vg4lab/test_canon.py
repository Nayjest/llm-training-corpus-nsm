"""CPU checks for the Canon-A trial."""
import tomllib
import unittest
from copy import deepcopy

import torch
import torch.nn.functional as F

from experiments.vg4lab.canon import adapt, local_mix
from training import common
from training.model import build, sizes


def model(size="4xs", vocab=97):
    path = common.HERE / "configs" / (size + ".toml")
    return build(tomllib.loads(path.read_text(encoding="utf-8")), vocab, 0, 0)


def active():
    net = adapt(model())
    with torch.no_grad():
        for layer in net.model.layers:
            layer.taps.normal_(std=0.25)
    return net


class CanonTests(unittest.TestCase):
    def test_reference_fir(self):
        z = torch.randn(3, 10, 7, requires_grad=True)
        taps = torch.randn(4, z.shape[-1], requires_grad=True)
        kernel = taps.flip(0).T[:, None, :]
        wanted = z + F.conv1d(F.pad(z.transpose(1, 2), (3, 0)), kernel, groups=z.shape[-1]).transpose(1, 2)
        actual = local_mix(z, taps)
        torch.testing.assert_close(actual, wanted)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, (z, taps), grad),
                                   torch.autograd.grad(wanted, (z, taps), grad))

    def test_budget_and_shapes(self):
        for size in "sml":
            net = model(size + "-c-e10", 8192)
            total = sizes(net)["total"]
            adapt(net)
            n = sizes(net)["total"]
            self.assertTrue(0 <= total - n <= .001 * total, (size, total, n))
            self.assertIs(net.model.embed_tokens.weight, net.lm_head.weight)
            self.assertEqual(net.config.ffn_widths, [b.block.down.in_features for b in net.model.layers])
            ids = torch.randint(0, 8192, (2, 8))
            loss = net(ids, labels=ids, use_cache=False).loss
            loss.backward()
            for layer in net.model.layers:
                self.assertEqual(layer.taps.count_nonzero(), 0)
                self.assertTrue(torch.isfinite(layer.taps.grad).all())
                self.assertTrue((layer.taps.grad.norm(dim=1) > 0).all())
            del net, loss

    @torch.no_grad()
    def test_left_pad_cache_and_greedy(self):
        net = active().eval()
        ids = torch.tensor([[10, 15, 11, 12, 13, 14, 17], [9, 8, 7, 0, 3, 4, 5]])
        mask = torch.tensor([[1] * 7, [0, 0, 0, 1, 1, 1, 1]])
        full = net(ids, attention_mask=mask, use_cache=False).logits
        single = net(ids[1:, 3:], use_cache=False).logits
        torch.testing.assert_close(full[1:, 3:], single)
        for widths in ([1] * 7, [2, 3, 2], [6, 1]):
            start, cache = 0, None
            for width in widths:
                end = start + width
                result = net(ids[:, start:end], attention_mask=mask[:, :end], use_cache=True, past_key_values=cache)
                valid = mask[:, start:end].bool()
                torch.testing.assert_close(result.logits[valid], full[:, start:end][valid])
                cache, start = result.past_key_values, end
            self.assertTrue(all(x.shape[1] == 3 for x in cache._canon_history.values()))
        args = dict(attention_mask=mask, do_sample=False, max_new_tokens=5)
        self.assertTrue(torch.equal(net.generate(ids, use_cache=True, **args),
                                    net.generate(ids, use_cache=False, **args)))

    def test_compile_and_backward(self):
        net = active().train().model
        ref = deepcopy(net)
        decoder = torch.compile(net, backend="eager", fullgraph=True, dynamic=False)
        inputs = torch.randint(0, 97, (2, 10))
        actual = decoder(input_ids=inputs, use_cache=False).last_hidden_state
        wanted = ref(input_ids=inputs, use_cache=False).last_hidden_state
        torch.testing.assert_close(actual, wanted)
        inputs2 = inputs.clone()
        inputs2[:, -1] = (inputs2[:, -1] + 1) % 97
        future = decoder(input_ids=inputs2, use_cache=False).last_hidden_state
        torch.testing.assert_close(actual[:, :-1], future[:, :-1], rtol=0, atol=0)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        wanted.backward(grad)
        for a, b in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()

