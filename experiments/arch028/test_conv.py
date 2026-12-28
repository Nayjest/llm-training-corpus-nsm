"""CPU checks for dynamic QKV training and greedy generation."""

import unittest

import torch
import torch.nn.functional as F

from experiments.arch028.conv import transform
from training.model import build, sizes
from training.test_value_gated import IDS, MASK, recipe, update
from training.train import optimizer_of, text_loss


class ConvTests(unittest.TestCase):
    @torch.no_grad()
    def test_exact_budget(self):
        for size in ("4xs", "3xs", "2xs", "xs", "s", "m", "l-c-e10"):
            with self.subTest(size=size):
                cfg = recipe(size)
                net = build(cfg, cfg["data"]["vocab"], 0, 7)
                budget = sizes(net)
                self.assertIs(transform(net), net)
                self.assertEqual(sizes(net), budget)
                self.assertEqual(net.config.model_type, "nsm_value_gated")
                self.assertIs(net.lm_head.weight, net.model.embed_tokens.weight)
                for layer in net.model.layers:
                    self.assertEqual(layer.block.down.in_features % 8, 0)
                    self.assertEqual(layer.block.gate_up.out_features, 2 * layer.block.down.in_features)
                self.assertEqual(net(IDS, use_cache=False).logits.shape, (*IDS.shape, net.config.vocab_size))
                del net

    @torch.no_grad()
    def test_filter_matches_token_loop(self):
        net = transform(build(recipe(), 97, 0, 7))
        layer = net.model.layers[0]
        b = layer.block
        d = net.config.hidden_size
        # Exercise input-dependent weights beyond the static initialization.
        b.qkv.weight[3 * d:].normal_(std=.02)
        z = b.attn_norm(net.model.embed_tokens(IDS))
        raw = F.linear(z, b.qkv.weight[:3 * d])
        expected = raw.clone()
        for t in range(z.size(1)):
            taps = F.linear(z[:, t], b.qkv.weight[3 * d:]).view(len(z), 4, 3 * b.heads)
            for lag in range(min(t + 1, 4)):
                dynamic = taps[:, lag].repeat_interleave(b.dim, dim=-1)
                expected[:, t] += raw[:, t - lag] * (dynamic + layer.conv_bias.view(4, -1)[lag])
        actual, _ = layer._project(z, None, None, 0)
        torch.testing.assert_close(actual.flatten(2), expected)

    def test_fullgraph_training(self):
        cfg = recipe()
        net = transform(build(cfg, 97, 0, 7))
        opt = optimizer_of(net, cfg["train"])
        batch = torch.randint(0, 97, (2, cfg["model"]["context"]))
        batch[1, -3:] = -1
        compiled = torch.compile(net.model, backend="eager", dynamic=False, fullgraph=True)
        loss, count = text_loss(net, compiled, batch, 2, 0)
        self.assertEqual(count.item(), batch.numel() - 5)
        with torch.no_grad():
            torch.testing.assert_close(loss, text_loss(net, net.model, batch, 2, 0)[0])
        loss.backward()
        d = net.config.hidden_size
        for layer in net.model.layers:
            w = layer.block.qkv.weight
            self.assertEqual(w[3 * d:].count_nonzero().item(), 0)
            for grad in (w.grad[3 * d:], layer.conv_bias.grad):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertTrue((grad.view(4, 3, -1).abs().sum(-1) > 0).all())
        opt.step()
        self.assertTrue(all(layer.block.qkv.weight[3 * d:].count_nonzero() for layer in net.model.layers))

    def test_left_padding_and_independent_caches(self):
        cfg = recipe()
        net = transform(build(cfg, 97, 0, 7))
        update(net, optimizer_of(net, cfg["train"]))
        net.eval()
        with torch.no_grad():
            ids = IDS.masked_fill(MASK == 0, 53)
            full = net(ids, attention_mask=MASK, use_cache=False).logits
            single = net(ids[1:, 2:], use_cache=False).logits
            torch.testing.assert_close(full[1:, 2:], single)
            cache = net(ids[:, :2], attention_mask=MASK[:, :2], use_cache=True).past_key_values
            other = net(ids[:1, :1], use_cache=True).past_key_values
            middle = net(ids[:, 2:4], attention_mask=MASK[:, :4], past_key_values=cache, use_cache=True)
            torch.testing.assert_close(middle.logits, full[:, 2:4])
            tail = net(ids[:1, 1:], past_key_values=other, use_cache=True)
            torch.testing.assert_close(tail.logits, full[:1, 1:])
            last = net(ids[:, -1:], attention_mask=MASK, past_key_values=cache, use_cache=True)
            torch.testing.assert_close(last.logits, full[:, -1:])
            args = dict(attention_mask=MASK, do_sample=False, max_new_tokens=5)
            self.assertTrue(torch.equal(net.generate(ids, use_cache=True, **args),
                                        net.generate(ids, use_cache=False, **args)))


if __name__ == "__main__":
    unittest.main()
