"""Isolate attention/FFN scheduling and filter placement from all other changes."""
import unittest
import tomllib

import torch

from experiments.vg6lab.run import ARMS, candidate
from training import common, train


def make(size, arm):
    cfg = tomllib.loads((common.HERE / 'configs' / (size+'-c-e10.toml')).read_text())
    return candidate(cfg, 8192, 0, 0, arm)


class Arms(unittest.TestCase):
    def test_equal_budgets_and_attention_initialization(self):
        for size in 'sml':
            ref = make(size, 'vg5')
            budget = train.sizes(ref)['total']
            for arm in ARMS[1:]:
                net = make(size, arm)
                self.assertTrue(.999*budget <= train.sizes(net)['total'] <= budget)
                for i, (x, y) in enumerate(zip(ref.model.layers, net.model.layers, strict=True)):
                    self.assertTrue(torch.equal(x.block.qkv.weight, y.block.qkv.weight))
                    self.assertEqual(y.parallel_ffn, arm == 'parallel')
                    expected = arm != 'selective' or i == 0 or y.edit is not None
                    self.assertEqual(y.taps is not None, expected)
                del net

    def test_parallel_feed_forward_input(self):
        ids = torch.arange(65).unsqueeze(0)
        for arm in ('vg5', 'parallel'):
            model = make('s', arm)
            values = []
            layer = model.model.layers[0]
            for norm in (layer.block.attn_norm, layer.block.ffn_norm):
                norm.register_forward_pre_hook(lambda module, args: values.append(args[0].detach()))
            model(ids, use_cache=False)
            self.assertEqual(torch.equal(*values), arm == 'parallel')

    def test_static_graph_and_cached_decoding(self):
        ids = torch.randint(1, 8192, (2, 69))
        mask = torch.ones_like(ids)
        mask[0, :23] = 0
        for arm in ('selective', 'parallel'):
            net = make('s', arm).train()
            compiled = torch.compile(net.model, backend='eager', fullgraph=True, dynamic=False)
            loss, _ = train.text_loss(net, compiled, ids, 2, 0)
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
            with torch.no_grad():
                net.eval()
                for layer in net.model.layers:
                    if layer.taps is not None:
                        layer.taps.normal_(std=.2)
                cache = net(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True).past_key_values
                got = net(ids[:, -1:], attention_mask=mask, past_key_values=cache, use_cache=True)
                direct = net(ids, attention_mask=mask, use_cache=False)
                torch.testing.assert_close(got.logits[:, -1], direct.logits[:, -1], atol=1e-5, rtol=1e-4)
