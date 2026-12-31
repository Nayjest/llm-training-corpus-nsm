"""Run with python -m unittest experiments.vg4lab.test_attnres (CPU)."""
import tomllib
import unittest

import torch

from training import common
from training.model import build, sizes
from experiments.vg4lab.attnres import adapt, _read, _source


def _cfg(size):
    return tomllib.loads((common.HERE / "configs" / f"{size}-c-e10.toml").read_text(encoding="utf-8"))


def _small():
    cfg = _cfg("s")
    cfg["model"].update(hidden_size=64, layers=8, heads=2, kv_heads=2, head_dim=32, ffn=192)
    model = adapt(build(cfg, 97, 0, 0))
    assert len(model.model.layers) >= 3
    return model


class AttnResTests(unittest.TestCase):
    def test_attention_matches_stacked_reference(self):
        torch.manual_seed(7)
        values = [torch.randn(2, 4, 48, requires_grad=True) for _ in range(5)]
        eps = 1e-6
        blocks = tuple(_source(x, eps) for x in values)
        v = torch.stack(values, dim=0)
        query = torch.zeros(48, requires_grad=True)
        torch.testing.assert_close(_read(blocks, query), v.mean(0))
        query = (torch.randn(48) * 0.1).requires_grad_()
        scores = (torch.nn.functional.rms_norm(v, (48,), eps=eps) * query).sum(-1)
        ref = (scores.softmax(0).unsqueeze(-1) * v).sum(0)
        result = _read(blocks, query)
        torch.testing.assert_close(result, ref)
        grads = torch.autograd.grad(result.sum(), values + [query])
        expected = torch.autograd.grad(ref.sum(), values + [query])
        torch.testing.assert_close(grads, expected)

    def test_sizes_and_gradients(self):
        for size in "sml":
            cfg = _cfg(size)
            net = build(cfg, 8192, 0, 0).train()
            before = sizes(net)["total"]
            adapt(net)
            after = sizes(net)["total"]
            self.assertTrue(0 <= before - after < before * 0.001)
            self.assertIs(net.model.embed_tokens.weight, net.lm_head.weight)
            self.assertEqual(net.config.ffn_widths, [b.block.down.in_features for b in net.model.layers])
            queries = [p for name, p in net.named_parameters() if name.endswith("_query")]
            self.assertEqual(len(queries), 2 * len(net.model.layers))
            self.assertTrue(all(torch.count_nonzero(q) == 0 for q in queries))
            ids = torch.arange(16).reshape(2, 8)
            loss = net(ids, labels=ids, use_cache=False).loss
            loss.backward()
            for name, p in net.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertTrue(all(torch.count_nonzero(q.grad) > 0 for q in queries))
            del net, loss

    @torch.no_grad()
    def test_left_padded_cache(self):
        net = _small().eval()
        for name, p in net.named_parameters():
            if name.endswith("_query"):
                p.normal_(0, 0.03)
        ids = torch.tensor([[0, 0, 12, 4, 7, 9], [45, 50, 1, 37, 25, 16]])
        mask = (ids != 0).long()
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        full = net(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        prefix = net(ids[:, :4], attention_mask=mask[:, :4], position_ids=pos[:, :4], use_cache=True)
        past = prefix.past_key_values
        for i in [4, 5]:
            out = net(ids[:, i:i+1], attention_mask=mask[:, :i+1], position_ids=pos[:, i:i+1],
                      past_key_values=past, use_cache=True)
            past = out.past_key_values
            torch.testing.assert_close(out.logits[:, -1], full[:, i], atol=2e-5, rtol=2e-5)
        for i in range(len(ids)):
            unpadded = net(ids[i:i+1, mask[i].bool()], use_cache=False).logits
            torch.testing.assert_close(full[i, -1], unpadded[0, -1], atol=2e-5, rtol=2e-5)
        generated = net.generate(ids, attention_mask=mask, max_new_tokens=2, min_new_tokens=2, do_sample=False)
        self.assertEqual(generated.shape, (2, 8))

    def test_fullgraph_and_causality(self):
        net = _small().model.train()
        compiled = torch.compile(net, backend="eager", fullgraph=True, dynamic=False)
        ids = torch.arange(16).reshape(2, 8)
        out = compiled(input_ids=ids, use_cache=False).last_hidden_state
        ref = net(input_ids=ids, use_cache=False).last_hidden_state
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
        out.sum().backward()
        self.assertTrue(all(p.grad is not None for p in net.parameters()))
        ids[:, -1] += 1
        other = compiled(input_ids=ids, use_cache=False).last_hidden_state
        torch.testing.assert_close(out[:, :-1], other[:, :-1], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
