"""Small FP32 training-equivalence checks. No external compiler or GPU required."""

import unittest
from copy import deepcopy

import torch
import torch.nn.functional as F

from training.model import build
from training.train import optimizer_of
from training.value_gated import ValueGatedForCausalLM

from experiments.gated.performance.benchmark import packed_batches, recipe
from experiments.gated.performance.prototype import FusedLayer, backward_batch, backward_head, decoder_for, fuse_


def canonical(model, get):
    """Compare parameters, gradients or Adam moments in the control layout."""
    result = {name: get(p) for name, p in model.named_parameters()}
    for i, layer in enumerate(model.model.layers):
        if isinstance(layer, FusedLayer):
            prefix = f"model.layers.{i}."
            name = prefix + "block.qkv.weight"
            result[name], result[prefix + "gate"] = result[name].split(
                (3 * model.config.hidden_size, layer.block.heads))
    return result


class PerformanceTests(unittest.TestCase):
    def test_packed_rows_are_reproducible(self):
        cfg = recipe("xs")
        for size in ("s", "m", "l"):
            other = recipe(size)
            self.assertEqual(other["data"], cfg["data"])
            self.assertEqual(other["model"]["arch"], "value_gated")
        seqs, eos = packed_batches(cfg, seed=7, rows=4, context=128, samples=32)
        again, _ = packed_batches(cfg, seed=7, rows=4, context=128, samples=32)
        self.assertTrue(torch.equal(seqs, again))
        self.assertEqual(tuple(seqs.shape), (4, 128))
        self.assertTrue((seqs[:, 0] == eos).all())
        self.assertTrue((seqs[:, 1] >= 0).all())
        self.assertTrue((seqs < cfg["data"]["vocab"]).all())

    def test_chunk_zero_one_tail_and_oversize(self):
        torch.manual_seed(4)
        head = torch.nn.Linear(8, 23, bias=False)
        x = torch.randn(13, 8, requires_grad=True)
        y = torch.randint(0, 23, (13,))
        expected = F.cross_entropy(head(x), y)
        dx, dw = torch.autograd.grad(expected, (x, head.weight))
        for chunk in (0, 1, 4, 13, 20):
            with self.subTest(chunk=chunk):
                x.grad = head.weight.grad = None
                loss = backward_head(head, x, y, chunk)
                self.assertFalse(loss.requires_grad)
                torch.testing.assert_close(loss, expected.detach())
                torch.testing.assert_close(x.grad, dx)
                torch.testing.assert_close(head.weight.grad, dw)
        with self.assertRaises(ValueError):
            backward_head(head, x[:0], y[:0], 1)

    def test_chunk_bounds_logits_and_visits_decoder_once(self):
        head = torch.nn.Linear(8, 23, bias=False)
        active = torch.randn(13, 8, requires_grad=True)
        projections, visits = [], []
        head.register_forward_hook(lambda m, args, out: projections.append(tuple(out.shape)))
        active.register_hook(lambda grad: visits.append(tuple(grad.shape)))
        backward_head(head, active, torch.arange(13), 4)
        self.assertEqual(projections, [(4, 23), (4, 23), (4, 23), (1, 23)])
        self.assertEqual(visits, [(13, 8)])

    def test_logits_gradients_and_adamw(self):
        cfg = recipe("xs")
        cfg["model"].update(hidden_size=32, layers=3, heads=2, kv_heads=2,
                            head_dim=16, ffn=96, logit_scale=1.5)
        base = build(cfg, 97, 0, 3)
        self.assertIs(type(base), ValueGatedForCausalLM)
        with torch.no_grad():
            for i, layer in enumerate(base.model.layers):
                layer.gate.normal_(std=.05)
                if i:
                    layer.mix.fill_(.25 * i)
        batch = torch.tensor([[0, 13, 31, 0, 22, 0, -1], [0, 4, 11, 0, -1, -1, -1]])
        ids = batch.masked_fill(batch < 0, 0)
        labels = batch.masked_fill(batch < 0, -100)
        control = deepcopy(base)
        reference = control(ids, labels=labels, use_cache=False)
        reference.loss.backward()
        train = cfg["train"]
        opt = optimizer_of(control, train)
        grads = canonical(control, lambda p: p.grad.clone())
        torch.nn.utils.clip_grad_norm_(control.parameters(), train["clip"])
        opt.step()
        for variant in ("control", "fused", "chunked", "compile", "fused+chunked+compile"):
            with self.subTest(variant=variant):
                model = deepcopy(base)
                if "fused" in variant:
                    fuse_(model)
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 sum(p.numel() for p in base.parameters()))
                torch.testing.assert_close(canonical(model, lambda p: p), dict(base.named_parameters()),
                                           rtol=0, atol=0)
                other = optimizer_of(model, train)
                decoder = decoder_for(model, "eager" if "compile" in variant else None)
                loss = backward_batch(model, decoder, batch, 0, 3 if "chunked" in variant else 0)
                torch.testing.assert_close(loss, reference.loss, atol=1e-6, rtol=1e-6)
                logits = model.lm_head(decoder(input_ids=ids, use_cache=False).last_hidden_state)
                torch.testing.assert_close(logits, reference.logits, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(canonical(model, lambda p: p.grad), grads, atol=2e-6, rtol=2e-5)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train["clip"])
                other.step()
                torch.testing.assert_close(canonical(model, lambda p: p), dict(control.named_parameters()),
                                           atol=2e-6, rtol=2e-5)
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(canonical(model, lambda p: other.state[p][key]),
                                               canonical(control, lambda p: opt.state[p][key]),
                                               atol=2e-7, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
