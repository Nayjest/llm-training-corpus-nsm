"""CPU correctness tests for the parallel and depth-attention experiments."""

import tomllib
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.fast_study.alternative import transform
from experiments.fast_study.model import build, rotary
from experiments.fast_study.run import EXTRA, make
from training.train import optimizer_of

ARMS = ("parallel", "attnres")
SHAPES = ("4xs", "3xs", "2xs", "xs", "s-c-e10", "m-c-e10", "l-c-e10")


def config(size="4xs"):
    path = Path(__file__).resolve().parents[2] / "training/configs" / f"qwen3-{size}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def packed(cfg, seed=3):
    return build(cfg, 128, 0, seed, "packed")


class AlternativeTests(unittest.TestCase):
    @torch.no_grad()
    def test_budget_and_shapes(self):
        for size in SHAPES:
            cfg = config(size)
            d, n = cfg["model"]["hidden_size"], cfg["model"]["layers"]
            queries = (n + 1) // 2
            reductions = {"parallel": n * d, "attnres": (3 * ((queries + 2) // 3) - queries) * d}
            for arm in ARMS:
                with self.subTest(size=size, arm=arm):
                    model = build(cfg, 8192, 0, 0, "packed").eval()
                    original = sum(p.numel() for p in model.parameters())
                    transform(model, arm)
                    self.assertFalse(any(m.training for m in model.modules()))
                    self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), original - reductions[arm])
                    logits = model(torch.tensor([[0, 5, 6, 8]]), use_cache=False).logits
                    self.assertEqual(logits.shape, (1, 4, 8192))
                    self.assertTrue(torch.isfinite(logits).all())
                    del model

    @torch.no_grad()
    def test_parallel_matches_independent_branches(self):
        cfg = config()
        source = packed(cfg).model.layers[0]
        fused = transform(packed(cfg), "parallel").model.layers[0]
        x = torch.randn(2, 7, cfg["model"]["hidden_size"])
        phases = rotary(torch.arange(7)[None, :], source.dim, cfg["model"]["rope_theta"])
        gate, up = source.gate_up(source.attn_norm(x)).chunk(2, dim=-1)
        mlp = source.down(F.silu(gate) * up)
        source.down.weight.zero_()
        attention, _ = source(x, phases, None, None, 0, None)
        result, _ = fused(x, phases, None, None, 0, None)
        torch.testing.assert_close(result, attention + mlp, atol=2e-6, rtol=2e-5)

    @torch.no_grad()
    def test_depth_attention_starts_uniform_then_reweights(self):
        cfg = config()
        cfg["model"]["layers"] = 5
        ref = packed(cfg)
        ref.model.layers[-1].down.weight[:, -1].zero_()
        model = transform(packed(cfg), "attnres")
        queries = [b.query for b in model.model.layers if b.query is not None]
        self.assertEqual(len(queries), 3)
        ids = torch.tensor([[0, 4, 7, 9], [0, 2, 11, 5]])
        expected = ref(ids, use_cache=False).logits
        torch.testing.assert_close(model(ids, use_cache=False).logits, expected, atol=2e-6, rtol=2e-5)
        queries[-1][0].fill_(1.)
        self.assertFalse(torch.allclose(model(ids, use_cache=False).logits, expected))

    def test_update_reload_and_cached_generation(self):
        cfg = config()
        ids = torch.tensor([[0, 7, 1, 4, 18, 19], [0, 0, 0, 9, 3, 5]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]])
        for arm in ARMS:
            model = transform(packed(cfg), arm)
            opt = optimizer_of(model, cfg["train"])
            model(ids, attention_mask=mask, labels=ids, use_cache=False).loss.backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                if name.endswith("query"):
                    self.assertGreater(p.grad.norm().item(), 0.)
            opt.step()
            reloaded = transform(packed(cfg, seed=4), arm)
            reloaded.load_state_dict(model.state_dict(), strict=True)
            with torch.no_grad():
                full = model.eval()(ids, attention_mask=mask, use_cache=False).logits
                torch.testing.assert_close(reloaded.eval()(ids, attention_mask=mask, use_cache=False).logits, full)
                prompt = reloaded(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
                step = reloaded(ids[:, -1:], attention_mask=mask, past_key_values=prompt.past_key_values, use_cache=True)
                torch.testing.assert_close(step.logits[:, -1], full[:, -1], atol=2e-6, rtol=2e-5)
                for cached in (True, False):
                    generated = reloaded.generate(ids, attention_mask=mask, use_cache=cached,
                                                  max_new_tokens=3, do_sample=False)
                    if cached:
                        expected = generated
                    else:
                        torch.testing.assert_close(generated, expected)

    def test_combined_interventions(self):
        cfg = config()
        ids = torch.tensor([[0, 3, 5, 6, 9]])
        budget = sum(p.numel() for p in make(cfg, 8192, 0, 0, "q").parameters())
        for arm in EXTRA:
            with self.subTest(arm=arm):
                model = make(cfg, 8192, 0, 0, arm)
                self.assertLessEqual(sum(p.numel() for p in model.parameters()), budget)
                model(ids, labels=ids, use_cache=False).loss.backward()
                for block in model.model.layers[1:]:
                    self.assertEqual(block.mix.item(), 0. if arm == "disabled" else .5)
                    self.assertEqual(block.mix.grad is None, arm in ("fixed", "disabled"))
                    if block.mix.grad is not None:
                        self.assertTrue(torch.isfinite(block.mix.grad))
                model.eval()
                with torch.no_grad():
                    whole = model(ids, use_cache=False).logits
                    prompt = model(ids[:, :-1], use_cache=True)
                    step = model(ids[:, -1:], past_key_values=prompt.past_key_values, use_cache=True)
                    torch.testing.assert_close(step.logits[:, -1], whole[:, -1], atol=2e-6, rtol=2e-5)
                if arm in ("hybrid", "fixed"):
                    with torch.no_grad():
                        for block in model.model.layers[1:]:
                            block.mix.zero_()
                        base = make(cfg, 8192, 0, 0, "parallel" if arm == "hybrid" else "reference")
                        torch.testing.assert_close(model(ids).logits, base(ids).logits)

    def test_reject_combinations(self):
        cfg = config()
        with self.assertRaises(ValueError):
            transform(packed(cfg), "unknown")
        with self.assertRaises(ValueError):
            transform(build(cfg, 128, 0, 3, "value1"), "parallel")
        with self.assertRaises(ValueError):
            transform(transform(packed(cfg), "attnres"), "parallel")


if __name__ == "__main__":
    unittest.main()
