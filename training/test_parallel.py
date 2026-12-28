"""CPU contracts for the parallel decoder and its local Transformers format."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Qwen3ForCausalLM

from training.model import build, config_of, export, load_export, prepare, scale_readout
from training.parallel import ParallelConfig, ParallelForCausalLM, from_native
from training.train import optimizer_of

IDS = torch.tensor([[0, 7, 9, 2, 1, 4], [0, 0, 0, 12, 4, 8]])
MASK = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]])


def recipe(**changes):
    path = Path(__file__).parent / "configs/qwen3-4xs.toml"
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg["model"].update(backend="native", **changes)
    return cfg


def native(cfg):
    torch.manual_seed(7)
    return Qwen3ForCausalLM(config_of(cfg, vocab=257, eos=0))


def update(model, cfg):
    opt = optimizer_of(model, cfg["train"])
    hidden = model.model(IDS, use_cache=False).last_hidden_state
    kept = MASK[:, 1:].bool()
    logits = model.lm_head(hidden[:, :-1][kept]).float()
    loss = F.cross_entropy(logits, IDS[:, 1:][kept])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip"])
    opt.step()
    return opt


class ParallelTests(unittest.TestCase):
    def test_exact_research_weights_logits_gradients_and_optimizer(self):
        from experiments.fast_study.run import make

        # Cover both head dimensions used across the seven training sizes.
        for dim in (32, 64):
            with self.subTest(head_dim=dim):
                cfg = recipe(head_dim=dim, hidden_size=2 * dim)
                expected = make(cfg, 257, 0, 7, "parallel")
                source = native(cfg)
                rng = torch.get_rng_state()
                model = from_native(source)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertIsNot(model.lm_head.weight, source.lm_head.weight)
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                self.assertEqual(list(dict(model.named_parameters())), list(dict(expected.named_parameters())))
                torch.testing.assert_close(model.state_dict(), expected.state_dict(), rtol=0, atol=0)
                params = dict(attention_mask=MASK, position_ids=(MASK.cumsum(-1) - 1).clamp_min(0),
                              labels=IDS.masked_fill(MASK == 0, -100), use_cache=False)
                with torch.no_grad():
                    a, b = model(IDS, **params), expected(IDS, **params)
                    torch.testing.assert_close(a.logits, b.logits, rtol=0, atol=0)
                    torch.testing.assert_close(a.loss, b.loss, rtol=0, atol=0)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        torch.testing.assert_close(model(IDS, **params).logits, expected(IDS, **params).logits,
                                                   rtol=0, atol=0)

                actual_opt, expected_opt = update(model, cfg), update(expected, cfg)
                for p, q in zip(model.parameters(), expected.parameters(), strict=True):
                    self.assertIsNotNone(p.grad)
                    torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
                torch.testing.assert_close(model.state_dict(), expected.state_dict(), rtol=0, atol=0)
                torch.testing.assert_close(actual_opt.state_dict(), expected_opt.state_dict(), rtol=0, atol=0)

    def test_reload_and_generation(self):
        cfg = recipe(arch="parallel")
        model = build(cfg, 257, 0, 7)
        self.assertIsInstance(model, ParallelForCausalLM)
        update(model, cfg)
        model.eval()
        with torch.no_grad(), TemporaryDirectory() as path:
            export(model, Path(path))
            info = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(info["model_type"], "nsm_parallel")
            self.assertEqual(info["architectures"], ["ParallelForCausalLM"])
            self.assertNotIn("auto_map", info)
            loaded, details = load_export(path, local_files_only=True, output_loading_info=True)
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
                self.assertFalse(details.get(key), details)
            self.assertIsInstance(loaded.config, ParallelConfig)
            self.assertIs(prepare(loaded, cfg["model"], from_export=True), loaded)
            self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
            torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)
            auto = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            self.assertIsInstance(auto, ParallelForCausalLM)
            expected = model(IDS, attention_mask=MASK, use_cache=False).logits
            torch.testing.assert_close(auto(IDS, attention_mask=MASK, use_cache=False).logits, expected)
            prefix = loaded(IDS[:, :-1], attention_mask=MASK[:, :-1], use_cache=True)
            last = loaded(IDS[:, -1:], attention_mask=MASK, past_key_values=prefix.past_key_values,
                          use_cache=True, logits_to_keep=1)
            torch.testing.assert_close(last.logits[:, -1], expected[:, -1], atol=2e-6, rtol=2e-5)
            opts = dict(attention_mask=MASK, max_new_tokens=5, do_sample=False, pad_token_id=0)
            torch.testing.assert_close(model.generate(IDS, use_cache=False, **opts),
                                       loaded.generate(IDS, use_cache=True, **opts))

    def test_reject_incompatible_inputs(self):
        source = native(recipe()).eval()
        model = from_native(source)
        self.assertFalse(model.training)
        with self.assertRaises(TypeError):
            from_native(model)
        with self.assertRaises(ValueError):
            ParallelConfig.from_dict(source.config.to_dict())
        with self.assertRaises(ValueError):
            from_native(native(recipe(tie_embeddings=False)))
        with self.assertRaises(ValueError):
            from_native(native(recipe(kv_heads=1)))
        scale_readout(source, {"logit_scale": 4.})
        with self.assertRaises(ValueError):
            from_native(source)


if __name__ == "__main__":
    unittest.main()
