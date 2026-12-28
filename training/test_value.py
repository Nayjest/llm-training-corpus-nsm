"""Small CPU checks for Value ×1. Run python -m unittest training.test_value."""

from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest

import torch
import torch.nn.functional as F

from training.model import build, sizes
from training.train import optimizer_of
from training.value import ValueConfig, ValueForCausalLM, from_native


IDS = torch.tensor([[0, 3, 5, 6, 9], [0, 0, 0, 7, 4]])
MASK = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])


def recipe():
    path = Path(__file__).parent / "configs" / "qwen3-4xs.toml"
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg["model"].update(backend="native", logit_scale=1.)
    return cfg


def native(**changes):
    cfg = recipe()
    cfg["model"].update(changes)
    return build(cfg, vocab=97, eos=0, seed=7)


def masked_loss(model):
    hidden = model.model(IDS, use_cache=False).last_hidden_state
    keep = MASK[:, 1:].bool()
    return F.cross_entropy(model.lm_head(hidden[:, :-1][keep]).float(), IDS[:, 1:][keep])


class ValueTests(unittest.TestCase):
    def test_research_weights_optimizer_and_update(self):
        from experiments.fast_study.run import make

        cfg = recipe()
        reference = make(cfg, 97, 0, 7, "value1")
        model = from_native(native())
        torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)
        self.assertEqual(list(dict(model.named_parameters())), list(dict(reference.named_parameters())))
        for net in (reference, model):
            opt = optimizer_of(net, cfg["train"])
            no_decay = {id(p) for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]}
            masked_loss(net).backward()
            for block in net.model.layers[1:]:
                self.assertIn(id(block.mix), no_decay)
                self.assertIn(id(block.qk_gain), no_decay)
                self.assertIsNotNone(block.mix.grad)
                self.assertTrue(torch.isfinite(block.mix.grad))
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["train"]["clip"])
            opt.step()
        torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(model(IDS, labels=IDS).loss, reference(IDS, labels=IDS).loss)

    @torch.no_grad()
    def test_budget_and_independent_weights(self):
        src = native().eval()
        model = from_native(src)
        cfg = src.config
        self.assertFalse(model.training)
        self.assertIs(model.lm_head.weight, model.get_input_embeddings().weight)
        self.assertIsNot(model.lm_head.weight, src.lm_head.weight)
        self.assertEqual(sizes(model)["total"], sizes(src)["total"] - 3 * cfg.hidden_size + cfg.num_hidden_layers - 1)
        self.assertIsNone(model.model.layers[0].mix)
        for block in model.model.layers[1:]:
            self.assertEqual(block.mix.item(), .5)
        gate, up = model.model.layers[-1].gate_up.weight.chunk(2)
        mlp = src.model.layers[-1].mlp
        torch.testing.assert_close(gate, mlp.gate_proj.weight[:-1])
        torch.testing.assert_close(up, mlp.up_proj.weight[:-1])
        torch.testing.assert_close(model.model.layers[-1].down.weight, mlp.down_proj.weight[:, :-1])

    @torch.no_grad()
    def test_cache_and_left_padded_generation(self):
        model = from_native(native()).eval()
        pos = (MASK.cumsum(dim=1) - 1).clamp_min(0)
        whole = model(IDS, attention_mask=MASK, position_ids=pos, use_cache=False)
        cache = model(IDS[:, :-2], attention_mask=MASK[:, :-2], position_ids=pos[:, :-2],
                      use_cache=True).past_key_values
        for i in (3, 4):
            out = model(IDS[:, i:i+1], attention_mask=MASK[:, :i+1], position_ids=pos[:, i:i+1],
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
            torch.testing.assert_close(out.logits[:, -1], whole.logits[:, i], atol=2e-6, rtol=2e-5)
            cache = out.past_key_values
        self.assertEqual(cache.get_seq_length(), IDS.size(1))
        opts = dict(attention_mask=MASK, max_new_tokens=5, do_sample=False,
                    pad_token_id=0, eos_token_id=[0, 96])
        self.assertTrue(torch.equal(model.generate(IDS, **opts), model.generate(IDS, use_cache=False, **opts)))

    @torch.no_grad()
    def test_save_reload(self):
        model = from_native(native()).eval()
        model.model.layers[-1].mix.fill_(.125)
        with TemporaryDirectory() as path:
            model.save_pretrained(path)
            restored = ValueForCausalLM.from_pretrained(path, local_files_only=True)
            self.assertEqual(restored.config.model_type, "nsm_value")
            self.assertIs(restored.lm_head.weight, restored.model.embed_tokens.weight)
            torch.testing.assert_close(model.state_dict(), restored.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(model(IDS).logits, restored(IDS).logits)

    def test_reject_incompatible_inputs(self):
        with self.assertRaisesRegex(ValueError, "logit_scale"):
            from_native(native(logit_scale=4.))
        with self.assertRaisesRegex(ValueError, "tied"):
            from_native(native(tie_embeddings=False))
        with self.assertRaisesRegex(ValueError, "value_residual"):
            ValueConfig(value_residual=False)
        with self.assertRaises(TypeError):
            from_native(native(backend="packed"))


if __name__ == "__main__":
    unittest.main()
