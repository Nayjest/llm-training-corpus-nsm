"""CPU checks for the packed Qwen3 layout. Run python -m unittest training.test_packed."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest

import torch
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM

from training.model import build, config_of, export, prepare, scale_readout, sizes
from training.packed import PackedForCausalLM, pack, unpack
from training.train import optimizer_of


CONFIGS = Path(__file__).parent / "configs"
IDS = torch.tensor([[0, 7, 9, 2, 1, 4], [0, 0, 0, 12, 4, 8]])
MASK = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]])
TRAIN = {"lr": .001, "weight_decay": .1, "betas": [.9, .95]}


def reference(size="4xs", scale=1., **options):
    cfg = tomllib.loads((CONFIGS / f"qwen3-{size}.toml").read_text(encoding="utf-8"))
    cfg["model"].update(options, arch="qwen3", logit_scale=scale)
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(config_of(cfg, vocab=257, eos=0))
    scale_readout(model, cfg["model"])
    with torch.no_grad():
        # The default unit gains would hide an accidental Q/K swap.
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.uniform_(.6, 1.4)
            layer.self_attn.k_norm.weight.uniform_(.4, 1.1)
    return model


def masked_loss(model):
    hidden = model.model(IDS, use_cache=False).last_hidden_state
    keep = MASK[:, 1:].bool()
    logits = model.lm_head(hidden[:, :-1][keep]).float()
    return F.cross_entropy(logits, IDS[:, 1:][keep])


class PackedTests(unittest.TestCase):
    @torch.no_grad()
    def test_all_widths_and_native_round_trip(self):
        for size in ("4xs", "3xs", "2xs", "xs", "s", "m", "l-c-e10"):
            with self.subTest(size=size):
                native = reference(size).eval()
                rng = torch.get_rng_state()
                packed = pack(native)
                self.assertIsInstance(packed, PackedForCausalLM)
                self.assertFalse(packed.training)
                self.assertEqual(sizes(native), sizes(packed))
                self.assertIs(packed.lm_head.weight, packed.model.embed_tokens.weight)
                self.assertIsNot(native.lm_head.weight, packed.lm_head.weight)
                a, b = native(IDS, use_cache=False), packed(IDS, use_cache=False)
                torch.testing.assert_close(a.logits, b.logits, atol=1e-5, rtol=2e-5)
                restored = unpack(packed)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertIs(type(restored), Qwen3ForCausalLM)
                self.assertFalse(restored.training)
                torch.testing.assert_close(native.state_dict(), restored.state_dict(), atol=0, rtol=0)
                del native, packed, restored

    def test_masked_gradients_and_optimizer_groups(self):
        for scale in (1, 4):
            with self.subTest(scale=scale):
                native = reference(scale=scale)
                packed = pack(native)
                loss, other = masked_loss(native), masked_loss(packed)
                torch.testing.assert_close(loss, other)
                loss.backward()
                other.backward()
                opt = optimizer_of(packed, TRAIN)
                no_decay = {id(p) for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]}
                for block, layer in zip(packed.model.layers, native.model.layers, strict=True):
                    self.assertIn(id(block.qk_gain), no_decay)
                    self.assertNotIn(id(block.qkv.weight), no_decay)
                    attn, mlp = layer.self_attn, layer.mlp
                    rows = [
                        (block.qk_gain, [attn.q_norm, attn.k_norm]),
                        (block.qkv.weight, [attn.q_proj, attn.k_proj, attn.v_proj]),
                        (block.gate_up.weight, [mlp.gate_proj, mlp.up_proj]),
                        (block.out.weight, [attn.o_proj]), (block.down.weight, [mlp.down_proj]),
                        (block.attn_norm.weight, [layer.input_layernorm]),
                        (block.ffn_norm.weight, [layer.post_attention_layernorm]),
                    ]
                    for param, sources in rows:
                        expected = torch.cat([s.weight.grad for s in sources])
                        torch.testing.assert_close(param.grad, expected, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(packed.lm_head.weight.grad, native.lm_head.weight.grad,
                                           atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(packed.model.norm.weight.grad, native.model.norm.weight.grad)

    @torch.no_grad()
    def test_left_padding_cached_decoding_and_loss(self):
        native = reference(scale=4).eval()
        packed = pack(native)
        pos = (MASK.cumsum(dim=1) - 1).clamp_min(0)
        labels = IDS.masked_fill(MASK == 0, -100)
        opts = dict(attention_mask=MASK, position_ids=pos, labels=labels, use_cache=False)
        whole = native(IDS, **opts)
        other = packed(inputs_embeds=packed.get_input_embeddings()(IDS), **opts)
        torch.testing.assert_close(whole.logits, other.logits)
        torch.testing.assert_close(whole.loss, other.loss)
        cache = packed(IDS[:, :-2], attention_mask=MASK[:, :-2], position_ids=pos[:, :-2],
                       use_cache=True).past_key_values
        for i in (4, 5):
            out = packed(IDS[:, i:i+1], attention_mask=MASK[:, :i+1], position_ids=pos[:, i:i+1],
                         past_key_values=cache, use_cache=True, logits_to_keep=1)
            torch.testing.assert_close(out.logits[:, -1], whole.logits[:, i], atol=2e-6, rtol=2e-5)
            cache = out.past_key_values
        self.assertEqual(cache.get_seq_length(), IDS.size(1))
        args = dict(attention_mask=MASK, max_new_tokens=8, do_sample=False, pad_token_id=0,
                    eos_token_id=[0, 96])
        self.assertTrue(torch.equal(native.generate(IDS, **args), packed.generate(IDS, **args)))

    @torch.no_grad()
    def test_bfloat16_autocast(self):
        model = reference("s").eval()
        packed = pack(model)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = model(IDS, use_cache=False).logits
            actual = packed(IDS, use_cache=False).logits
        torch.testing.assert_close(expected, actual)

    @torch.no_grad()
    def test_native_export_after_training(self):
        for scale in (1, 4):
            with self.subTest(scale=scale), TemporaryDirectory() as folder:
                packed = pack(reference(scale=scale)).eval()
                packed.model.layers[0].qkv.weight.add_(.002)
                packed.model.layers[1].gate_up.weight.mul_(.75)
                packed.model.norm.weight.fill_(.875)
                expected = packed(IDS).logits
                native = unpack(packed)
                torch.testing.assert_close(native(IDS).logits, expected)
                self.assertEqual(getattr(native, "training_logit_scale", 1.), scale)
                packed.save_pretrained(folder)
                hf, info = Qwen3ForCausalLM.from_pretrained(folder, local_files_only=True,
                                                           output_loading_info=True)
                self.assertFalse(info["missing_keys"])
                self.assertFalse(info["unexpected_keys"])
                torch.testing.assert_close(hf(IDS).logits, expected)
                torch.testing.assert_close(hf.model.norm.weight, packed.model.norm.weight * scale)
                scale_readout(hf, {"logit_scale": scale}, from_export=True)
                torch.testing.assert_close(pack(hf).state_dict(), packed.state_dict(), atol=0, rtol=0)
                torch.testing.assert_close(packed(IDS).logits, expected)

    def test_optimizer_resume(self):
        def step(model, opt):
            opt.zero_grad(set_to_none=True)
            masked_loss(model).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()

        packed = pack(reference(scale=4))
        opt = optimizer_of(packed, TRAIN)
        step(packed, opt)
        resumed = pack(reference(scale=4))
        restored = optimizer_of(resumed, TRAIN)
        resumed.load_state_dict(packed.state_dict())
        restored.load_state_dict(deepcopy(opt.state_dict()))
        step(packed, opt)
        step(resumed, restored)
        torch.testing.assert_close(packed.state_dict(), resumed.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(opt.state_dict(), restored.state_dict(), atol=0, rtol=0)

    @torch.no_grad()
    def test_packed_config_and_exported_chat_phase(self):
        cfg = tomllib.loads((CONFIGS / "qwen3-4xs.toml").read_text(encoding="utf-8"))
        cfg["model"].update(arch="qwen3", backend="packed", logit_scale=4.)
        packed = build(cfg, 257, 0, 7).eval()
        self.assertIsInstance(packed, PackedForCausalLM)
        with TemporaryDirectory() as path:
            export(packed, Path(path))
            loaded, info = PackedForCausalLM.from_pretrained(path, local_files_only=True,
                                                             output_loading_info=True)
            self.assertFalse(info["missing_keys"])
            self.assertFalse(info["unexpected_keys"])
            torch.testing.assert_close(loaded(IDS).logits, packed(IDS).logits)
            hf = Qwen3ForCausalLM.from_pretrained(path, local_files_only=True)
            resumed = prepare(hf, cfg["model"], from_export=True)
            torch.testing.assert_close(resumed.state_dict(), packed.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(resumed(IDS).logits, packed(IDS).logits)

    def test_untied_and_rejected_layouts(self):
        native = reference(tie_embeddings=False).double()
        packed = pack(native)
        self.assertIsNot(packed.model.embed_tokens.weight, packed.lm_head.weight)
        torch.testing.assert_close(unpack(packed).state_dict(), native.state_dict(), atol=0, rtol=0)
        with self.assertRaises(TypeError):
            pack(packed)
        with self.assertRaises(TypeError):
            unpack(native)
        with self.assertRaisesRegex(ValueError, "multi-head"):
            pack(reference(kv_heads=1))


if __name__ == "__main__":
    unittest.main()
