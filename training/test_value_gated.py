"""The default decoder must match the measured candidate and survive a real update and export."""

import json
import tempfile
import tomllib
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import Qwen3ForCausalLM

from training import common
from training.model import build, export, load_model, prepare, sizes
from training.train import chat_phase, optimizer_of
from training.value_gated import ValueGatedForCausalLM, _canon, _delta_chunks


def recipe(size="4xs"):
    path = common.HERE / "configs" / f"{size}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


IDS = torch.tensor([[0, 7, 9, 3, 5], [0, 0, 0, 8, 7]])
MASK = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])


def update(net, opt):
    opt.zero_grad(set_to_none=True)
    labels = IDS.masked_fill(MASK == 0, -100)
    net(IDS, attention_mask=MASK, labels=labels, use_cache=False).loss.backward()
    opt.step()


class ValueGatedTests(unittest.TestCase):
    def test_both_recurrent_blocks_use_one_refine_router(self):
        for version in (9, "8.1"):
            cfg = recipe("s")
            cfg["model"]["arch_version"] = version
            net = build(cfg, 97, 0, 0)
            decoder = net.model
            calls = []
            hook = decoder.refine.register_forward_pre_hook(lambda module, args: calls.append(args[1]))
            try:
                net(IDS, use_cache=False)
            finally:
                hook.remove()
            slots = net.config.delta_slots
            self.assertEqual(len(slots), 2)
            expected = slots if version == 9 else slots[-1:]
            self.assertEqual(net.config.refine_slots, expected)
            self.assertEqual(calls, [decoder.layers[i].block for i in expected])

    @torch.no_grad()
    def test_vg81_export_without_new_flag(self):
        cfg = recipe()
        cfg["model"]["arch_version"] = "8.1"
        old = build(cfg, 97, 0, 11).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            export(old, path)
            meta = common.read_json(path / "config.json")
            meta.pop("refine_both", None)
            (path / "config.json").write_text(json.dumps(meta), encoding="utf-8")
            restored = load_model(path, local_files_only=True).eval()
            self.assertFalse(restored.config.refine_both)
            torch.testing.assert_close(restored(IDS).logits, old(IDS).logits, rtol=0, atol=0)

    def test_refine_sparse_inference_matches_training_and_threshold(self):
        net = build(recipe(), 97, 0, 0)
        refine = net.model.refine
        block = net.model.layers[net.config.delta_slots[-1]].block
        with torch.no_grad():
            refine.score.weight.zero_()
            refine.score.weight[0, 0] = .05
        x = torch.zeros(2, 3, net.config.hidden_size)
        x[..., 1] = 1
        for first in (torch.tensor([[-2., 0., 1.], [1., -1., 2.]]), torch.ones(2, 3), -torch.ones(2, 3)):
            x[..., 0] = first
            z = block.ffn_norm(x)
            gate, up = block.gate_up(z).chunk(2, dim=-1)
            update = block.down(F.gelu(gate) * up)
            expected = x + (first > 0).unsqueeze(-1) * refine.score(z).sigmoid() * update
            actual = refine.train()(x, block)
            torch.testing.assert_close(actual, expected)
            rows = []
            hook = block.gate_up.register_forward_pre_hook(lambda module, args: rows.append(args[0].shape[0]))
            try:
                sparse = refine.eval()(x, block)
            finally:
                hook.remove()
            self.assertEqual(rows, [(first > 0).sum().item()])
            torch.testing.assert_close(sparse, expected)
            self.assertTrue(torch.equal(sparse[first <= 0], x[first <= 0]))
        # All rows skipped. The router can still learn to activate, the FFN gets no update.
        (actual * update.detach()).sum().backward()
        self.assertGreater(refine.score.weight.grad.abs().sum().item(), 0.)
        self.assertEqual(block.down.weight.grad.abs().sum().item(), 0.)

    def test_delta_recurrence_and_backward(self):
        torch.manual_seed(110)
        shape = (2, 3, 135, 8)
        q, k, v, b, w, g = (torch.randn(shape, dtype=torch.float64, requires_grad=True) for _ in range(6))
        init = torch.randn(2, 3, 8, 8, dtype=q.dtype, requires_grad=True)
        args = (q, k, v, b, w, g, init)
        key = F.normalize(k, dim=-1)
        log_decay = -F.softplus(g - 4.).clamp_max(.125)
        out, state = _delta_chunks(q, key, b.sigmoid() * key, w.sigmoid() * v, log_decay, init)
        ref, expected = init, []
        for i in range(shape[2]):
            decayed = log_decay[:, :, i].exp().unsqueeze(-1) * ref
            read = ((b[:, :, i].sigmoid() * key[:, :, i]).unsqueeze(-1) * decayed).sum(-2)
            correction = w[:, :, i].sigmoid() * v[:, :, i] - read
            ref = decayed + key[:, :, i].unsqueeze(-1) * correction.unsqueeze(-2)
            expected.append((q[:, :, i].unsqueeze(-1) * ref).sum(-2))
        expected = torch.stack(expected, dim=2)
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(state, ref)
        dys = (torch.randn_like(out), torch.randn_like(state))
        actual_grad = torch.autograd.grad((out, state), args, dys, retain_graph=True)
        expected_grad = torch.autograd.grad((expected, ref), args, dys)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-8, atol=1e-10)

    @torch.no_grad()
    def test_delta_cache_padding_and_chunk_boundaries(self):
        net = build(recipe("s-c-e10"), 97, 0, 0).eval()
        for layer in net.model.layers:
            layer.taps.normal_(std=.1)
        ids = torch.randint(1, 97, (2, 71))
        mask = torch.ones_like(ids)
        mask[0, :12] = 0
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        ref = net(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        # The masked positions have nonzero embeddings. Ignoring their decay
        # and writes is required to match the unpadded single-sequence pass.
        single = net(ids[:1, 12:], use_cache=False).logits
        torch.testing.assert_close(single, ref[:1, 12:], atol=1e-5, rtol=1e-4)
        cache = None
        for i, j in ((0, 63), (63, 70), (70, 71)):
            part = net(ids[:, i:j], attention_mask=mask[:, :j], position_ids=pos[:, i:j],
                       past_key_values=cache, use_cache=True)
            cache = part.past_key_values
            self.assertEqual(cache.get_seq_length(), j)
            states = [cache.layers[k].recurrent_states[0] for k in net.config.delta_slots]
            self.assertEqual(len(states), 2)
            self.assertNotEqual(states[0].data_ptr(), states[1].data_ptr())
            for state in states:
                self.assertEqual(state.shape, (2, net.config.num_attention_heads, 64, 64))
            torch.testing.assert_close(part.logits, ref[:, i:j], atol=1e-5, rtol=1e-4)
        args = dict(attention_mask=mask, max_new_tokens=4, do_sample=False, num_beams=3)
        expected = net.generate(ids, use_cache=False, **args)
        for impl in ("dynamic", "static"):
            actual = net.generate(ids, use_cache=True, cache_implementation=impl, **args)
            self.assertTrue(torch.equal(actual, expected), impl)

    def test_canon_matches_causal_depthwise_convolution(self):
        z = torch.randn(3, 10, 7, requires_grad=True)
        taps = torch.randn(4, z.shape[-1], requires_grad=True)
        kernel = taps.flip(0).T[:, None, :]
        padded = torch.nn.functional.pad(z.transpose(1, 2), (3, 0))
        wanted = z + torch.nn.functional.conv1d(padded, kernel, groups=z.shape[-1]).transpose(1, 2)
        actual = _canon(z, taps)
        torch.testing.assert_close(actual, wanted)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, (z, taps), grad),
                                   torch.autograd.grad(wanted, (z, taps), grad))

    @torch.no_grad()
    def test_canon_left_padding_and_cached_chunks(self):
        model = build(recipe(), 97, 0, 7).eval()
        for layer in model.model.layers:
            layer.taps.normal_(std=.25)
        pos = (MASK.cumsum(-1) - 1).clamp_min(0)
        full = model(IDS, position_ids=pos, attention_mask=MASK, use_cache=False).logits
        single = model(IDS[1:, 2:], use_cache=False).logits
        torch.testing.assert_close(full[1:, 2:], single)
        for widths in ([1] * 5, [2, 1, 2], [4, 1]):
            start, cache = 0, None
            for width in widths:
                end = start + width
                result = model(IDS[:, start:end], position_ids=pos[:, start:end],
                               attention_mask=MASK[:, :end], use_cache=True, past_key_values=cache)
                valid = MASK[:, start:end].bool()
                torch.testing.assert_close(result.logits[valid], full[:, start:end][valid])
                cache, start = result.past_key_values, end
        args = dict(attention_mask=MASK, do_sample=False, max_new_tokens=5, num_beams=3)
        self.assertTrue(torch.equal(model.generate(IDS, use_cache=True, **args),
                                    model.generate(IDS, use_cache=False, **args)))

    def test_compiled_dense_attention(self):
        net = build(recipe(), 97, 0, 7).model.train()
        ref = deepcopy(net)
        attention = []

        def capture(graph, inputs):
            for node in graph.graph.nodes:
                if node.target is torch.nn.functional.scaled_dot_product_attention:
                    attention.append((node.kwargs.get("attn_mask") is None, node.kwargs["is_causal"]))
            return graph.forward

        compiled = torch.compile(net, backend=capture, fullgraph=True, dynamic=False)
        out = compiled(IDS, use_cache=False).last_hidden_state
        n_sdpa = len(net.layers) - len(net.config.delta_slots) + 1
        self.assertEqual(attention, [(True, True)] * n_sdpa)
        triangle = torch.ones(2, 1, 5, 5, dtype=torch.bool).tril()
        target = ref(IDS, attention_mask=triangle, use_cache=False).last_hidden_state
        torch.testing.assert_close(out, target)
        grad = torch.randn_like(out)
        out.backward(grad)
        target.backward(grad)
        for actual, expected in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-4, rtol=1e-4)

        changed = IDS.clone()
        changed[:, -1] = 15
        earlier = compiled(changed, use_cache=False).last_hidden_state[:, :-1]
        torch.testing.assert_close(earlier, out[:, :-1], rtol=0, atol=0)

        # Preserve padding masks and custom positions on the generic path.
        positions = torch.arange(5).expand_as(IDS) + 1
        masked = dict(attention_mask=MASK, position_ids=positions, use_cache=False)
        actual = compiled(IDS, **masked).last_hidden_state
        expected = ref(IDS, **masked).last_hidden_state
        torch.testing.assert_close(actual, expected)
        self.assertEqual(attention[-n_sdpa:], [(False, False)] * n_sdpa)

    @torch.no_grad()
    def test_budget_and_shapes(self):
        for size in ("4xs", "3xs", "2xs", "xs", "s", "m", "l-c-e10", "2xl-c-e10"):
            with self.subTest(size=size):
                cfg = recipe(size)
                m = cfg["model"]
                d, n, f = m["hidden_size"], m["layers"], m["ffn"]
                vocab = cfg["data"]["vocab"]
                net = build(cfg, vocab, 0, 7)
                self.assertIsInstance(net, ValueGatedForCausalLM)
                self.assertEqual(net.config.ffn_activation, "gelu")
                self.assertTrue(all(b.geglu for b in net.model.layers))
                self.assertIs(net.lm_head.weight, net.model.embed_tokens.weight)
                self.assertEqual(net.config.final_ffn_width % 8, 0)
                self.assertIsNone(net.model.layers[0].mix)
                depth = len(net.model.layers)
                slots = (1,) if depth == 2 else (depth // 3, 2 * depth // 3)
                self.assertEqual(net.config.delta_slots, slots)
                self.assertEqual(tuple(i for i, b in enumerate(net.model.layers) if b.edit is not None), slots)
                self.assertTrue(all(b.mix.item() == .5 for b in net.model.layers[1:]))
                self.assertTrue(all(torch.count_nonzero(b.gate) == 0 for b in net.model.layers))
                native = d * (vocab + 1) + n * (4 * d * d + 3 * d * f + 2 * d + 2 * m["head_dim"])
                old = build(dict(cfg, model=dict(m, arch_version="2.1")), vocab, 0, 7)
                old_count = sizes(old)["total"]
                self.assertTrue(0 <= native - old_count < 24 * d)
                # vg7 pays for the router by trading eight more GEGLU channels.
                self.assertTrue(0 <= old_count - sizes(net)["total"] < 71 * net.config.hidden_size)
                self.assertTrue(net.config.refine)
                self.assertEqual(net.config.binding_rank, 48)
                self.assertEqual(len(net.config.layer_types), net.config.num_hidden_layers)
                self.assertEqual(net.config.block_count, len(net.model.layers))
                self.assertEqual(net.model.refine.score.weight.numel(), net.config.hidden_size)
                self.assertEqual(net.config.num_attention_heads, m["heads"] + 1)
                self.assertEqual(net.config.ffn_widths, [b.block.down.in_features for b in net.model.layers])
                del old
                self.assertEqual(net(IDS, use_cache=False).logits.shape, (*IDS.shape, vocab))
                del net

    def test_vg8_budget_against_previous_decoders(self):
        for size, width, depth, count in (("s", 320, 6, 8_910_533), ("m", 448, 7, 17_297_286),
                                         ("l", 576, 9, 36_309_896)):
            cfg = recipe(size + "-c-e10")
            net = build(cfg, 8192, 0, 0)
            vg31 = build(dict(cfg, model=dict(cfg["model"], arch_version="3.1")), 8192, 0, 0)
            self.assertEqual(sizes(vg31)["total"], count)
            self.assertTrue(all(b.edit is None for b in vg31.model.layers))
            legacy = build(dict(cfg, model=dict(cfg["model"], arch_version="4.1")), 8192, 0, 0)
            self.assertEqual(sizes(legacy)["total"], count)
            self.assertTrue(all(b.taps is None for b in legacy.model.layers))
            self.assertTrue(all(torch.count_nonzero(b.taps) == 0 for b in net.model.layers))
            count -= (24 * ((depth + 5) // 6) - 4 * depth) * width
            prior = build(dict(cfg, model=dict(cfg["model"], arch_version="5.1")), 8192, 0, 0)
            self.assertEqual(sizes(prior)["total"], count)
            self.assertEqual([i for i, b in enumerate(prior.model.layers) if b.edit is not None], [depth // 2])
            self.assertEqual([i for i, b in enumerate(net.model.layers) if b.edit is not None],
                             [depth // 3, 2 * depth // 3])
            self.assertEqual(net.config.delta_rank, 48)
            del prior
            self.assertEqual((net.config.hidden_size, len(net.model.layers), sizes(net)["total"]),
                             (width, depth, count - 23 * width))
            vg61 = build(dict(cfg, model=dict(cfg["model"], arch_version="6.1")), 8192, 0, 0)
            self.assertEqual(sizes(vg61)["total"], count)
            self.assertIsNone(vg61.model.refine)
            self.assertEqual(vg61.config.delta_slots, net.config.delta_slots)
            del vg61
            old = build(dict(cfg, model=dict(cfg["model"], arch_version=7)), 8192, 0, 0)
            self.assertIsNone(old.model.binding)
            self.assertEqual(sizes(old)["total"], sizes(net)["total"])
            self.assertEqual(sum(old.config.ffn_widths) - sum(net.config.ffn_widths), 64)
            del old
            del net

    def test_late_chat_average_uses_live_updates_and_only_changes_final_weights(self):
        cfg = recipe()
        t = dict(cfg["train"], batch=2, log_every=5)
        for enabled in (False, True):
            model = build(cfg, 97, 0, 1)
            opt = optimizer_of(model, t)
            trace = []
            opt.register_step_post_hook(lambda *_: trace.append(model.lm_head.weight.detach().clone()))
            batches = [(IDS, IDS[:, 1:], 1.)] * 5
            with tempfile.TemporaryDirectory() as tmp, patch("training.train.chat_batches", return_value=batches):
                steps, _ = chat_phase(model, opt, [], None, 0, 5, 0, 5, t, lambda _: 0.001,
                                      Path(tmp) / "metrics.jsonl", 0, 0, 0, ema=enabled)
            self.assertEqual(steps, 5)
            if not enabled:
                reference = trace
                torch.testing.assert_close(model.lm_head.weight, trace[-1], rtol=0, atol=0)
            else:
                torch.testing.assert_close(trace, reference, rtol=0, atol=0)
                expected = trace[1].clone()
                for current in trace[2:]:
                    expected.lerp_(current, 0.01)
                torch.testing.assert_close(model.lm_head.weight, expected, rtol=0, atol=0)
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)

    def test_binding_starts_neutral_and_learns_after_first_update(self):
        cfg = recipe()
        net = build(cfg, 97, 0, 3)
        head = net.model.binding
        self.assertEqual(head.out.weight.count_nonzero().item(), 0)
        opt = optimizer_of(net, cfg["train"])
        update(net, opt)
        self.assertGreater(head.out.weight.grad.norm().item(), 0.)
        update(net, opt)
        for p in head.parameters():
            self.assertGreater(p.grad.norm().item(), 0.)
            self.assertTrue(p.grad.isfinite().all())

    @torch.no_grad()
    def test_binding_matches_prefix_with_a_nonzero_read(self):
        net = build(recipe(), 97, 0, 11).eval()
        net.model.binding.out.weight.normal_(std=.02)
        full = net(IDS, attention_mask=MASK, use_cache=False).logits
        prefix = net(IDS[:, :-1], attention_mask=MASK[:, :-1], use_cache=True)
        self.assertEqual(len(prefix.past_key_values.layers), net.config.num_hidden_layers)
        torch.testing.assert_close(prefix.logits[MASK[:, :-1].bool()], full[:, :-1][MASK[:, :-1].bool()])
        next_out = net(IDS[:, -1:], attention_mask=MASK, past_key_values=prefix.past_key_values, use_cache=True)
        torch.testing.assert_close(next_out.logits, full[:, -1:])
        args = dict(attention_mask=MASK, num_beams=2, do_sample=False, max_new_tokens=3)
        expected = net.generate(IDS, use_cache=False, **args)
        for cache in ("dynamic", "static"):
            actual = net.generate(IDS, use_cache=True, cache_implementation=cache, **args)
            self.assertTrue(torch.equal(actual, expected))

    def test_optimizer_resume_and_trainable_gates(self):
        cfg = recipe()
        net = build(cfg, 97, 0, 5)
        opt = optimizer_of(net, cfg["train"])
        update(net, opt)
        decay = {id(p) for g in opt.param_groups if g["weight_decay"] for p in g["params"]}
        self.assertIn(id(net.model.refine.score.weight), decay)
        self.assertGreater(net.model.refine.score.weight.grad.abs().sum().item(), 0.)
        for layer in net.model.layers:
            self.assertIn(id(layer.gate), decay)
            self.assertGreater(layer.gate.grad.abs().sum().item(), 0.)
            if layer.edit is not None:
                for p in layer.edit.parameters():
                    self.assertIn(id(p), decay)
                    self.assertGreater(p.grad.abs().sum().item(), 0.)
            if layer.mix is not None:
                self.assertNotIn(id(layer.mix), decay)
                self.assertGreater(layer.mix.grad.abs().item(), 0.)
        restored = build(cfg, 97, 0, 0)
        restored.load_state_dict(net.state_dict())
        other = optimizer_of(restored, cfg["train"])
        other.load_state_dict(deepcopy(opt.state_dict()))
        update(net, opt)
        update(restored, other)
        torch.testing.assert_close(net.state_dict(), restored.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(opt.state_dict(), other.state_dict(), rtol=0, atol=0)

    @torch.no_grad()
    def test_missing_activation_is_the_original_swiglu(self):
        cfg = recipe()
        cfg["model"]["arch_version"] = "2.1"
        current = build(cfg, 97, 0, 11).eval()
        cfg["model"]["arch_version"] = 1
        old = build(cfg, 97, 0, 11).eval()
        torch.testing.assert_close(current.state_dict(), old.state_dict(), rtol=0, atol=0)
        expected = old(IDS, use_cache=False).logits
        self.assertFalse(torch.equal(current(IDS, use_cache=False).logits, expected))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            export(old, path)
            meta = common.read_json(path / "config.json")
            meta.pop("ffn_activation", None)
            (path / "config.json").write_text(json.dumps(meta), encoding="utf-8")
            restored = load_model(path, local_files_only=True).eval()
            self.assertEqual(restored.config.ffn_activation, "silu")
            torch.testing.assert_close(restored(IDS, use_cache=False).logits, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_vg7_export_without_binding_field(self):
        cfg = recipe()
        cfg["model"]["arch_version"] = 7
        old = build(cfg, 97, 0, 11).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            export(old, path)
            meta = common.read_json(path / "config.json")
            meta.pop("binding_rank", None)
            (path / "config.json").write_text(json.dumps(meta), encoding="utf-8")
            restored = load_model(path, local_files_only=True).eval()
            self.assertIsNone(restored.model.binding)
            self.assertIsNotNone(restored.model.refine)
            torch.testing.assert_close(restored(IDS).logits, old(IDS).logits, rtol=0, atol=0)

    @torch.no_grad()
    def test_vg61_export_without_refine_field(self):
        cfg = recipe()
        cfg["model"]["arch_version"] = "6.1"
        old = build(cfg, 97, 0, 11).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            export(old, path)
            meta = common.read_json(path / "config.json")
            meta.pop("refine", None)
            (path / "config.json").write_text(json.dumps(meta), encoding="utf-8")
            restored = load_model(path, local_files_only=True).eval()
            self.assertIsNone(restored.model.refine)
            torch.testing.assert_close(restored(IDS).logits, old(IDS).logits, rtol=0, atol=0)

    def test_cache_and_export(self):
        cfg = recipe()
        net = build(cfg, 97, 0, 11)
        update(net, optimizer_of(net, cfg["train"]))
        net.eval()
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "run" / "final"
            export(net, path)
            meta = common.read_json(path / "config.json")
            self.assertEqual(meta["model_type"], "nsm_value_gated")
            self.assertTrue(meta["refine"])
            self.assertEqual(meta["binding_rank"], net.config.binding_rank)
            self.assertIn("AutoModelForCausalLM", meta["auto_map"])
            # Loading must use the installed class, even with no source in the export.
            source = path / "value_gated.py"
            self.assertTrue(source.is_file())
            source.unlink()
            model, info = load_model(tmp, subfolder="run/final", local_files_only=True, output_loading_info=True)
            self.assertFalse(info["missing_keys"] or info["unexpected_keys"])
            self.assertIs(type(model), ValueGatedForCausalLM)
            self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
            self.assertIs(prepare(model, cfg["model"], from_export=True), model)
            full = net(IDS, attention_mask=MASK, use_cache=False).logits
            torch.testing.assert_close(model(IDS, attention_mask=MASK, use_cache=False).logits, full)
            cache = model(IDS[:, :-1], attention_mask=MASK[:, :-1], use_cache=True).past_key_values
            last = model(IDS[:, -1:], attention_mask=MASK, past_key_values=cache, use_cache=True)
            torch.testing.assert_close(last.logits, full[:, -1:])
            args = dict(attention_mask=MASK, do_sample=False, max_new_tokens=5)
            self.assertTrue(torch.equal(model.generate(IDS, use_cache=True, **args),
                                        model.generate(IDS, use_cache=False, **args)))
            with self.assertRaisesRegex(ValueError, "model.arch"):
                prepare(model, {"arch": "qwen3"}, from_export=True)

    def test_old_checkpoints_use_native_qwen3(self):
        cfg = recipe()
        cfg["model"]["arch"] = "qwen3"
        for layout in ("native", "packed"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp, torch.no_grad():
                cfg["model"]["backend"] = layout
                old = build(cfg, 97, 0, 3).eval()
                export(old, Path(tmp))
                native = load_model(tmp, local_files_only=True)
                self.assertIs(type(native), Qwen3ForCausalLM)
                with self.assertRaisesRegex(ValueError, "model.arch"):
                    prepare(native, recipe()["model"], from_export=True)
                resumed = prepare(native, cfg["model"], from_export=True)
                torch.testing.assert_close(resumed(IDS).logits, old(IDS).logits)
                self.assertIs(type(resumed), type(old))


if __name__ == "__main__":
    unittest.main()
