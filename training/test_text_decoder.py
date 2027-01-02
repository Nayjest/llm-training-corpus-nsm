"""Production text pass and in-place instruction loss masks."""

from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import torch

from training import train
from training.model import build
from training.test_value_gated import IDS, MASK, recipe


class TextDecoder(unittest.TestCase):
    def test_short_cpu_and_legacy_paths_are_eager(self):
        cfg = recipe()
        model = build(cfg, 97, 0, 1)
        self.assertIs(train.text_decoder(model, 9000), model.model)
        cfg["model"]["arch"] = "qwen3"
        old = build(cfg, 97, 0, 1)
        with (patch.object(train, "device_of", return_value=torch.device("cuda")),
              patch.object(train.sys, "platform", "linux"),
              patch.object(train.torch.cuda, "is_bf16_supported", return_value=True) as bf16,
              patch.object(train.importlib.util, "find_spec", return_value=object()) as triton,
              patch.object(train.torch, "compile") as compile_fn):
            self.assertIs(train.text_decoder(old, 9000), old.model)
            self.assertIs(train.text_decoder(model, 2499), model.model)
            compile_fn.assert_not_called()
            self.assertIs(train.text_decoder(model, 2500), compile_fn.return_value)
            compile_fn.assert_called_once_with(model.model, backend="inductor", fullgraph=True, dynamic=False)
            bf16.assert_called_with(including_emulation=False)
            bf16.return_value = False
            self.assertIs(train.text_decoder(model, 9000), model.model)
            bf16.return_value = True
            triton.return_value = None
            self.assertIs(train.text_decoder(model, 9000), model.model)

    def test_training_geglu_selection(self):
        net = build(recipe(), 97, 0, 0)
        keys = tuple(net.state_dict())
        with (patch.object(train, "supports_inductor", return_value=True),
              patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False) as deterministic,
              patch.dict(train.sys.modules, {"training.fused_geglu": Mock()})):
            for version, backend, previous in [
                    (2, "inductor", None), ("2.1", "eager", None),
                    ("2.1", "inductor", {}), ("2.1", "inductor", {"geglu_backend": "torch"})]:
                self.assertEqual(train.training_geglu(net, version, backend, previous), "torch")
                self.assertTrue(all(b.training_geglu is None for b in net.model.layers))
            deterministic.return_value = True
            self.assertEqual(train.training_geglu(net, "2.1", "inductor", None), "torch")
            deterministic.return_value = False
            self.assertEqual(train.training_geglu(net, "2.1", "inductor", None), "triton")
            for version in (3, "3.1", 4, "4.1", 5, "5.1", 6, "6.1", 7, 8, "8.1", 9):
                self.assertEqual(train.training_geglu(net, version, "inductor", None), "triton")
            self.assertTrue(all(b.training_geglu is not None for b in net.model.layers))
            self.assertEqual(tuple(net.state_dict()), keys)
            self.assertEqual(train.training_geglu(net, "2.1", "eager", {"geglu_backend": "triton"}), "triton")
            net.eval()(IDS, use_cache=False)
            net.train()(IDS, use_cache=False)
            net.model.layers[0].training_geglu.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed for Triton")
    def test_cuda_geglu_updates(self):
        model = build(recipe(), 97, 0, 0).cuda().train()
        if not train.supports_inductor(model) or torch.are_deterministic_algorithms_enabled():
            self.skipTest("requires Linux, native BF16 and Triton")
        ref = deepcopy(model)
        decoder = train.text_decoder(model, 2500)
        self.assertEqual(train.training_geglu(model, 4, "inductor", None), "triton")
        ids = torch.randint(0, 97, (4, 64), device="cuda")
        for actual, expected in ((decoder, train.text_decoder(ref, 2500)), (model.model, ref.model)):
            for net, block in ((model, actual), (ref, expected)):
                net.zero_grad(set_to_none=True)
                loss, _ = train.text_loss(net, block, ids, len(ids), 0)
                loss.backward()
                if net is model:
                    measured = loss.detach()
            torch.testing.assert_close(measured, loss.detach(), atol=0.01, rtol=0)
            grads = [torch.cat([p.grad.flatten() for p in net.parameters()]) for net in (model, ref)]
            self.assertLess(float((grads[0]-grads[1]).norm()/grads[1].norm()), .03)
        with torch.no_grad(), train.autocast(ids.device):
            a = model.eval()(ids, use_cache=False).logits
            b = ref.eval()(ids, use_cache=False).logits
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_delta_backend_and_fallback(self):
        net = build(recipe("s-c-e10"), 8192, 0, 7)
        keys = tuple(net.state_dict())
        with (patch.dict(train.sys.modules, {"training.fused_delta": Mock()}),
              patch.object(torch.version, "hip", None),
              patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False) as deterministic):
            def delta(*args, context=512):
                return train.training_delta(net, *args, context=context)
            for args in [(6, "inductor", "triton", None), ("6.1", "eager", "triton", None),
                         ("6.1", "inductor", "torch", None), ("6.1", "inductor", "triton", {}),
                         ("6.1", "inductor", "triton", {"delta_backend": "torch"})]:
                self.assertEqual(delta(*args), "torch")
            deterministic.return_value = True
            self.assertEqual(delta("6.1", "inductor", "triton", None), "torch")
            deterministic.return_value = False
            for obj, name, value in ((net.config, "head_dim", 32), (torch.version, "hip", "6.0")):
                with patch.object(obj, name, value):
                    self.assertEqual(delta("6.1", "inductor", "triton", None), "torch")
            self.assertEqual(delta("6.1", "inductor", "triton", None, context=256), "torch")
            # s-c-e10 reads book prose in rows of 2,048 (the model's positions); its rows of
            # 512 keep the kernel, and without the row length the positions decide.
            self.assertEqual(net.config.max_position_embeddings, 2048)
            self.assertEqual(delta("6.1", "inductor", "triton", None, context=None), "torch")
            with patch.object(net.config, "max_position_embeddings", 512):
                self.assertEqual(delta("6.1", "inductor", "triton", None, context=None), "triton")
            for prev in (None, {"delta_backend": "triton"}):
                for version in ("6.1", 7, 8, "8.1", 9):
                    self.assertEqual(delta(version, "inductor", "triton", prev), "triton")
                    self.assertEqual(delta(version, "inductor", "triton", prev, context=2048), "torch")
            self.assertEqual(tuple(net.state_dict()), keys)
            net.train()(IDS, use_cache=False)
            net.eval()(IDS, attention_mask=MASK, use_cache=True)
            for layer in net.model.layers:
                if layer.edit is None:
                    self.assertIsNone(layer.training_delta)
                else:
                    layer.training_delta.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed for Triton")
    def test_cuda_delta_gradients(self):
        from training.value_gated import _delta_chunks
        if torch.version.hip is not None or not train.supports_inductor(build(recipe(), 97, 0, 7).cuda()):
            self.skipTest("requires Linux, CUDA with native BF16 and Triton")
        from training.fused_delta import Fused
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.enable_grad():
            for kind in ("typical", "maximum", "zero", "same_key"):
                q, k, e, z, log, grad = [torch.randn(2, 5, 512, 64, device="cuda") for _ in range(6)]
                q, k = (torch.nn.functional.normalize(t, dim=-1) for t in (q, k))
                if kind == "same_key":
                    k = k[:, :, :1].expand_as(k).contiguous()
                e = e.sigmoid() * k
                log = -torch.nn.functional.softplus(log - 4.).clamp_max(.125)
                if kind == "maximum":
                    log.fill_(-.125)
                if kind == "zero":
                    log.zero_()
                args = tuple(x.requires_grad_() for x in (q, k, e, z, log))
                want = _delta_chunks(*args, q.new_zeros(2, 5, 64, 64))[0]
                got = Fused.apply(*args)
                for a, b in zip((got, *torch.autograd.grad(got, args, grad)),
                                (want, *torch.autograd.grad(want, args, grad)), strict=True):
                    self.assertLess(float((a-b).detach().norm()/b.detach().norm()), 1e-4, kind)

    def test_canon_backend_and_fallback(self):
        net = build(recipe("s-c-e10"), 8192, 0, 7)
        keys = tuple(net.state_dict())
        with (patch.dict(train.sys.modules, {"training.fused_canon": Mock()}),
              patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False) as deterministic):
            for args in [(5, "inductor", "triton", None), ("5.1", "eager", "triton", None),
                         ("5.1", "inductor", "torch", None), ("5.1", "inductor", "triton", {}),
                         ("5.1", "inductor", "triton", {"canon_backend": "torch"})]:
                self.assertEqual(train.training_canon(net, *args), "torch")
            small = build(recipe(), 97, 0, 7)
            self.assertEqual(train.training_canon(small, "5.1", "inductor", "triton", None), "torch")
            deterministic.return_value = True
            self.assertEqual(train.training_canon(net, "5.1", "inductor", "triton", None), "torch")
            deterministic.return_value = False
            for version in ("6.1", 7, 8, "8.1", 9):
                self.assertEqual(train.training_canon(net, version, "inductor", "triton", None), "triton")
            self.assertEqual(train.training_canon(net, 6, "inductor", "triton", None), "triton")
            for prev in (None, {"canon_backend": "triton"}):
                self.assertEqual(train.training_canon(net, "5.1", "inductor", "triton", prev), "triton")
            self.assertEqual(tuple(net.state_dict()), keys)
            net.train()(IDS, use_cache=False)
            net.eval()(IDS, use_cache=True)
            for layer in net.model.layers:
                layer.training_canon.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed for Triton")
    def test_cuda_canon_gradients(self):
        from training.value_gated import _canon
        if not train.supports_inductor(build(recipe(), 97, 0, 7).cuda()):
            self.skipTest("requires Linux, native BF16 and Triton")
        from training.fused_canon import Fused
        for width, length in [(320, 512), (448, 511), (576, 17)]:
            x = torch.randn(2, length, width, device="cuda", requires_grad=True)
            norm = torch.nn.RMSNorm(width, eps=1e-6, device="cuda")
            taps = torch.empty(4, width, device="cuda").normal_(std=.15).requires_grad_()
            dy = torch.randn_like(x)
            want = _canon(norm(x), taps)
            got = Fused.apply(x, norm.weight, taps, norm.eps)
            params = x, norm.weight, taps
            torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
            actual = torch.autograd.grad(got, params, dy)
            expected = torch.autograd.grad(want, params, dy)
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)

    def test_text_ce_backend_and_fallback(self):
        for version in (1, 2, "2.1", 3, "3.1", 4):
            self.assertEqual(train.text_ce_backend(version, 8192, "triton", None), "torch")
        self.assertEqual(train.text_ce_backend("4.1", 8192, "triton", None), "triton")
        self.assertEqual(train.text_ce_backend(5, 8192, "triton", None), "triton")
        for version in ("6.1", 7, 8, "8.1", 9):
            self.assertEqual(train.text_ce_backend(version, 8192, "triton", None), "triton")
        self.assertEqual(train.text_ce_backend(6, 8192, "triton", None), "triton")
        self.assertEqual(train.text_ce_backend("5.1", 8192, "triton", None), "triton")
        self.assertEqual(train.text_ce_backend("4.1", 4096, "triton", None), "torch")
        self.assertEqual(train.text_ce_backend("4.1", 8192, "torch", None), "torch")
        for prior in ({}, {"text_ce_backend": "torch"}, {"text_ce_backend": "triton"}):
            self.assertEqual(train.text_ce_backend("4.1", 8192, "triton", prior),
                             prior.get("text_ce_backend", "torch"))
        net = build(recipe(), 97, 0, 4)
        torch.testing.assert_close(train.text_loss(net, net.model, IDS, len(IDS), 0, ce_backend="triton"),
                                   train.text_loss(net, net.model, IDS, len(IDS), 0))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed for Triton")
    def test_compact_ce_gradient(self):
        net = build(recipe(), 8192, 0, 4).cuda().train()
        if not train.supports_inductor(net):
            self.skipTest("requires Linux, native BF16 and Triton")
        from training.fused_text_ce import CompactCE
        for n, std, scale in ((1, 25., .3), (19, 3., 1.), (1013, 5., .21)):
            logits = torch.empty((n, 8192), device="cuda", dtype=torch.bfloat16).normal_(std=std).requires_grad_()
            targets = logits.detach().argmax(-1)
            targets[::2] = torch.randint(0, 8192, targets[::2].shape, device="cuda")
            ref = torch.nn.functional.cross_entropy(logits.float(), targets)
            actual = CompactCE.apply(logits, targets)
            torch.testing.assert_close(actual, ref, rtol=2e-6, atol=1e-6)
            a, = torch.autograd.grad(actual * scale, (logits,))
            b, = torch.autograd.grad(ref * scale, (logits,))
            torch.testing.assert_close(a, b, rtol=.008, atol=2e-7)
            self.assertLess(float((a.float()-b.float()).norm()), float(b.float().norm()) * 1e-4 + 2e-7)
        batch = torch.tensor([[3, 2, 1, -1, -1], [4, 3, 6, 8, 2]], device="cuda")
        mask = torch.tensor([[False, False, True, False, False]], device="cuda")
        outputs = []
        hook = net.lm_head.register_forward_hook(lambda m, args, y: outputs.append(y))
        try:
            for backend in ("torch", "triton"):
                loss, count = train.text_loss(net, net.model, batch, 3, 0, mask, ce_backend=backend)
                self.assertEqual(int(count), 5)
                grad, = torch.autograd.grad(loss, (outputs[-1],))
                if backend == "torch":
                    expected = grad
                else:
                    torch.testing.assert_close(grad, expected, rtol=.008, atol=2e-7)
        finally:
            hook.remove()

    def test_compiled_pass_and_short_final_batch(self):
        cfg = recipe()
        model = build(cfg, 97, 0, 4)
        control = deepcopy(model)
        original_keys = tuple(model.state_dict())
        decoder = torch.compile(model.model, backend="eager", dynamic=False, fullgraph=True)
        batch = IDS.masked_fill(MASK == 0, -1)
        # Instruction only in row 0. Preserve row 1 and the prompt as context.
        keep = torch.tensor([[False, False, False, True, True]])
        labels = batch.masked_fill(batch < 0, -100)
        labels[0, :3] = -100
        loss, count = train.text_loss(model, decoder, batch, 2, 0, keep)
        expected = control(IDS, labels=labels, use_cache=False).loss
        self.assertEqual(count.item(), int((labels[:, 1:] >= 0).sum()))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        expected.backward()
        for p, q in zip(model.parameters(), control.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)
        self.assertEqual(tuple(model.state_dict()), original_keys)
        # A partial batch must never reach the fixed-shape callable.
        partial, _ = train.text_loss(model, None, batch[:1], 2, 0)
        self.assertTrue(torch.isfinite(partial))


if __name__ == "__main__":
    unittest.main()
