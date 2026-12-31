"""CPU checks for the single-block Gated Delta Rule-2 adaptation."""
import tomllib
import unittest

import torch
from torch.nn import functional as F

from training import common
from training.model import build
from experiments.vg4lab import delta


def model(size="s", vocab=8192):
    cfg = tomllib.loads((common.HERE / "configs" / f"{size}-c-e10.toml").read_text(encoding="utf-8"))
    return build(cfg, vocab, 0, 0)


class DeltaTest(unittest.TestCase):
    def test_exact_budget_and_gradients(self):
        for size in "sml":
            net = model(size)
            count = sum(p.numel() for p in net.parameters())
            delta.adapt(net)
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)
            self.assertEqual(sum(isinstance(layer, delta.DeltaLayer) for layer in net.model.layers), 1)
            ids = torch.randint(0, 8192, (1, 69))
            loss = net(ids, labels=ids, use_cache=False).loss
            self.assertTrue(loss.isfinite())
            loss.backward()
            for name, p in net.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(p.grad.isfinite().all(), name)
            gate_grad = net.model.layers[len(net.model.layers)//2].edit[1].weight.grad
            self.assertTrue(all(g.norm() > 0 for g in gate_grad.chunk(3)))
            del net, loss

    def test_recurrence_and_backward(self):
        torch.manual_seed(110)
        shape = (2, 3, 135, 8)
        q, k, v, b, w, g = (torch.randn(shape, dtype=torch.float64, requires_grad=True) for _ in range(6))
        init = torch.randn(2, 3, 8, 8, dtype=q.dtype, requires_grad=True)
        args = (q, k, v, b, w, g, init)
        key = F.normalize(k, dim=-1)
        log_decay = -F.softplus(g - 4.).clamp_max(.125)
        out, state = delta._chunks(q, key, b.sigmoid()*key, w.sigmoid()*v, log_decay, init)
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
    def test_cache_padding_and_chunk_boundaries(self):
        net = delta.adapt(model(vocab=97)).eval()
        ids = torch.randint(1, 97, (2, 71))
        mask = torch.ones_like(ids)
        mask[0, :12] = 0
        pos = (mask.cumsum(-1)-1).clamp_min(0)
        ref = net(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        # The masked positions have nonzero embeddings. Ignoring their decay
        # and writes is required to match the unpadded single-sequence pass.
        single = net(ids[:1, 12:], use_cache=False).logits
        torch.testing.assert_close(single, ref[:1, 12:], atol=1e-5, rtol=1e-4)
        cache = None
        for i,j in ((0, 63), (63, 70), (70, 71)):
            part = net(ids[:, i:j], attention_mask=mask[:, :j], position_ids=pos[:, i:j],
                       past_key_values=cache, use_cache=True)
            cache = part.past_key_values
            self.assertEqual(cache.get_seq_length(), j)
            self.assertEqual(cache.delta_state.shape, (2, net.config.num_attention_heads, 64, 64))
            torch.testing.assert_close(part.logits, ref[:, i:j], atol=1e-5, rtol=1e-4)
        generated = net.generate(ids, attention_mask=mask, max_new_tokens=3, do_sample=False)
        self.assertGreater(generated.size(1), ids.size(1))

    def test_dense_graph(self):
        net = delta.adapt(model(vocab=97)).train()
        ids = torch.randint(1, 97, (1, 512))
        compiled = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
        with torch.autocast(device_type="cpu",dtype=torch.bfloat16):
            output = compiled(input_ids=ids, use_cache=False).last_hidden_state
        output.sum().backward()
        self.assertTrue(output.isfinite().all())
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))


if __name__ == "__main__":
    unittest.main()

