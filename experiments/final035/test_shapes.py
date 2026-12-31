"""CPU contract checks for the 0.35 screen, using the actual S/M/L recipes."""

import json
import tomllib
import unittest
from copy import deepcopy

import torch

from experiments.final035.shapes import ARMS, candidate, describe
from training.common import HERE
from training.model import build, sizes
from training.train import training_geglu

# Each entry gives residual width, depth and tied total. Wide matches ee97d9fa.
SHAPES = {
    "s": ((256, 8, 8_914_183), (320, 5, 8_913_284), (320, 6, 8_910_533)),
    "m": ((384, 8, 17_299_847), (448, 6, 17_296_709), (448, 7, 17_297_286)),
    "l": ((512, 10, 36_310_793), (576, 8, 36_303_431), (576, 9, 36_309_896)),
}
IDS = torch.tensor([[2, 9, 7, 3, 5], [0, 0, 8, 7, 4]])
MASK = IDS.ne(0).long()


def recipe(size):
    return tomllib.loads((HERE / "configs" / f"qwen3-{size}-c-e10.toml").read_text(encoding="utf-8"))


class ShapesTests(unittest.TestCase):
    def test_sml(self):
        for size, (base, wide, mild) in SHAPES.items():
            cfg = recipe(size)
            saved = deepcopy(cfg)
            for arm in ARMS:
                with self.subTest(size=size, arm=arm):
                    expected = {"wide": wide, "mild": mild}.get(arm, base)
                    net = candidate(cfg, cfg["data"]["vocab"], 0, 11, arm)
                    self.assertEqual(cfg, saved)
                    info = json.loads(json.dumps(describe(net)))
                    count = sizes(net)["total"]
                    self.assertEqual((info["width"], info["layers"], count), expected)
                    self.assertTrue(0 <= base[2] - count < .0005 * base[2])
                    self.assertIs(net.model.embed_tokens.weight, net.lm_head.weight)
                    self.assertEqual(net.config.num_hidden_layers, info["layers"])
                    self.assertEqual(info["heads"], info["kv_heads"])
                    self.assertEqual(info["heads"] * info["head_dim"], info["width"])
                    self.assertEqual(info["activation"], "relu2" if arm == "relu2" else "geglu")
                    self.assertEqual(training_geglu(net, "2.1", "eager", None),
                                     None if arm == "relu2" else "torch")
                    for layer, f in zip(net.model.layers, info["ffn"], strict=True):
                        b = layer.block
                        self.assertEqual((b.heads, b.dim), (info["heads"], info["head_dim"]))
                        # Three halves of eight-aligned FFNs are multiples of twelve.
                        self.assertEqual(f % (12 if arm == "relu2" else 8), 0)
                        proj = b.expand if arm == "relu2" else b.gate_up
                        self.assertEqual(proj.weight.shape, (f if arm == "relu2" else 2 * f, info["width"]))
                        self.assertEqual(b.down.weight.shape, (info["width"], f))
                    self.check_backward_and_cache(net)
                    del net

    def check_backward_and_cache(self, net):
        labels = IDS.masked_fill(MASK == 0, -100)
        loss = net.train()(IDS, attention_mask=MASK, labels=labels, use_cache=False).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad.norm()), name)
        net.zero_grad(set_to_none=True)
        with torch.no_grad():
            net.eval()
            full = net(IDS, attention_mask=MASK, use_cache=False).logits[:, -1]
            cache = net(IDS[:, :-1], attention_mask=MASK[:, :-1], use_cache=True).past_key_values
            step = net(IDS[:, -1:], attention_mask=MASK, past_key_values=cache, use_cache=True)
            self.assertEqual(cache.get_seq_length(), IDS.size(1))
            self.assertEqual(len(cache.layers), len(net.model.layers))
            torch.testing.assert_close(step.logits[:, -1], full, atol=1e-5, rtol=1e-5)

    def test_lr_is_unmodified_and_relu2_keeps_attention(self):
        cfg = recipe("s")
        ref = build(cfg, 8192, 0, 3).eval()
        for arm in ("base", "lr", "relu2"):
            net = candidate(cfg, 8192, 0, 3, arm).eval()
            if arm == "relu2":
                # Disable the FFN only. Compare the entire remaining path to stock.
                with torch.no_grad():
                    for layer, original in zip(net.model.layers, ref.model.layers, strict=True):
                        self.assertEqual(layer.block.down.in_features * 2, original.block.down.in_features * 3)
                        layer.block.down.weight.zero_()
                        original.block.down.weight.zero_()
            with torch.no_grad():
                torch.testing.assert_close(net(IDS, use_cache=False).logits,
                                           ref(IDS, use_cache=False).logits, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
