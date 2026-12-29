"""Exercise the actual production model, including padding, caching and compiled training."""
import tomllib
import unittest
import tempfile
from pathlib import Path

import torch

from training import common, model, train
from .layers import ARMS, Layer, adapt, loss_fn, future_mask


def make(size, arm):
    config = tomllib.loads((common.HERE / f"configs/qwen3-{size}-c-e10.toml").read_text(encoding="utf-8"))
    config["model"]["arch_version"] = 1
    return adapt(model.build(config, 8192, 0, 0), arm)


class TestVariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_budget(self):
        for size in "sml":
            base = make(size, "base")
            params = model.sizes(base)
            print(size, params["total"], flush=True)
            for arm in ARMS:
                with self.subTest(size=size, arm=arm):
                    net = make(size, arm)
                    self.assertEqual(model.sizes(net), params)
                    self.assertEqual(net.config.num_hidden_layers, len(net.model.layers))
                    self.assertEqual(len(net.model.layers), len(base.model.layers)+2*(arm=="repeat"))
                    if arm == "repeat":
                        j = len(base.model.layers)//2
                        self.assertIs(net.model.layers[j], net.model.layers[j+2])
                    del net

    def test_candidate(self):
        x = torch.randint(1, 200, (1, 17))
        with tempfile.TemporaryDirectory() as tmp:
            config = tomllib.loads((common.HERE / "configs/qwen3-s-c-e10.toml").read_text(encoding="utf-8"))
            net = model.build(config, 8192, 0, 0).eval()
            y = net(x, use_cache=False).logits
            ref = make("s", "geglu").eval()
            torch.testing.assert_close(y, ref(x, use_cache=False).logits, rtol=0, atol=0)
            self.assertFalse(torch.equal(y, make("s", "base").eval()(x, use_cache=False).logits))
            model.export(net, Path(tmp))
            again = model.load_model(tmp, local_files_only=True).eval()
            self.assertEqual(again.config.ffn_activation, "gelu")
            torch.testing.assert_close(y, again(x, use_cache=False).logits, rtol=0, atol=0)
            loss, count = train.text_loss(net.train(), net.model, x, 1, 0)
            loss.backward()
            train.optimizer_of(net, config["train"]).step()
            self.assertEqual(int(count), 16)

    def test_loss_mask(self):
        labels = torch.tensor([[2, 4, 0, 5, 6, 8, -100, -100], [3, -100, 2, 8, 0, -100, 9, 0]])
        self.assertEqual(future_mask(labels, 0).tolist(),
                         [[True, False, True, True, False, False], [False, True, True, False, False, True]])
        net = make("s", "mtp")
        batch = torch.tensor([[5, 7, 0, -1]])
        loss, count = loss_fn("mtp")(net, net.model, batch, 1, 0, torch.tensor([[True, False, True, False]]))
        self.assertEqual(count.item(), 1)
        self.assertTrue(torch.isfinite(loss))

    def test_identity(self):
        net = make("s", "base").eval()
        x = torch.randint(1, 100, (2, 13))
        expected = net(x, use_cache=False).logits.detach()
        for layer in net.model.layers:
            layer.__class__ = Layer
            layer.geglu = False
            layer.rotary = 64
        torch.testing.assert_close(net(x, use_cache=False).logits, expected, rtol=0, atol=0)

    def test_cache_gradients(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                torch.compiler.reset()
                net = make("s", arm).train()
                graph = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
                tokens = torch.randint(1, 100, (2, 25))
                loss, count = loss_fn(arm)(net, graph, tokens, 2, 0)
                self.assertEqual(int(count), 48)
                loss.backward()
                for name, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                net.eval()
                with torch.no_grad():
                    first = net(tokens, use_cache=False).logits
                    changed = tokens.clone()
                    changed[:, 13:] = 0
                    other = net(changed, use_cache=False).logits
                    torch.testing.assert_close(other[:, :13], first[:, :13], atol=1e-4, rtol=1e-4)
                    mask = torch.ones_like(tokens)
                    mask[0, :3] = 0
                    padded = net(tokens, attention_mask=mask, use_cache=False).logits
                    short = net(tokens[:1, 3:], use_cache=False).logits
                    torch.testing.assert_close(padded[:1, 3:], short, atol=1e-4, rtol=1e-4)
                    cache = net(tokens[:, :-1], attention_mask=mask[:, :-1], use_cache=True).past_key_values
                    last = net(tokens[:, -1:], attention_mask=mask, past_key_values=cache, use_cache=True)
                    torch.testing.assert_close(last.logits, padded[:, -1:], atol=1e-4, rtol=1e-4)

                    def generate(cached):
                        return net.generate(input_ids=tokens, attention_mask=mask, do_sample=False,
                                            max_new_tokens=5, use_cache=cached, pad_token_id=0)
                    self.assertTrue(torch.equal(generate(True), generate(False)), arm)
                print("passed", arm, flush=True)


if __name__ == "__main__":
    unittest.main()
