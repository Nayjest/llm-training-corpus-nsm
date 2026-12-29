"""Exercise GEGLU candidates before shipping. No model or data download."""
import tempfile
import tomllib
import unittest
from pathlib import Path

import torch

from training import model, train, common
from .loss import two_token_loss, future_mask

ARMS = ("rope50", "rope75", "mtp", "repeat")


def make(size, arm="base"):
    cfg = tomllib.loads((common.HERE / f"configs/qwen3-{size}-c-e10.toml").read_text(encoding="utf-8"))
    cfg["tag"] = arm+"x033"
    net = model.build(cfg, 8192, 0, 0)
    return cfg, net


class Study(unittest.TestCase):
    def test_sizes(self):
        for size in "sml":
            cfg, base = make(size)
            expected = common.read_json(Path(__file__).parents[1]/"decoder033/results"/size/"vg2/run.json")
            self.assertEqual(model.sizes(base)["total"], expected["parameters"])
            for arm in ARMS:
                with self.subTest(size=size, arm=arm):
                    cfg, net = make(size, arm)
                    self.assertEqual(model.sizes(base), model.sizes(net))
                    self.assertEqual(net.config.study_arm, arm)
                    self.assertEqual(net.config.ffn_activation, "gelu")
                    self.assertEqual(len(net.model.execution), net.config.num_hidden_layers)
                    self.assertEqual(net.config.num_hidden_layers, cfg["model"]["layers"] + 2*(arm=="repeat"))
                    self.assertEqual(net.model.layers[0].rotary, {"rope50":32, "rope75":48}.get(arm,64))
                    if arm == "repeat":
                        j = len(net.model.layers)//2
                        self.assertEqual(net.model.execution[j-1:j+1], net.model.execution[j+1:j+3])
                    for k,v in base.named_parameters():
                        t=net.get_parameter(k)
                        if t.shape != v.shape:
                            self.assertEqual(arm,"mtp")
                            if "gate_up" in k:
                                v = torch.cat([w[:-8] for w in v.chunk(2)])
                            else:
                                v = v[:,:-8]
                        self.assertTrue(torch.equal(t, v), k)
                    del net

    def test_mask(self):
        labels = torch.tensor([[2, 4, 0, 5, 6, 8, -100, -100], [3, -100, 2, 8, 0, -100, 9, 0]])
        self.assertEqual(future_mask(labels, 0).tolist(),
                         [[True, False, True, True, False, False], [False, True, True, False, False, True]])
        _, net = make("s","mtp")
        loss, count = two_token_loss(net, net.model, torch.tensor([[5, 7, 0, -1]]), 1, 0,
                                    torch.tensor([[True, False, True, False]]))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(count.item(), 1)

    def test_training_cache_and_export(self):
        for arm in ARMS:
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                cfg, net = make("s", arm)
                torch.compiler.reset()
                graph = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
                tokens = torch.randint(1, 100, (2, 25))
                lossfn = two_token_loss if arm == "mtp" else train.text_loss
                loss, count = lossfn(net.train(), graph, tokens, 2, 0)
                self.assertEqual(int(count), 48)
                loss.backward()
                for name, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                train.optimizer_of(net, cfg["train"]).step()
                with torch.no_grad():
                    first = net.eval()(tokens, use_cache=False).logits
                    changed = tokens.clone()
                    changed[:, 13:] = 0
                    torch.testing.assert_close(net(changed, use_cache=False).logits[:,:13], first[:,:13])
                    model.export(net, Path(tmp))
                    again = model.load_model(tmp, local_files_only=True).eval()
                    self.assertEqual(again.config.study_arm,arm)
                    torch.testing.assert_close(again(tokens, use_cache=False).logits, first, rtol=0, atol=0)
                    prefix = again(tokens[:,:-1], use_cache=True)
                    self.assertEqual(len(prefix.past_key_values.layers), net.config.num_hidden_layers)
                    last = again(tokens[:,-1:], past_key_values=prefix.past_key_values, use_cache=True)
                    torch.testing.assert_close(first[:,-1], last.logits[:,0], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
