"""Check the combined path including the recurrent layer and generation cache."""
import json
import unittest

import torch

from experiments.vg4lab import delta, run
from experiments.vg4next import combo


class ComboTests(unittest.TestCase):
    def test_budget_and_generation(self):
        for size in "sml":
            prior = next(combo.CONTROL.glob(f"*/{size}-delta/input.json"))
            meta = json.loads(prior.read_text())
            combo.check(meta)
            cfg = meta['configs'][size]
            net = combo.candidate(cfg, meta["vocab"], meta["eos"], 0, "combo")
            layers = net.model.layers
            self.assertIsInstance(layers[len(layers)//2], delta.DeltaLayer)
            count = run.train.sizes(net)["total"]
            base = json.loads((prior.parent/"done.json").read_text())["params"]
            self.assertTrue(.999 * base <= count <= base)
            ids = torch.randint(1, 8192, (2, 70))
            loss = net(ids, labels=ids, use_cache=False).loss
            loss.backward()
            for layer in layers:
                self.assertTrue(torch.isfinite(layer.taps.grad).all())
                self.assertTrue((layer.taps.grad.norm(dim=1) > 0).all())
            with torch.no_grad():
                net.eval()
                for layer in layers:
                    layer.taps.normal_(std=.5)
                mask = torch.ones_like(ids)
                mask[1, :6] = 0
                prefill = net(ids[:, :-3], attention_mask=mask[:, :-3], use_cache=True)
                cache = prefill.past_key_values
                for pos in range(ids.size(1)-3, ids.size(1)):
                    got = net(ids[:, pos:pos+1], attention_mask=mask[:, :pos+1],
                              past_key_values=cache, use_cache=True).logits[:, -1]
                    ref = net(ids[:, :pos+1], attention_mask=mask[:, :pos+1],
                              use_cache=False).logits[:, -1]
                    torch.testing.assert_close(got, ref, rtol=2e-5, atol=1e-5)
                args = dict(attention_mask=mask, do_sample=False, max_new_tokens=5)
                self.assertTrue(torch.equal(net.generate(ids, use_cache=True, **args),
                                            net.generate(ids, use_cache=False, **args)))
            del net, loss

    def test_compiled(self):
        meta = json.loads(next(combo.CONTROL.glob("*/s-delta/input.json")).read_text())
        net = combo.candidate(meta["configs"]["s"], 8192, 0, 0, "combo")
        ids = torch.randint(1,8192,(1,128))
        compiled = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
        out = compiled(ids, use_cache=False).last_hidden_state
        out.sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))


if __name__ == "__main__":
    unittest.main()
