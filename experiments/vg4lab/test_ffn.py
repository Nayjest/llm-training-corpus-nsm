import tomllib
import unittest
from pathlib import Path
import torch

from experiments.vg4lab import run
from training import train, tokenizer


class Screen(unittest.TestCase):
    def test_ffn(self):
        for size in "sml":
            cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text('utf8'))
            model = run.candidate(cfg, 8192, 0, 0, 'ffn')
            widths = model.config.ffn_widths
            self.assertEqual(widths[0], 0)
            self.assertEqual(widths[-1], 0)
            x = torch.randint(0, 8192, (2,9))
            loss,n = train.text_loss(model, model.model, x, 2, 0)
            loss.backward()
            self.assertEqual(n,16)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            model.eval()
            with torch.no_grad():
                hidden=model(x,use_cache=False).logits
                r=model(x[:,:-1],use_cache=True)
                tail=model(x[:,-1:],past_key_values=r.past_key_values,use_cache=True)
                torch.testing.assert_close(hidden[:,-1],tail.logits[:,0],rtol=1e-4,atol=1e-4)
            del model,loss,r,tail

    def test_suites(self):
        items,prompts = run.cases()
        self.assertEqual(len(items),2818)
        self.assertEqual(len(prompts),2818)
        stats=run.bench.totals(run.bench.score(items,['']*2818))
        self.assertEqual(stats['all']['total'],2818)
        self.assertEqual(stats['bench_version'],'7.0.0')
        cfg=tomllib.loads(Path("training/configs/s-c-e10.toml").read_text('utf8'))
        tok=tokenizer.for_config(cfg,'0.36.0')
        self.assertIn('whole-d0.36.0-chat-digits',tok)
        self.assertEqual(tokenizer.load(tok).get_vocab_size(),8192)

