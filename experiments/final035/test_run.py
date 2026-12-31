"""Short CPU integration test for the branching logic; skip real generation/Inductor."""
import contextlib
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import torch

from experiments.final035 import run


class Replay(unittest.TestCase):
    def test_tail_and_reset(self):
        torch.manual_seed(0)
        cfg = tomllib.loads(Path("training/configs/qwen3-s-c-e10.toml").read_text())
        cfg['model'].update(hidden_size=64, heads=1, kv_heads=1, layers=2, ffn=192, head_dim=64)
        cfg['train'].update(batch=4, warmup=1)
        data = dict(configs={'s':cfg}, eos=0, counts=[1], chat_steps=4, tokenizer={'name':'test'},
                    vocab=256, seed=0, inputs_sha='test', prepare_s=0, chat_lr=.001)
        scores = []
        def check(net, tok, eos, out):
            out.mkdir(exist_ok=True)
            scores.append(net.lm_head.weight.clone().detach())
            return dict(passed=1,total=2)
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            dest = Path(tmp)
            mock = lambda obj, method, value: stack.enter_context(patch.object(obj,method,value))
            mock(run,'DEST',dest)
            mock(run, 'now', run.time.perf_counter)
            mock(run.tokenizer,'load',lambda _: None)
            mock(run.train,'text_decoder',lambda m, _: lambda **kw: m.model(**kw))
            mock(run.train,'training_geglu',lambda *args: 'triton')
            mock(run.chatbench,'measure',lambda *a: dict(comparisons={}))
            mock(run.scoring,'score',check)
            mock(run.transfer_bench,'cases',lambda: [])
            mock(run.transfer_bench,'predict',lambda *a: {})
            mock(run.transfer_bench,'report',lambda *a: dict(rank=dict(all=dict(source=dict(accuracy=.1)))))
            mock(torch.cuda,'get_device_name',lambda: 'cpu')
            x=torch.randint(256,(16,32))
            torch.save((x[:4].short(),torch.ones_like(x[:4],dtype=torch.bool)),dest/'epoch1.pt')
            torch.save((x.short(),x[:,1:].short()),dest/'chat.pt')
            run.execute(data,dest,'s','base')
            result=json.loads((dest/'s-base'/'done.json').read_text())
            self.assertEqual(list(result['scores']),['stock','ema','lr','compiled'])
            torch.testing.assert_close(scores[0],scores[3],rtol=0,atol=0)
            for i in [1,2]:
                self.assertFalse(torch.equal(scores[0],scores[i]))
            self.assertEqual({r['tokens'] for r in result['chat'].values()}, {16*31})
            self.assertEqual(result['text_tokens'],4*31)

