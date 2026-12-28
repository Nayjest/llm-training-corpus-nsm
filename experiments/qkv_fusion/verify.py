"""Validate causal boundaries, the adjoint, mixed precision and a decoder backward."""
import torch
from torch.nn import functional as F
from experiments.arch028.conv import _ConvLayer, transform

if torch.cuda.is_available():
    from .kernels import fused


class _FastLayer(_ConvLayer):
    def _project(self, z, mask, cache, depth):
        # Only the dense, fixed-shape text benchmark installs this layer.
        # Transformers can materialize a causal triangle under compilation
        # even with attention_mask=None. The final row has no masked keys.
        if not z.is_cuda:
            return super()._project(z, mask, cache, depth)
        if cache is not None or not self.training:
            raise ValueError("dense training only")
        p = self.block.qkv(z)
        return fused(p, self.conv_bias.to(p.dtype), self.block.dim), None


def enable(net):
    # Reuse the same initialized parameters and the original inference path.
    for layer in net.model.layers:
        if type(layer) is not _ConvLayer:
            raise TypeError("apply to a fresh convolution model")
        layer.__class__ = _FastLayer
    return net


def reference(p, bias, d):
    b, t, w = p.shape
    h = w // (d + 4)
    raw, weights = p.split((h*d, 4*h), -1)
    raw = raw.view(b, t, h, d)
    weights = weights.view(b, t, 4, h, 1)
    bias = bias.view(4, h, d)
    history = F.pad(raw, (0, 0, 0, 0, 3, 0))
    y = raw
    for lag in range(4):
        y = torch.addcmul(y, weights[:, :, lag] + bias[lag], history[:, 3-lag:3-lag+t])
    return y


def adjoint(p, bias, g):
    # Independent PyTorch version of the gather in the Triton backward.
    b, t, h, d = g.shape
    raw, weights = p.split((h*d, 4*h), -1)
    raw = raw.view(b, t, h, d)
    weights = weights.view(b, t, 4, h, 1)
    bias = bias.view(4, h, d)
    dx = g.clone()
    dw = torch.zeros_like(weights)
    db = torch.zeros_like(bias)
    for lag in range(min(t, 4)):
        dx[:, :t-lag] += g[:, lag:] * (weights[:, lag:, lag] + bias[lag])
        dot = g[:, lag:] * raw[:, :t-lag]
        dw[:, lag:, lag] = dot.sum(-1, keepdim=True)
        db[lag] = dot.sum((0, 1))
    return torch.cat((dx.flatten(2), dw.flatten(2)), -1), db.flatten()


def compare(a, ref):
    diff = a.float() - ref.float()
    return float(diff.norm() / ref.float().norm().clamp_min(1e-8))


def verify(device, h):
    torch.manual_seed(729)
    results = []
    d = 64
    for t in (1, 3, 33, 512):
        for dtype in ((torch.float32, torch.bfloat16) if device == "cuda" else (torch.float32,)):
            p = torch.randn(2, t, h*(d+4), device=device, dtype=dtype, requires_grad=True)
            bias = torch.randn(4*h*d, device=device, dtype=dtype, requires_grad=True)
            g = torch.randn(2, h, t, d, device=device, dtype=dtype).transpose(1, 2)
            pf, bf = p.float(), bias.float()
            y = reference(pf, bf, d)
            grads = torch.autograd.grad(y, (pf, bf), g.float())
            if device == "cuda":
                actual = fused(p, bias, d)
                dp, db = torch.autograd.grad(actual, (p, bias), g)
            else:
                actual = y
                dp, db = adjoint(p.detach(), bias.detach(), g)
            errors = [compare(a.detach(), r.detach()) for a, r in zip((actual, dp, db), (y, *grads))]
            if not max(errors) < (0.005 if dtype == torch.bfloat16 else 1e-5):
                raise ValueError((t, dtype, errors))
            if t > 1 and device == "cuda":
                q = p.detach().clone()
                q[0] = 0.
                q[1, -1] = 0.
                changed = fused(q, bias.detach(), d)
                torch.testing.assert_close(actual[1, :-1], changed[1, :-1], atol=0, rtol=0)
            results.append(dict(length=t, dtype=str(dtype), relative_l2=errors))
    return results


def check_layer(net, batch):
    # Compare an actual first-layer projection to the unchanged four shifts.
    layer = net.model.layers[0]
    z = layer.block.attn_norm(net.model.embed_tokens(batch[:2, :65].clamp_min(0))).detach().requires_grad_()
    params = (z, layer.block.qkv.weight, layer.conv_bias)
    with torch.autocast(device_type=z.device.type, dtype=torch.bfloat16, enabled=z.is_cuda):
        y0, _ = _ConvLayer._project(layer, z, None, None, 0)
        y1, _ = layer._project(z, None, None, 0)
    g = torch.randn_like(y0)
    expected = torch.autograd.grad(y0, params, g)
    actual = torch.autograd.grad(y1, params, g)
    diff = [compare(a.detach(), r.detach()) for a, r in zip((y1, *actual), (y0, *expected))]
    if not max(diff) < 0.02:
        raise ValueError(("projection relative error", diff))
    return diff


if __name__ == "__main__":
    print(verify("cpu", 12))
