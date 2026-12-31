"""Fused training gradient for logits after the text mask removed ignored labels."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _backward(logp, labels, scale, grad, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    offsets = row * width + col
    target = tl.load(labels + row)
    nll_grad = tl.load(scale)
    prob = libdevice.exp(tl.load(logp + offsets))
    value = tl.where(col == target, nll_grad, 0.) - prob * nll_grad
    tl.store(grad + offsets, value)


class CompactCE(torch.autograd.Function):
    """Native FP32 forward. Write the BF16 gradient without dense FP32 intermediates."""

    @staticmethod
    def forward(ctx, logits, targets):
        logp = F.log_softmax(logits.float(), dim=-1)
        ctx.save_for_backward(logp, targets)
        return F.nll_loss(logp, targets)

    @staticmethod
    def backward(ctx, dy):
        logp, targets = ctx.saved_tensors
        n, width = logp.shape
        # Every row has exactly one supervised target. The sum of its log
        # probability gradients equals the one nonzero entry, -dy / n.
        scale = -dy.float() / dy.new_full((), n, dtype=torch.float32)
        grad = torch.empty_like(logp, dtype=torch.bfloat16)
        _backward[(n, width // 1024)](logp, targets, scale, grad, width, 1024, enable_fp_fusion=True)
        return grad, None
