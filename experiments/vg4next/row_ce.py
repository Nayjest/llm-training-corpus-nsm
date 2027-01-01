"""One program per row for the full compacted training loss."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _row_max_logsum(x, target, stats, loss, width: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    values = tl.load(x + row * width + cols).to(tl.float32)
    largest = tl.max(values, 0)
    total = tl.sum(libdevice.exp(values - largest), 0)
    log_sum = libdevice.log(total)
    observed = tl.load(x + row * width + tl.load(target + row)).to(tl.float32)
    tl.store(loss + row, log_sum - (observed - largest))
    tl.store(stats + row * 2, largest)
    tl.store(stats + row * 2 + 1, log_sum)


@triton.jit
def _grad(x, target, stats, scale, dx, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    offsets = row * width + col
    labels = tl.load(target + row)
    nll_grad = tl.load(scale)
    maximum = tl.load(stats + row * 2)
    logsum = tl.load(stats + row * 2 + 1)
    value = tl.load(x + offsets).to(tl.float32)
    prob = libdevice.exp((value - maximum) - logsum)
    tl.store(dx + offsets, tl.where(col == labels, nll_grad, 0.) - prob * nll_grad)


class Both(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        n, width = logits.shape
        assert width == 8192 and logits.dtype == torch.bfloat16 and logits.is_contiguous()
        assert targets.dtype == torch.int64 and targets.is_contiguous()
        stats = logits.new_empty((n, 2), dtype=torch.float32)
        row_loss = logits.new_empty(n, dtype=torch.float32)
        _row_max_logsum[(n,)](logits, targets, stats, row_loss, width, num_warps=8)
        ctx.save_for_backward(logits, targets, stats)
        return row_loss.mean()

    @staticmethod
    def backward(ctx, dy):
        x, targets, stats = ctx.saved_tensors
        n, width = x.shape
        scale = -dy.float() / dy.new_full((), n, dtype=torch.float32)
        grad = torch.empty_like(x)
        _grad[(n, width // 1024)](x, targets, stats, scale, grad, width, 1024)
        return grad, None
