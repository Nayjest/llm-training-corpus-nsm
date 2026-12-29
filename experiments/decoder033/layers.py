"""Research-only changes to the vg1 decoder at a fixed trainable parameter count."""
import torch
from torch import nn
import torch.nn.functional as F

from training import model, train
from training.value_gated import ValueGatedLayer

ARMS = ("base", "geglu", "rope50", "rope75", "combo", "mtp", "repeat")


class Layer(ValueGatedLayer):
    """Pinned vg1 forward with independent gate activation and rotary fraction."""

    def forward(self, x, phases, mask, cache, depth, first_v):
        b = self.block
        batch, length, width = x.shape
        z = b.attn_norm(x)
        projected = b.qkv(z).view(batch, length, 3 * b.heads, b.dim)
        qk, v = projected.split((2 * b.heads, b.heads), dim=2)
        qk = b.qk_norm(qk).unflatten(2, (2, b.heads))
        qk = (qk * b.qk_gain.view(2, 1, b.dim)).flatten(2, 3)
        cos, sin = phases
        if self.rotary == b.dim:
            left, right = qk.chunk(2, dim=-1)
            qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        else:
            # Even coverage of the original frequency range. Skip every second
            # or fourth pair and leave the rest of the channels unrotated.
            if self.rotary * 2 == b.dim:
                cos, sin = cos[..., ::2], sin[..., ::2]
            else:
                cos = cos.unflatten(-1, (-1, 4))[..., :3].flatten(-2)
                sin = sin.unflatten(-1, (-1, 4))[..., :3].flatten(-2)
            half = self.rotary // 2
            left, right, tail = qk.split((half, half, b.dim-self.rotary), dim=-1)
            qk = torch.cat((left * cos - right * sin, right * cos + left * sin, tail), dim=-1)
        q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        if first_v is None:
            first_v = v
        else:
            v = self.mix_values(z, v, first_v)
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, depth)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           is_causal=mask is None and length > 1,
                                           dropout_p=b.dropout if self.training else 0.)
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = b.gate_up(b.ffn_norm(x)).chunk(2, dim=-1)
        return x + b.down((F.gelu(gate) if self.geglu else F.silu(gate)) * up), first_v


@torch.no_grad()
def adapt(net, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if net.config.ffn_activation != "silu":
        raise ValueError("use a vg1 model as the reference for this ablation")
    initial = model.sizes(net)
    layers = net.model.layers
    if arm in ("geglu", "rope50", "rope75", "combo"):
        for layer in layers:
            layer.__class__ = Layer
            layer.geglu = arm in ("geglu", "combo")
            dim = layer.block.dim
            if dim % 8:
                raise ValueError("head dimension must be a multiple of eight")
            layer.rotary = {"geglu": dim, "rope50": dim//2, "combo": dim//2, "rope75": dim*3//4}[arm]
    elif arm == "repeat":
        # One more pass through the central pair. Each execution has its own KV slot.
        k = len(layers)//2 + 1
        net.model.layers = nn.ModuleList([*layers[:k], *layers[k-2:k], *layers[k:]])
        net.config.num_hidden_layers = len(net.model.layers)
    elif arm == "mtp":
        # Trade eight SwiGLU channels for a rank-12 residual adapter to t+2.
        # Both cost 24 * hidden_size. The vocabulary projection stays tied.
        b = layers[-1].block
        gate, up = b.gate_up.weight.chunk(2)
        d = net.config.hidden_size
        b.gate_up.weight = nn.Parameter(torch.cat((gate[:-8], up[:-8])))
        b.down.weight = nn.Parameter(b.down.weight[:, :-8].contiguous())
        b.gate_up.out_features -= 16
        b.down.in_features -= 8
        net.future = nn.Sequential(nn.Linear(d, 12, bias=False), nn.SiLU(), nn.Linear(12, d, bias=False))
        net.future[0].weight.normal_(std=net.config.initializer_range)
        net.future[2].weight.zero_()
    if model.sizes(net) != initial:
        raise ValueError("parameter budget mismatch")
    return net


def future_mask(labels, eos):
    # The next two tokens must both be supervised, within the same record.
    nxt, future = labels[:, 1:-1], labels[:, 2:]
    return (nxt != eos) & (nxt != -100) & (future != -100)


def two_token_loss(net, decoder, batch, batch_size, eos, instruction_mask=None):
    labels = batch.masked_fill(batch < 0, -100)
    if instruction_mask is not None:
        labels[:len(instruction_mask)].masked_fill_(~instruction_mask, -100)
    with model.autocast(batch.device):
        forward = decoder if len(batch) == batch_size else net.model
        h = forward(input_ids=batch.masked_fill(batch < 0, eos), use_cache=False).last_hidden_state
        nxt = labels[:, 1:]
        valid = nxt != -100
        main = F.cross_entropy(net.lm_head(h[:, :-1][valid]).float(), nxt[valid])
        mask = future_mask(labels, eos)
        z = h[:, :-2][mask]
        logits = net.lm_head(z + net.future(z)).float()
        aux = F.cross_entropy(logits, labels[:, 2:][mask], reduction="sum") / mask.sum().clamp_min(1)
        return .85 * main + .15 * aux, valid.sum()


def loss_fn(arm):
    return two_token_loss if arm == "mtp" else train.text_loss
