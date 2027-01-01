"""Keep recurrent Canon-A history even though this layer stores no KV pairs."""
import torch
import torch.nn.functional as F


def local_mix(z, taps, mask=None, cache=None, depth=0):
    """Residual convolution. Retain the last three normalized inputs per cache layer."""
    length = z.shape[1]
    if mask is not None:
        # The last causal query sees all unpadded keys. Zero left pads before
        # the FIR so their residual states cannot leak into the first tokens.
        visible = mask[:, 0, -1, -length:]
        keep = visible if visible.dtype == torch.bool else visible == 0
        z = z.masked_fill(~keep.unsqueeze(-1), 0)
    if cache is None:
        window = F.pad(z, (0, 0, 3, 0))
    else:
        if not hasattr(cache, "_canon_history"):
            cache._canon_history = {}
        history = cache._canon_history.get(depth)
        # The recurrent layer has no K/V slot. Its length stays zero throughout
        # greedy generation. Check the first regular layer for cache resets.
        if history is None or cache.get_seq_length(0) == 0:
            window = F.pad(z, (0, 0, 3, 0))
        else:
            window = torch.cat((history, z), dim=1)
        cache._canon_history[depth] = window[:, -3:].clone()

    # Fixed shifts let Inductor fuse the multiply-adds without a B×T×4×D tensor.
    y = torch.addcmul(z, z, taps[0])
    y = torch.addcmul(y, window[:, 2:length+2], taps[1])
    y = torch.addcmul(y, window[:, 1:length+1], taps[2])
    return torch.addcmul(y, window[:, :length], taps[3])
