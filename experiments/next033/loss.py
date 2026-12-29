"""Auxiliary t+2 targets for the text pass. No changes to chat supervision."""
import torch.nn.functional as F

from training import model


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
