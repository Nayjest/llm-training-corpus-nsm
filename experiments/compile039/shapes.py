"""Study only. Keep the two token widths fixed, reuse a graph across row counts."""
import torch


def variable_rows(model, backend="inductor"):
    call = torch.compile(model.model, backend=backend, fullgraph=True, dynamic=None)

    def decode(*, input_ids, use_cache):
        torch._dynamo.mark_static(input_ids, 1)
        torch._dynamo.maybe_mark_dynamic(input_ids, 0)
        return call(input_ids=input_ids, use_cache=use_cache)

    return decode
