"""FFN compaction shared by the Project 3 model paths."""

from contextlib import contextmanager

from torch import nn


def valid_token_index(attention_mask):
    """Run once on the prepared CPU batch, never inside a Transformer block."""
    if attention_mask.device.type != "cpu":
        raise ValueError("Prepare valid indices from the CPU mask before inference")
    return attention_mask.reshape(-1).nonzero(as_tuple=True)[0].contiguous()


def gather_tokens(hidden, index):
    return hidden.reshape(-1, hidden.shape[-1]).index_select(0, index)


def scatter_tokens(compact, index, shape):
    # Only valid rows are written. Padding FFN outputs are finite zeros.
    flat = compact.new_zeros((shape[0] * shape[1], shape[2]))
    flat.index_copy_(0, index, compact)
    return flat.view(shape)


class CompactFFN(nn.Module):
    """V3 keeps the pretrained FFN between the two PyTorch copies."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.valid_index = None

    def forward(self, hidden):
        compact = gather_tokens(hidden, self.valid_index)
        compact = self.original(compact)  # [Nvalid,768], same weights/activation/dropout
        return scatter_tokens(compact, self.valid_index, hidden.shape)


@contextmanager
def use_ffns(model, wrappers):
    """Temporarily install FFN wrappers around the same pretrained weights."""
    if not wrappers:
        yield
        return
    blocks = model.distilbert.transformer.layer
    originals = [block.ffn for block in blocks]
    try:
        for block, wrapper in zip(blocks, wrappers):
            block.ffn = wrapper
        yield
    finally:
        for block, original in zip(blocks, originals):
            block.ffn = original


def run_with_ffns(runner, wrappers, before_forward):
    with use_ffns(runner.model, wrappers):
        return runner.run(before_forward=before_forward)
