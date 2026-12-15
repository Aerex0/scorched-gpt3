import torch
from torch.utils.data import Dataset


class NextTokenDataset(Dataset):
    """
    Cuts one long stream of token ids into fixed-size training windows.

    Each item is a window of context_len + 1 tokens, split into
        input  = window[:-1]   (what the model sees)
        target = window[1:]    (the token that comes next at every position)
    so a single window gives context_len next-token predictions at once.

    stride < context_len makes windows overlap, which gives more (correlated) samples
    from a small corpus.
    """

    def __init__(self, token_ids, context_len, stride=None):
        self.tokens = torch.as_tensor(token_ids, dtype=torch.long)
        self.context_len = context_len
        self.stride = stride or context_len
        assert len(self.tokens) > context_len, "corpus shorter than one context window"
        self.n_windows = (len(self.tokens) - context_len - 1) // self.stride + 1

    def __len__(self):
        return self.n_windows

    def __getitem__(self, i):
        start = i * self.stride
        window = self.tokens[start : start + self.context_len + 1]
        return window[:-1], window[1:]


def train_val_split(text, val_fraction=0.1):
    """Split by position (not randomly) so validation text is never seen in training."""
    cut = int(len(text) * (1 - val_fraction))
    return text[:cut], text[cut:]
