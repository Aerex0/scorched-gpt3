import torch
import torch.nn as nn


class GPTEmbeddings(nn.Module):
    """
    Token embedding + *learned* positional embedding.

    The original Transformer used fixed sinusoidal positions. GPT-1 instead learns one
    vector per position (0 .. context_len - 1), just like it learns one per token.
    """

    def __init__(self, vocab_size, context_len, d_model, dropout=0.1):
        super().__init__()
        self.context_len = context_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx, position_ids=None):
        # idx: (batch_size, seq_len) token ids
        batch_size, seq_len = idx.shape
        assert seq_len <= self.context_len, f"sequence of {seq_len} tokens exceeds context of {self.context_len}"

        if position_ids is None:
            # Plain case: positions 0, 1, 2, ... for every sequence in the batch
            position_ids = torch.arange(seq_len, device=idx.device).unsqueeze(0)

        tok = self.token_emb(idx)            # (batch_size, seq_len, d_model)
        pos = self.pos_emb(position_ids)     # (1 or batch_size, seq_len, d_model), broadcasts
        return self.dropout(tok + pos)


def position_ids_from_mask(attention_mask):
    """
    Turn a padding mask into position ids so that left padding does not shift positions.

    attention_mask: (batch_size, seq_len), 1 = real token, 0 = <pad>
    Example: mask [0, 0, 1, 1, 1] -> positions [0, 0, 0, 1, 2]
    (pad slots get position 0; they are never attended to, so their value does not matter)
    """
    positions = attention_mask.long().cumsum(dim=-1) - 1
    return positions.clamp(min=0)
