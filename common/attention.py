import math
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """
    Multi-head *masked* self-attention, the only attention a decoder-only GPT needs.

    Compared with the encoder-decoder Transformer there is no cross-attention: queries,
    keys and values all come from the same sequence, and the causal mask stops each token
    from looking at tokens to its right (the ones it is trying to predict).

    local_window (GPT-3): if set, token i may only look at the previous `local_window` tokens
    (i - local_window < j <= i), a "locally banded sparse" pattern from the Sparse
    Transformer. GPT-3 alternates dense layers with these banded ones. A banded layer is
    cheaper (O(seq_len * window) useful scores instead of O(seq_len^2)); the dense layers in
    between still pass information across the whole context.

    Note: here the band is applied as a mask over the full score matrix, which shows the
    pattern clearly but saves no compute. Real sparse kernels skip the masked blocks entirely.
    """

    def __init__(self, d_model, n_heads, context_len, dropout=0.1, local_window=None):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # 1. Learnable projections for queries, keys and values
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # 2. Output projection that mixes the heads back together
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)    # on the attention weights
        self.resid_dropout = nn.Dropout(dropout)   # on the output, before the residual add

        # Lower-triangular causal mask, built once and stored on the module (not trained,
        # not saved in checkpoints). causal_mask[i, j] is True when token i may look at j <= i.
        causal = torch.tril(torch.ones(context_len, context_len, dtype=torch.bool))
        self.local_window = local_window
        if local_window is not None:
            # Keep only the band of the last `local_window` positions: j > i - local_window
            band = torch.triu(torch.ones(context_len, context_len, dtype=torch.bool),
                              diagonal=-(local_window - 1))
            causal = causal & band
        self.register_buffer("causal_mask", causal, persistent=False)

    def build_mask(self, seq_len, attention_mask=None):
        """Combine the causal mask with an optional padding mask. True = may attend."""
        mask = self.causal_mask[:seq_len, :seq_len]          # (seq_len, seq_len)
        mask = mask.view(1, 1, seq_len, seq_len)             # broadcast over batch and heads
        if attention_mask is not None:
            # attention_mask: (batch_size, seq_len), 1 = real token, 0 = <pad>.
            # A padded position must never be used as a *key*.
            key_is_real = attention_mask.bool().view(-1, 1, 1, seq_len)
            mask = mask & key_is_real                        # (batch_size, 1, seq_len, seq_len)
        return mask

    def scaled_dot_product(self, Q, K, V, mask):
        # Q, K, V: (batch_size, n_heads, seq_len, d_head)
        # (seq_len, d_head) @ (d_head, seq_len) -> (seq_len, seq_len) scores per head
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)

        # Masked positions get the most negative number the dtype can hold, so they become
        # 0 after softmax. (A hard-coded -1e9 would overflow in float16 mixed precision.)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        # (seq_len, seq_len) @ (seq_len, d_head) -> (seq_len, d_head)
        return torch.matmul(weights, V)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, d_model = x.shape

        # Linear projections, then split d_model into n_heads x d_head:
        # (batch_size, seq_len, d_model) -> (batch_size, n_heads, seq_len, d_head)
        Q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        mask = self.build_mask(seq_len, attention_mask)
        attn_out = self.scaled_dot_product(Q, K, V, mask)   # (batch_size, n_heads, seq_len, d_head)

        # Concatenate the heads back together. .contiguous() is needed before .view()
        # after a transpose.
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        return self.resid_dropout(self.out_proj(attn_out))
