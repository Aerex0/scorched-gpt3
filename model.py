"""
GPT-3: architecturally GPT-2, scaled up ~100x, plus alternating dense / sparse attention.

What GPT-3 adds on top of GPT-2:
  * Alternating dense and locally banded sparse attention layers (as in the Sparse
    Transformer). Even-numbered blocks (0, 2, ...) attend over the whole causal context;
    odd-numbered blocks only see the last `local_window` tokens.
  * The rest of the change is the training recipe (see config.py / common/trainer.py):
    AdamW with betas (0.9, 0.95), weight decay 0.1, gradient clipping at 1.0, warmup +
    cosine decay to 10%, and very large batches (we emulate them with gradient accumulation).
  * And scale: 175B parameters, 2048-token context, 300B training tokens. Its main finding
    is in-context (few-shot) learning, see few_shot.py.

Inherited from GPT-2 (and why it is there):
  * Pre-LayerNorm: x = x + Sublayer(LN(x)) instead of x = LN(x + Sublayer(x)).
    The residual path from the input to the output is now a clean sum with no normalization
    in the way, so gradients flow straight through even with 48 layers. Post-LN needs careful
    warmup and becomes unstable as depth grows.
  * A final LayerNorm after the last block. With Pre-LN the residual stream itself is never
    normalized, so it gets one last LN before the LM head.
  * Residual projections (attention out_proj and the FFN's second linear) are initialised with
    std 0.02 / sqrt(2 * n_layers). Every block adds two outputs to the residual stream, so
    without the scaling its variance grows with depth.
  * Byte-level BPE tokenizer (common/bpe_tokenizer.py), 1024-token context, bigger models.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.attention import CausalSelfAttention
from common.embeddings import GPTEmbeddings, position_ids_from_mask
from common.feed_forward import FeedForward
from common.layer_norm import LayerNorm


def layer_window(layer_idx, cfg):
    """None = dense attention; otherwise the band width of a sparse layer."""
    if cfg.local_window and layer_idx % 2 == 1:
        return cfg.local_window
    return None


class GPT3Block(nn.Module):
    """One decoder block with Pre-LayerNorm (LN applied to the sublayer's input)."""

    def __init__(self, cfg, local_window=None):
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.context_len, cfg.dropout,
                                        local_window=local_window)
        self.ln2 = LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, x, attention_mask=None):
        x = x + self.attn(self.ln1(x), attention_mask)   # normalise, attend, add back
        x = x + self.ffn(self.ln2(x))                     # normalise, feed-forward, add back
        return x


class GPT3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embeddings = GPTEmbeddings(cfg.vocab_size, cfg.context_len, cfg.d_model, cfg.dropout)
        # Dense attention in even layers, locally banded sparse attention in odd layers
        self.blocks = nn.ModuleList([
            GPT3Block(cfg, local_window=layer_window(i, cfg)) for i in range(cfg.n_layers)
        ])
        self.ln_final = LayerNorm(cfg.d_model)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embeddings.token_emb.weight   # weight tying

        self.apply(self._init_weights)
        # Scaled init for the layers that write into the residual stream
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.linear2.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, attention_mask=None):
        """
        idx:            (batch_size, seq_len) input token ids
        targets:        (batch_size, seq_len) next-token ids or None; -100 = ignore
        attention_mask: (batch_size, seq_len) 1 = real token, 0 = <pad>, or None
        """
        position_ids = position_ids_from_mask(attention_mask) if attention_mask is not None else None
        x = self.embeddings(idx, position_ids)
        for block in self.blocks:
            x = block(x, attention_mask)
        x = self.ln_final(x)
        logits = self.lm_head(x)                          # (batch_size, seq_len, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(), targets.view(-1), ignore_index=-100
            )
        return logits, loss


def count_parameters(cfg):
    """Analytic parameter count (no model is built); tests/ checks it against a real model."""
    d, d_ff, V, T, L = cfg.d_model, cfg.d_ff, cfg.vocab_size, cfg.context_len, cfg.n_layers
    embeddings = V * d + T * d                      # LM head is tied, so it adds nothing
    attention = 4 * (d * d + d)
    feed_forward = (d * d_ff + d_ff) + (d_ff * d + d)
    layer_norms = 2 * (2 * d)
    final_ln = 2 * d
    return embeddings + L * (attention + feed_forward + layer_norms) + final_ln
