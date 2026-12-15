"""
GPT-3 configurations.

PAPER_SIZES are the eight models from "Language Models are Few-Shot Learners" (Brown et al.,
2020, Table 2.1). They are for documentation and the parameter-count printout only. We never
instantiate them: GPT-3 175B needs ~350 GB just to hold its weights in 16-bit.

TINY keeps the GPT-3 recipe (alternating dense / banded attention, AdamW with betas
(0.9, 0.95), weight decay 0.1, clipping at 1.0, warmup + cosine to 10%) at laptop scale.
"""
from dataclasses import dataclass, asdict


@dataclass
class GPTConfig:
    # --- Model ---
    vocab_size: int = 4096      # our byte-level BPE vocabulary (GPT-3: 50257, same as GPT-2)
    context_len: int = 256      # GPT-3: 2048
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024            # 4 * d_model
    dropout: float = 0.1        # GPT-3 does not say; small models still benefit from some
    local_window: int = 64      # band width of the sparse layers (odd-numbered layers); 0 = all dense

    # --- Training (GPT-3 recipe, Appendix B) ---
    batch_size: int = 32        # sequences per forward pass (what fits in GPU memory)
    grad_accum_steps: int = 2   # effective batch = batch_size * grad_accum_steps sequences
    lr: float = 6e-4
    min_lr_ratio: float = 0.1   # "cosine decay for learning rate down to 10% of its value"
    warmup_steps: int = 100
    max_steps: int = 2000
    weight_decay: float = 0.1   # "weight decay of 0.1"
    betas: tuple = (0.9, 0.95)  # "Adam with beta1 = 0.9, beta2 = 0.95"
    grad_clip: float = 1.0      # "clip the global norm of the gradient at 1.0"
    stride: int = 128

    def to_dict(self):
        return asdict(self)


def _paper(n_layers, d_model, n_heads, batch_tokens, lr):
    # The paper quotes batch size in tokens; at context 2048 that is batch_tokens / 2048 sequences
    return GPTConfig(vocab_size=50257, context_len=2048, n_layers=n_layers, d_model=d_model,
                     n_heads=n_heads, d_ff=4 * d_model, local_window=256,
                     batch_size=batch_tokens // 2048, grad_accum_steps=1, lr=lr, stride=2048,
                     dropout=0.0)


# Table 2.1: name: (n_layers, d_model, n_heads, batch size in tokens, learning rate)
PAPER_SIZES = {
    "125M (Small)":  _paper(12, 768, 12, 500_000, 6.0e-4),
    "350M (Medium)": _paper(24, 1024, 16, 500_000, 3.0e-4),
    "760M (Large)":  _paper(24, 1536, 16, 500_000, 2.5e-4),
    "1.3B (XL)":     _paper(24, 2048, 24, 1_000_000, 2.0e-4),
    "2.7B":          _paper(32, 2560, 32, 1_000_000, 1.6e-4),
    "6.7B":          _paper(32, 4096, 32, 2_000_000, 1.2e-4),
    "13B":           _paper(40, 5140, 40, 2_000_000, 1.0e-4),
    "175B":          _paper(96, 12288, 96, 3_200_000, 0.6e-4),
}
PAPER = PAPER_SIZES["125M (Small)"]

# Laptop-sized: ~4.3M parameters
TINY = GPTConfig()

CONFIGS = {"paper": PAPER, "tiny": TINY}


if __name__ == "__main__":
    from model import count_parameters
    for name, cfg in PAPER_SIZES.items():
        print(f"GPT-3 PAPER {name:14s}: {count_parameters(cfg) / 1e6:12,.1f}M parameters")
    print(f"GPT-3 TINY {'':15s}: {count_parameters(TINY) / 1e6:12,.2f}M parameters")
