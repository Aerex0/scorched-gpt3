import torch

from common.attention import CausalSelfAttention


def test_band_mask_pattern():
    attn = CausalSelfAttention(d_model=16, n_heads=2, context_len=6, dropout=0.0, local_window=3)
    expected = torch.tensor([
        [1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [0, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1],
    ], dtype=torch.bool)
    assert torch.equal(attn.causal_mask, expected)


def test_banded_layer_ignores_tokens_outside_the_window():
    torch.manual_seed(0)
    attn = CausalSelfAttention(d_model=16, n_heads=2, context_len=12, dropout=0.0, local_window=4).eval()
    x = torch.randn(1, 12, 16)
    changed = x.clone()
    changed[:, 2] += 1.0                         # perturb token 2
    with torch.no_grad():
        a, b = attn(x), attn(changed)
    assert torch.allclose(a[:, :2], b[:, :2])               # earlier tokens: causal
    assert not torch.allclose(a[:, 2:6], b[:, 2:6])         # positions 2..5 see token 2
    assert torch.allclose(a[:, 6:], b[:, 6:])               # 6+ are outside the window of 4


def test_dense_layer_sees_everything_before():
    torch.manual_seed(0)
    attn = CausalSelfAttention(d_model=16, n_heads=2, context_len=12, dropout=0.0).eval()
    x = torch.randn(1, 12, 16)
    changed = x.clone()
    changed[:, 2] += 1.0
    with torch.no_grad():
        a, b = attn(x), attn(changed)
    assert not torch.allclose(a[:, 11], b[:, 11])
