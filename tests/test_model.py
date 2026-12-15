import torch

from model import GPT3, count_parameters
from tests.helpers import overfit_single_batch, tiny_test_config


def make_model(**kw):
    torch.manual_seed(0)
    model = GPT3(tiny_test_config(**kw))
    model.eval()
    return model


def test_output_shapes():
    model = make_model()
    idx = torch.randint(0, 97, (3, 20))
    logits, loss = model(idx, targets=idx)
    assert logits.shape == (3, 20, 97)
    assert loss.dim() == 0


def test_causality_future_token_does_not_change_past_logits():
    model = make_model()
    idx = torch.randint(0, 97, (2, 16))
    changed = idx.clone()
    changed[:, 10] = (changed[:, 10] + 1) % 97        # change one token in the middle
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(changed)
    # Positions before the change must be identical, the changed position onward may differ
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6)
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_left_padding_does_not_change_logits():
    model = make_model()
    seq = torch.randint(2, 97, (1, 12))
    pad = torch.zeros(1, 5, dtype=torch.long)           # 5 <pad> tokens on the left
    padded = torch.cat([pad, seq], dim=1)
    mask = torch.cat([torch.zeros(1, 5), torch.ones(1, 12)], dim=1)
    with torch.no_grad():
        plain, _ = model(seq)
        with_pad, _ = model(padded, attention_mask=mask)
    assert torch.allclose(plain, with_pad[:, 5:], atol=1e-5)


def test_right_padding_does_not_change_logits():
    model = make_model()
    seq = torch.randint(2, 97, (1, 12))
    padded = torch.cat([seq, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(1, 12), torch.zeros(1, 4)], dim=1)
    with torch.no_grad():
        plain, _ = model(seq)
        with_pad, _ = model(padded, attention_mask=mask)
    assert torch.allclose(plain, with_pad[:, :12], atol=1e-5)


def test_weight_tying():
    model = make_model()
    assert model.lm_head.weight is model.embeddings.token_emb.weight


def test_parameter_count_formula_matches_model():
    cfg = tiny_test_config()
    model = GPT3(cfg)
    assert count_parameters(cfg) == sum(p.numel() for p in model.parameters())


def test_paper_sizes_match_published_counts():
    from config import PAPER_SIZES
    expected = [125e6, 350e6, 760e6, 1.3e9, 2.7e9, 6.7e9, 13e9, 175e9]
    for (name, cfg), n in zip(PAPER_SIZES.items(), expected):
        assert abs(count_parameters(cfg) - n) / n < 0.05, name


def test_layers_alternate_dense_and_banded():
    model = GPT3(tiny_test_config(n_layers=4, local_window=8))
    windows = [block.attn.local_window for block in model.blocks]
    assert windows == [None, 8, None, 8]


def test_pre_ln_residual_init_is_scaled():
    import math
    cfg = tiny_test_config(n_layers=8, d_model=256, d_ff=1024)
    torch.manual_seed(0)
    model = GPT3(cfg)
    std = model.blocks[0].attn.out_proj.weight.std().item()
    assert abs(std - 0.02 / math.sqrt(2 * 8)) < 1e-3
    assert abs(model.blocks[0].attn.q_proj.weight.std().item() - 0.02) < 1e-3


def test_can_overfit_single_batch():
    torch.manual_seed(0)
    model = GPT3(tiny_test_config())
    final_loss = overfit_single_batch(model, vocab_size=97)
    assert final_loss < 0.05, final_loss
