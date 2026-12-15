import dataclasses

import torch

from config import TINY


def tiny_test_config(**overrides):
    """An even smaller config so tests run in seconds on CPU. Dropout off = deterministic."""
    base = dataclasses.replace(TINY, vocab_size=97, context_len=32, n_layers=2, d_model=64,
                               n_heads=4, d_ff=256, dropout=0.0, local_window=8,
                               grad_accum_steps=1)
    return dataclasses.replace(base, **overrides)


def overfit_single_batch(model, vocab_size, steps=400, lr=3e-3, seed=0):
    """Train on one fixed random batch; a correct model + loss should memorise it."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, vocab_size, (4, 33), generator=g)
    x, y = tokens[:, :-1], tokens[:, 1:]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()
