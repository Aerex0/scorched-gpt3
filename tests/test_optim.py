import torch

from common.optim import build_optimizer
from config import TINY
from model import GPT3
from tests.helpers import tiny_test_config


def test_no_weight_decay_on_biases_and_layernorm():
    model = GPT3(tiny_test_config())
    opt = build_optimizer(model, lr=1e-3, weight_decay=TINY.weight_decay, betas=TINY.betas)
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() == 1 for p in no_decay["params"])
    ln_gamma = model.blocks[0].ln1.gamma
    assert any(p is ln_gamma for p in no_decay["params"])
    assert opt.defaults["betas"] == (0.9, 0.95)
    # every parameter is in exactly one group (tied embedding counted once)
    n_unique = len({id(p) for p in model.parameters()})
    assert len(decay["params"]) + len(no_decay["params"]) == n_unique
