import math

import pytest

from common.lr_schedule import warmup_cosine


def test_linear_warmup():
    assert warmup_cosine(0, 10, 100) == pytest.approx(0.1)
    assert warmup_cosine(4, 10, 100) == pytest.approx(0.5)
    assert warmup_cosine(9, 10, 100) == pytest.approx(1.0)


def test_cosine_decay_to_min():
    assert warmup_cosine(10, 10, 100) == pytest.approx(1.0)
    assert warmup_cosine(55, 10, 100) == pytest.approx(0.5)                 # halfway down
    assert warmup_cosine(100, 10, 100, min_lr_ratio=0.1) == pytest.approx(0.1)
    assert warmup_cosine(10_000, 10, 100, min_lr_ratio=0.1) == pytest.approx(0.1)


def test_monotonic_after_warmup():
    values = [warmup_cosine(s, 10, 100) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_scheduler_steps_per_optimizer_step():
    import torch
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, 4, 20))
    lrs = []
    for _ in range(6):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[:4] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert lrs[5] < 1.0 and not math.isnan(lrs[5])
