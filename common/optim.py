import torch


def build_optimizer(model, lr, weight_decay, betas):
    """
    AdamW with two parameter groups:
      * decay:    weight matrices and embeddings (2-D tensors)
      * no decay: biases and LayerNorm gains/shifts (1-D tensors)

    Shrinking a bias or a LayerNorm scale toward 0 only hurts, so the GPT papers exclude them
    ("on all non bias or gain weights").
    """
    decay, no_decay = [], []
    seen = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:   # tied weights appear twice; add them once
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 else no_decay).append(p)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas))
