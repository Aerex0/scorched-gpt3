import math


def warmup_cosine(step, warmup_steps, total_steps, min_lr_ratio=0.0):
    """
    Learning-rate multiplier (0..1) for a given optimizer step.

      * Linear warmup from ~0 to 1 over `warmup_steps`. Early on, Adam's moment estimates
        are noisy and big updates can wreck a fresh model, so we start small.
      * Cosine decay from 1 down to `min_lr_ratio` over the remaining steps.
      * Flat at `min_lr_ratio` after `total_steps`.

    Used with torch.optim.lr_scheduler.LambdaLR and stepped once per optimizer step (not per
    epoch), so the shape does not depend on dataset size.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr_ratio
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)  # 0 -> 1
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))                     # 1 -> 0
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
