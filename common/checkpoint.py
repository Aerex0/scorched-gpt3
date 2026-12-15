import csv
import os

import torch


def save_checkpoint(path, model, optimizer, cfg, step, val_loss, tokenizer_path):
    """Save everything needed to resume training or sample from the model later."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg.to_dict(),
            "step": step,
            "val_loss": val_loss,
            "tokenizer_path": tokenizer_path,
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)


def write_history(path, history):
    """history: list of dicts with the same keys -> CSV (one row per evaluation)."""
    if not history:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
