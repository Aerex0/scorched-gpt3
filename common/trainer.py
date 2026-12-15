"""
A small, readable training loop shared by every GPT version.

What it does, in order, for every optimizer step:
  1. take `grad_accum_steps` shuffled micro-batches of (input, target) windows
  2. forward pass under torch.autocast (mixed precision) and next-token cross-entropy
  3. backward passes (gradients accumulate), gradient clipping, optimizer step
  4. step the LR schedule (per optimizer step, not per epoch)
and every `eval_interval` steps it measures validation loss, saves the best checkpoint and
the loss history CSV; every `sample_interval` steps it prints a generated sample.
"""
import math
import os
import time
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

from common.checkpoint import save_checkpoint, write_history
from common.generate import generate
from common.lr_schedule import warmup_cosine
from common.optim import build_optimizer


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_amp_dtype(amp, device):
    """
    Pick the mixed-precision dtype.
      bf16: same range as float32, so no loss scaling needed (Ampere GPUs and newer)
      fp16: older GPUs; needs a GradScaler so small gradients do not underflow to 0
      off:  plain float32
    """
    if amp == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return None
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[amp]


@torch.no_grad()
def evaluate(model, loader, device, autocast_ctx, max_batches=None):
    """Average of per-batch mean losses on held-out data, with dropout switched off."""
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with autocast_ctx():
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(model, cfg, train_ds, val_ds, tokenizer, args, tokenizer_path):
    device = resolve_device(args.device)
    amp_dtype = resolve_amp_dtype(args.amp, device)
    model.to(device)

    def autocast_ctx():
        if amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=device.type, dtype=amp_dtype)

    # float16 gradients can underflow; GradScaler multiplies the loss before backward and
    # divides the gradients afterwards. It is a no-op when disabled (bf16 / fp32).
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_dtype == torch.float16))

    # shuffle=True draws a fresh random order at the start of every epoch
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    optimizer = build_optimizer(model, cfg.lr, cfg.weight_decay, cfg.betas)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: warmup_cosine(step, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio),
    )

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "best_model.pt")
    history_path = os.path.join(args.out_dir, "loss_history.csv")
    history, best_val = [], math.inf
    prompt_ids = torch.tensor([tokenizer.encode(args.sample_prompt)], device=device)

    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise ValueError(f"only {len(train_ds)} training windows, fewer than one batch of {cfg.batch_size}")
    print(f"device={device} amp={amp_dtype} | {len(train_ds)} train windows, {len(val_ds)} val windows, "
          f"{steps_per_epoch} steps/epoch, {cfg.max_steps} steps total")

    model.train()
    accum = getattr(cfg, "grad_accum_steps", 1)
    print(f"effective batch: {cfg.batch_size} x {accum} accumulation = {cfg.batch_size * accum} sequences "
          f"({cfg.batch_size * accum * cfg.context_len:,} tokens) per optimizer step")
    step, epoch, micro, running_loss, running_count = 0, 0, 0, 0.0, 0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    while step < cfg.max_steps:
        epoch += 1
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            with autocast_ctx():
                _, loss = model(x, y)

            # Gradient accumulation: GPT-3 used batches of up to 3.2M tokens, far more than
            # fits in memory. We add up gradients from `accum` micro-batches before one
            # optimizer step; dividing the loss by `accum` makes the sum an average.
            scaler.scale(loss / accum).backward()
            running_loss += loss.item()
            running_count += 1
            micro += 1
            if micro % accum != 0:
                continue

            scaler.unscale_(optimizer)                       # so clipping sees the true gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()                                 # once per optimizer step
            step += 1

            if step % args.eval_interval == 0 or step == cfg.max_steps:
                train_loss = running_loss / running_count
                running_loss, running_count = 0.0, 0
                val_loss = evaluate(model, val_loader, device, autocast_ctx, args.eval_batches)
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                print(f"step {step:5d} | epoch {epoch:3d} | lr {lr:.2e} | train {train_loss:.4f} | "
                      f"val {val_loss:.4f} | ppl {math.exp(val_loss):7.2f} | {elapsed:6.1f}s")
                history.append({"step": step, "epoch": epoch, "lr": lr,
                                "train_loss": train_loss, "val_loss": val_loss})
                write_history(history_path, history)
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(ckpt_path, model, optimizer, cfg, step, val_loss, tokenizer_path)

            if args.sample_interval and step % args.sample_interval == 0:
                out = generate(model, prompt_ids, args.sample_tokens, cfg.context_len,
                               temperature=0.8, top_k=50)
                print("----- sample -----")
                print(tokenizer.decode(out[0].tolist()))
                print("------------------")

            if step >= cfg.max_steps:
                break

    print(f"done: best val loss {best_val:.4f} (ppl {math.exp(best_val):.2f}), "
          f"checkpoint {ckpt_path}, history {history_path}")
    return history, best_val
