"""
Train GPT-3 on TinyShakespeare (or the synthetic few-shot task data).

    uv run python download_data.py          # once
    uv run python train.py                  # TINY config, auto device + mixed precision
    uv run python train.py --device cpu --max-steps 300
    uv run python train.py --data data/icl_tasks.txt --vocab-size 300 --out-dir runs/gpt3_icl \
        --sample-prompt "abc -> cba\nxyz ->"   # in-context learning demo data
    uv run python train.py --n-layers 8 --d-model 512 --n-heads 8 --context-len 512   # bigger, on a cloud GPU
"""
import argparse
import dataclasses
import os

import torch

from common.bpe_tokenizer import ByteLevelBPETokenizer, TiktokenGPT2Tokenizer
from common.dataset import NextTokenDataset, train_val_split
from common.trainer import train
from config import CONFIGS, PAPER_SIZES
from model import GPT3, count_parameters


def parse_args():
    p = argparse.ArgumentParser(description="Train a scaled-down GPT-3")
    p.add_argument("--config", default="tiny", choices=["tiny"],
                   help="only TINY is trainable here; PAPER is for reference (see config.py)")
    p.add_argument("--data", default="data/tinyshakespeare.txt")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps ...")
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    p.add_argument("--out-dir", default="runs/gpt3")
    p.add_argument("--tokenizer", default="bpe", choices=["bpe", "tiktoken"],
                   help="bpe = our byte-level BPE trained on the data; tiktoken = OpenAI's GPT-2 vocab (50257)")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=50)
    p.add_argument("--sample-interval", type=int, default=500)
    p.add_argument("--sample-tokens", type=int, default=100)
    p.add_argument("--sample-prompt", default="ROMEO:\n")
    # Any config field can be overridden from the command line, e.g. --n-layers 6
    for field in dataclasses.fields(CONFIGS["tiny"]):
        if field.type in (int, float, "int", "float"):
            p.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=None)
    return p.parse_args()


def main():
    args = parse_args()
    args.sample_prompt = args.sample_prompt.replace("\\n", "\n")   # allow "\n" from the shell
    torch.manual_seed(args.seed)

    cfg = dataclasses.replace(CONFIGS[args.config])
    for field in dataclasses.fields(cfg):
        value = getattr(args, field.name, None)
        if value is not None:
            setattr(cfg, field.name, value)

    # Parameter counts for the real paper model (computed, never allocated) and ours
    for name, paper_cfg in PAPER_SIZES.items():
        print(f"GPT-3 PAPER {name}: {count_parameters(paper_cfg) / 1e6:,.1f}M parameters (reference only)")

    if not os.path.exists(args.data):
        raise SystemExit(f"{args.data} not found, run `uv run python download_data.py` first")
    with open(args.data, encoding="utf-8") as f:
        text = f.read()
    train_text, val_text = train_val_split(text, val_fraction=0.1)

    tok_path = None
    if args.tokenizer == "tiktoken":
        tokenizer = TiktokenGPT2Tokenizer()
    else:
        # Train the byte-level BPE on the training split only, and cache it
        data_name = os.path.splitext(os.path.basename(args.data))[0]
        tok_path = os.path.join(os.path.dirname(args.data), f"{data_name}_bytebpe_{cfg.vocab_size}.json")
        if os.path.exists(tok_path):
            tokenizer = ByteLevelBPETokenizer.load(tok_path)
        else:
            print(f"Training byte-level BPE tokenizer ({cfg.vocab_size} tokens) ...")
            tokenizer = ByteLevelBPETokenizer().train(train_text, cfg.vocab_size)
            tokenizer.save(tok_path)
    cfg.vocab_size = tokenizer.vocab_size

    train_ids, val_ids = tokenizer.encode(train_text), tokenizer.encode(val_text)
    print(f"tokens: {len(train_ids):,} train / {len(val_ids):,} val "
          f"({len(text) / (len(train_ids) + len(val_ids)):.2f} chars per token)")
    train_ds = NextTokenDataset(train_ids, cfg.context_len, cfg.stride)
    val_ds = NextTokenDataset(val_ids, cfg.context_len, cfg.context_len)

    model = GPT3(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GPT-3 {args.config.upper()} config: {n_params / 1e6:.2f}M parameters "
          f"({cfg.n_layers} layers, d_model {cfg.d_model}, {cfg.n_heads} heads, context {cfg.context_len})")

    train(model, cfg, train_ds, val_ds, tokenizer, args, tok_path)


if __name__ == "__main__":
    main()
