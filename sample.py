"""
Generate text from a trained checkpoint.

    uv run python sample.py --prompt "JULIET:" --top-p 0.9
    uv run python sample.py --greedy
"""
import argparse

import torch

from common.bpe_tokenizer import ByteLevelBPETokenizer, TiktokenGPT3Tokenizer
from common.checkpoint import load_checkpoint
from common.generate import generate
from config import GPTConfig
from model import GPT3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/gpt3/best_model.pt")
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    ckpt = load_checkpoint(args.ckpt, args.device)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT3(cfg).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    if ckpt["tokenizer_path"] is None:          # trained with --tokenizer tiktoken
        tokenizer = TiktokenGPT3Tokenizer()
    else:
        tokenizer = ByteLevelBPETokenizer.load(ckpt["tokenizer_path"])

    idx = torch.tensor([tokenizer.encode(args.prompt)], device=args.device)
    out = generate(model, idx, args.max_new_tokens, cfg.context_len, greedy=args.greedy,
                   temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
