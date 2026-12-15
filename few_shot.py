"""
Few-shot / in-context learning demo.

Builds prompts with k solved examples of a hidden rule followed by one open query, lets the
model complete it (greedy, no gradient updates), and reports accuracy as k grows:

    uv run python download_data.py --dataset icl
    uv run python train.py --data data/icl_tasks.txt --vocab-size 300 --out-dir runs/gpt3_icl
    uv run python few_shot.py --ckpt runs/gpt3_icl/best_model.pt

With k = 0 the model cannot know which rule is meant, so it has to guess. If accuracy climbs
as k grows, the model is inferring the task from its context: in-context learning.

You can also try your own prompt with any checkpoint:
    uv run python few_shot.py --ckpt runs/gpt3/best_model.pt --prompt "ROMEO:\\n"
"""
import argparse
import random

import torch

from common.bpe_tokenizer import ByteLevelBPETokenizer, TiktokenGPT2Tokenizer
from common.checkpoint import load_checkpoint
from common.generate import generate
from common.icl_tasks import TASKS, make_prompt
from config import GPTConfig
from model import GPT3


def complete(model, tokenizer, prompt, cfg, device, max_new_tokens):
    idx = torch.tensor([tokenizer.encode(prompt)], device=device)
    out = generate(model, idx, max_new_tokens, cfg.context_len, greedy=True)
    completion = tokenizer.decode(out[0, idx.size(1):].tolist())
    return completion.split("\n")[0]          # the answer ends at the end of the line


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/gpt3_icl/best_model.pt")
    p.add_argument("--k-values", default="0,1,2,4,8")
    p.add_argument("--trials", type=int, default=50, help="prompts per (task, k)")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--prompt", default=None, help="complete a custom prompt instead")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    ckpt = load_checkpoint(args.ckpt, args.device)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT3(cfg).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    if ckpt["tokenizer_path"] is None:
        tokenizer = TiktokenGPT2Tokenizer()
    else:
        tokenizer = ByteLevelBPETokenizer.load(ckpt["tokenizer_path"])

    if args.prompt is not None:
        prompt = args.prompt.replace("\\n", "\n")
        idx = torch.tensor([tokenizer.encode(prompt)], device=args.device)
        out = generate(model, idx, 100, cfg.context_len, temperature=0.8, top_k=50)
        print(tokenizer.decode(out[0].tolist()))
        return

    rng = random.Random(args.seed)
    k_values = [int(k) for k in args.k_values.split(",")]
    tasks = args.tasks.split(",")

    # Show one full example so you can see what the model is given
    prompt, answer = make_prompt(rng, "reverse", 4)
    print("Example 4-shot prompt (task: reverse, never stated in the prompt):")
    print(prompt.replace("<|endoftext|>", ""), end="")
    print(f"   <- model completes:{complete(model, tokenizer, prompt, cfg, args.device, args.max_new_tokens)!r}"
          f"  (expected {answer!r})\n")

    print(f"Exact-match accuracy over {args.trials} prompts per cell")
    print(f"{'task':12s}" + "".join(f"{f'k={k}':>8s}" for k in k_values))
    totals = {k: 0 for k in k_values}
    for task in tasks:
        row = f"{task:12s}"
        for k in k_values:
            correct = 0
            for _ in range(args.trials):
                prompt, answer = make_prompt(rng, task, k)
                if complete(model, tokenizer, prompt, cfg, args.device, args.max_new_tokens) == answer:
                    correct += 1
            totals[k] += correct
            row += f"{correct / args.trials:8.0%}"
        print(row)
    print(f"{'average':12s}" + "".join(f"{totals[k] / (args.trials * len(tasks)):8.0%}" for k in k_values))


if __name__ == "__main__":
    main()
