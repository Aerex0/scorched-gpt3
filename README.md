# GPT-3 from scratch

A small, readable PyTorch implementation of GPT-3 ("Language Models are Few-Shot Learners",
Brown et al., 2020). Attention (dense and banded sparse), LayerNorm, the byte-level BPE and the
training loop are all written by hand, with no `nn.MultiheadAttention`, `nn.TransformerDecoder`
or `nn.LayerNorm`.

The architecture and training recipe match the paper, but the default config is scaled down
for a laptop. All eight paper sizes, up to 175B, are in `config.py` only for their parameter counts.

## What changed from GPT-2, and why

The architecture is GPT-2's (pre-LN, final LN, scaled residual init, byte-level BPE, tied
embeddings, GELU, learned positions). GPT-3 changes three things:

**1. Alternating dense and locally banded sparse attention.**
Even-numbered layers attend over the whole causal context. Odd-numbered layers only see the last
`local_window` tokens (the pattern comes from the Sparse Transformer). A banded layer has
O(seq_len · window) useful scores instead of O(seq_len²), and the dense layers in between
still carry information across the full 2048-token context.

```
dense (layer 0)        banded, window 3 (layer 1)
1 . . . . .            1 . . . . .
1 1 . . . .            1 1 . . . .
1 1 1 . . .            1 1 1 . . .
1 1 1 1 . .            . 1 1 1 . .
1 1 1 1 1 .            . . 1 1 1 .
1 1 1 1 1 1            . . . 1 1 1
```

Here the band is a mask over the full score matrix, which shows the pattern but saves no
compute. Real sparse kernels skip the masked blocks.

**2. The training recipe (Appendix B of the paper):**

| | GPT-2 (this repo's GPT-2) | GPT-3 |
|---|---|---|
| Optimizer | AdamW, betas (0.9, 0.999) | AdamW, **betas (0.9, 0.95)** |
| Weight decay | 0.01 | **0.1** (not on biases / LayerNorm) |
| Gradient clipping | 1.0 | 1.0 |
| LR schedule | warmup + cosine | warmup + cosine **down to 10%** |
| Batch | 512 sequences | **0.5M → 3.2M tokens** |

The paper's batch sizes don't fit on one GPU, so `grad_accum_steps` sums gradients over
several micro-batches before each optimizer step. The effective batch is
`batch_size × grad_accum_steps`.

**3. Scale, and in-context learning.** 175B parameters, 2048-token context, 300B training
tokens. The headline finding is that the model can do a new task from a few examples in its
prompt, with no gradient updates. `few_shot.py` demonstrates this at toy scale (see below).

## Layout

```
common/
  attention.py      causal self-attention, optional banded (local_window) mask
  icl_tasks.py      synthetic few-shot tasks (reverse, sort, shift, ...)
  bpe_tokenizer.py  byte-level BPE + optional tiktoken wrapper
  trainer.py        training loop with gradient accumulation
  ...               embeddings, FFN, LayerNorm, dataset, LR schedule, optimizer, generation
config.py           PAPER_SIZES (125M ... 175B) and TINY
model.py            GPT-3 blocks (dense / banded alternating) + analytic parameter count
train.py            train on TinyShakespeare or the synthetic task data
few_shot.py         k-shot prompts -> completions and accuracy vs k
sample.py / plot_loss.py / download_data.py
tests/
```

## Configs

| config | layers | d_model | heads | context | parameters |
|---|---|---|---|---|---|
| 125M (Small) | 12 | 768 | 12 | 2048 | 125.2M |
| 350M (Medium) | 24 | 1024 | 16 | 2048 | 355.9M |
| 760M (Large) | 24 | 1536 | 16 | 2048 | 760.3M |
| 1.3B (XL) | 24 | 2048 | 24 | 2048 | 1,315.7M |
| 2.7B | 32 | 2560 | 32 | 2048 | 2,651.6M |
| 6.7B | 32 | 4096 | 32 | 2048 | 6,658.4M |
| 13B | 40 | 5140 | 40 | 2048 | 12,952.9M |
| 175B | 96 | 12288 | 96 | 2048 | 174,604.3M |
| **TINY** (default) | 4 | 256 | 4 | 256 | 4.27M (window 64, 2× accumulation) |

The counts are computed from the config. Nothing paper-sized is ever built.

## Usage

```bash
uv sync
uv run python download_data.py                       # TinyShakespeare
uv run python train.py                               # TINY GPT-3 on Shakespeare
uv run python sample.py --prompt "JULIET:" --top-p 0.9
uv run pytest
```

### Few-shot demo

A 4M-parameter model trained on Shakespeare won't do in-context learning on real tasks. So
`download_data.py --dataset icl` generates a toy corpus locally (no download). Each episode is
a few `input -> output` examples that all follow one hidden rule (reverse, sort, uppercase,
double letters, Caesar shift, first+last letter):

```
hwzk -> kzwh
ab -> ba
qmd -> dmq
<|endoftext|>
```

The rule is never named, so predicting an output means working out the rule from the earlier
examples in the same context.

```bash
uv run python download_data.py --dataset icl
uv run python train.py --data data/icl_tasks.txt --vocab-size 300 --out-dir runs/gpt3_icl \
    --sample-prompt "abc -> cba\nxyz ->"
uv run python few_shot.py --ckpt runs/gpt3_icl/best_model.pt --k-values 0,1,2,4,8
```

`few_shot.py` prints an example k-shot prompt with the model's completion, then a table of
exact-match accuracy per task for each k. With k = 0 the model can only guess which rule is
meant. If accuracy rises with k, the model is using its context to work out the task.

## Tests

`tests/` covers:
- the band mask pattern, and that a banded layer ignores tokens outside its window
- layers alternating dense/banded
- causality and padding invariance
- paper parameter counts within 5% of Table 2.1
- the weight-decay groups and betas
- the byte-level BPE
- the synthetic tasks
- the LR schedule and generation
- overfitting one batch

## Status

Not run yet: the torch tests and the training runs. The tokenizer and synthetic-task tests pass.
