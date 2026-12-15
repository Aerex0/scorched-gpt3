import torch


def filter_top_k(logits, k):
    """Keep only the k highest-scoring tokens; everything else gets probability 0."""
    k = min(k, logits.size(-1))
    kth_best = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < kth_best, float("-inf"))


def filter_top_p(logits, p):
    """
    Nucleus sampling: keep the smallest set of tokens whose probabilities add up to >= p.
    Adapts to the model's confidence: few tokens when it is sure, many when it is not.
    """
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cum_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    # Drop a token if the tokens *before* it already reach p (so the first token is always kept)
    remove = (cum_probs - torch.softmax(sorted_logits, dim=-1)) >= p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    # Scatter back to the original vocabulary order
    return torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)


@torch.no_grad()
def generate(model, idx, max_new_tokens, context_len, greedy=False, temperature=1.0,
             top_k=None, top_p=None, eos_id=None):
    """
    Autoregressive generation: predict a token, append it, repeat.

    idx: (batch_size, seq_len) prompt token ids. Returns prompt + generated tokens.
      greedy:      always take the most likely token (deterministic, often repetitive)
      temperature: < 1 sharpens the distribution, > 1 flattens it
      top_k/top_p: restrict sampling to the most likely tokens
    """
    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        # The model only has context_len position embeddings, so crop to the last context_len tokens
        idx_cond = idx[:, -context_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :].float()          # only the prediction for the next token

        if greedy:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / max(temperature, 1e-8)
            if top_k is not None:
                logits = filter_top_k(logits, top_k)
            if top_p is not None:
                logits = filter_top_p(logits, top_p)
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and (next_id == eos_id).all():
            break
    model.train(was_training)
    return idx
