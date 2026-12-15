import torch

from common.generate import filter_top_k, filter_top_p, generate
from model import GPT3
from tests.helpers import tiny_test_config


def test_top_k_keeps_k_tokens():
    logits = torch.tensor([[1.0, 5.0, 3.0, 4.0, 2.0]])
    kept = torch.isfinite(filter_top_k(logits, 2))
    assert kept.tolist() == [[False, True, False, True, False]]


def test_top_p_keeps_smallest_nucleus():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    kept = torch.isfinite(filter_top_p(probs.log(), 0.75))
    assert kept.tolist() == [[True, True, False, False]]


def test_generate_crops_to_context_and_extends():
    torch.manual_seed(0)
    cfg = tiny_test_config()
    model = GPT3(cfg)
    prompt = torch.randint(0, 97, (2, 30))
    out = generate(model, prompt, max_new_tokens=10, context_len=cfg.context_len, top_k=5)
    assert out.shape == (2, 40)                       # 40 > context_len 32: cropping worked
    greedy_a = generate(model, prompt, 5, cfg.context_len, greedy=True)
    greedy_b = generate(model, prompt, 5, cfg.context_len, greedy=True)
    assert torch.equal(greedy_a, greedy_b)
