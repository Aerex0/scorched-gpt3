import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    Layer normalization written out by hand (same maths as nn.LayerNorm).

    For every token vector we subtract its mean and divide by its standard deviation,
    then let the network re-scale (gamma) and re-shift (beta) the result.
    """

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))   # learnable scale ("gain")
        self.beta = nn.Parameter(torch.zeros(d_model))   # learnable shift ("bias")

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        # Biased variance, as in the LayerNorm paper; eps inside the sqrt for stability
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta
