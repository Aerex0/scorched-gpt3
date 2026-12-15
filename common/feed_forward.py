import torch.nn as nn


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network: Linear -> GELU -> Linear.

    The original Transformer used ReLU; GPT-1 switched to GELU, a smooth version of
    ReLU that weights each input by how likely it is to be "on" under a Gaussian.
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)    # expand (usually 4 * d_model)
        # GPT used the tanh approximation of GELU
        self.gelu = nn.GELU(approximate="tanh")
        self.linear2 = nn.Linear(d_ff, d_model)    # project back to d_model
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = self.gelu(x)
        x = self.linear2(x)
        return self.dropout(x)
