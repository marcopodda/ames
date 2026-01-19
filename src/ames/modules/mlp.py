from torch import nn


class MLP(nn.Module):
    def __init__(self, dim_input, dim_output):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim_input, dim_input * 2),
            nn.ReLU(),
            nn.LayerNorm(dim_input * 2),
            nn.Linear(dim_input * 2, dim_output),
        )

    def forward(self, x):
        return self.mlp(x)
