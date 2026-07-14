from torch import nn


class MLP(nn.Module):
    def __init__(self, dim_input: int, dim_output: int) -> None:
        super().__init__()
        # Keep this name stable: it is part of serialized checkpoint keys.
        self.mlp = nn.Sequential(
            nn.Linear(dim_input, dim_input * 2),
            nn.ReLU(),
            nn.LayerNorm(dim_input * 2),
            nn.Linear(dim_input * 2, dim_output),
        )

    def forward(self, x):
        return self.mlp(x)
