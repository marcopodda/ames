import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINConv, MessagePassing, global_add_pool

from .mlp import MLP

# Per-atom views pooled into the head: every view (the paper model: atom
# encoding, MixConv output and each GIN output); the atom encoding plus the last
# layer; or the last layer alone. "local" and "last" are the ablation ladder.
READOUTS = ("last", "local", "all")


def classify_logits(logits: torch.Tensor) -> torch.Tensor:
    """Apply the project's inclusive 0.5 sigmoid threshold in logit space."""
    return logits >= 0


class MixConv(MessagePassing):
    """Mixes linearly encoded atom and bond features in the first message-passing step.

    Messages concatenate the neighbour's encoding with the bond encoding, are
    summed, and pass through ReLU and one linear layer. ``self_contribution``
    adds the atom's own encoding as a parameter-free residual; without it an
    atom's own features never enter its output.
    """

    def __init__(self, dim: int, self_contribution: bool = True):
        super().__init__(aggr="add")
        self.self_contribution = self_contribution
        self.lin = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)  # ty: ignore
        out = self.lin(F.relu(out))
        return out + x if self.self_contribution else out

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:  # ty: ignore
        return torch.cat([x_j, edge_attr], dim=1)


class MPNetwork(nn.Module):
    """Message-passing network with sum pooling and a linear head.

    Atoms and bonds are encoded linearly, ``a_i = W_a x_i`` and
    ``e_ij = W_e b_ij`` (no neighbours), then MixConv and the GIN layers run on
    the encodings. The readout pools, per atom, the views selected by
    ``readout``:

    * ``"all"`` (the paper model): ``logit_c = sum_i [a_i ; h_i^mix ; h_i^1 ; ... ; h_i^L] W_c + b_c``
    * ``"local"``: ``logit_c = sum_i [a_i ; h_i^L] W_c + b_c``
    * ``"last"``: ``logit_c = sum_i h_i^L W_c + b_c``

    Pooling is a sum and the head is linear, so CAM stays an exact per-atom
    decomposition of the logits for every readout.
    """

    def __init__(
        self,
        num_layers: int,
        dim_nodes: int,
        dim_edges: int,
        dim_embedding: int,
        dim_output: int,
        self_contribution: bool = True,
        readout: str = "all",
    ) -> None:
        super().__init__()
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
        self.readout = readout
        self.enc_node = nn.Linear(dim_nodes, dim_embedding)
        self.enc_edge = nn.Linear(dim_edges, dim_embedding)
        self.mix = MixConv(dim_embedding, self_contribution=self_contribution)
        self.convs = nn.ModuleList(
            GINConv(MLP(dim_embedding, dim_embedding), train_eps=True) for _ in range(num_layers)
        )
        views = {"last": 1, "local": 2, "all": 2 + num_layers}[readout]
        self.out = nn.Linear(dim_embedding * views, dim_output)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.get_node_embeddings(x, edge_index, edge_attr)
        x = global_add_pool(x, batch)
        return self.out(x)

    def get_node_embeddings(self, x, edge_index, edge_attr, num_layers: int | None = None):
        """Return the per-atom representation that is sum-pooled into the head.

        ``num_layers`` truncates the GIN stack and returns that layer alone,
        without the readout's other views.
        """
        atoms = self.enc_node(x)
        h = self.mix(atoms, edge_index, self.enc_edge(edge_attr))
        views = [atoms, h]
        convs = self.convs[:num_layers] if num_layers is not None else self.convs
        for layer in convs:  # ty: ignore
            h = layer(h, edge_index)
            views.append(h)
        if num_layers is not None or self.readout == "last":
            return h
        if self.readout == "local":
            return torch.cat([atoms, h], dim=1)
        return torch.cat(views, dim=1)
