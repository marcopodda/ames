import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINConv, MessagePassing, global_add_pool

from .mlp import MLP


def classify_logits(logits: torch.Tensor) -> torch.Tensor:
    """Apply the project's inclusive 0.5 sigmoid threshold in logit space."""
    return logits >= 0


class MixConv(MessagePassing):
    """Mixes node and edge features in the first message-passing step.

    Without ``self_contribution`` an atom's own features never enter its
    output: each node is the transformed sum of its neighbours' projected
    features and bond features. Atom-level evidence can then sit on a
    neighbour of the atom that carries the information (for example the carbon
    next to a terminal halogen). ``self_contribution=True`` adds the node's own
    projected features as a parameter-free residual.
    """

    def __init__(
        self,
        in_channels: int,
        edge_channels: int,
        out_channels: int,
        self_contribution: bool = False,
    ):
        super().__init__(aggr="add")
        self.self_contribution = self_contribution
        self.nodes_lin = nn.Linear(in_channels, out_channels)
        self.edges_lin = nn.Linear(edge_channels, out_channels)
        self.lin = nn.Linear(out_channels * 2, out_channels)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.nodes_lin.reset_parameters()
        self.edges_lin.reset_parameters()
        self.lin.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        x = self.nodes_lin(x)
        edge_attr = self.edges_lin(edge_attr)

        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)  # ty: ignore

        out = self.lin(F.relu(out))
        return out + x if self.self_contribution else out

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:  # ty: ignore
        return torch.cat([x_j, edge_attr], dim=1)


class MPNetwork(nn.Module):
    def __init__(
        self,
        num_layers: int,
        dim_nodes: int,
        dim_edges: int,
        dim_embedding: int,
        dim_output: int,
        self_contribution: bool = False,
    ) -> None:
        super().__init__()

        self.mix = MixConv(
            dim_nodes,
            dim_edges,
            dim_embedding,
            self_contribution=self_contribution,
        )
        self.convs = nn.ModuleList(
            GINConv(MLP(dim_embedding, dim_embedding), train_eps=True) for _ in range(num_layers)
        )
        self.out = nn.Linear(dim_embedding, dim_output)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.get_node_embeddings(x, edge_index, edge_attr)
        x = global_add_pool(x, batch)
        return self.out(x)

    def get_node_embeddings(self, x, edge_index, edge_attr, num_layers: int | None = None):
        x = self.mix(x, edge_index, edge_attr)
        convs = self.convs[:num_layers] if num_layers is not None else self.convs
        for layer in convs:  # ty: ignore
            x = layer(x, edge_index)

        return x
