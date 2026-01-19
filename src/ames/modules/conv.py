import torch
from torch import nn
from torch_geometric.nn import MessagePassing, GINConv, global_max_pool

from .mlp import MLP


class MixConv(MessagePassing):
    """Mixes nodes and edge features."""

    def __init__(self, in_channels, e_channels, out_channels):
        super().__init__(aggr="add")  # "Add" aggregation (Step 5).
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.empty(out_channels + e_channels))

        self.reset_parameters()

    def reset_parameters(self):
        self.lin.reset_parameters()
        self.bias.data.zero_()

    def forward(self, x, edge_index, edge_attr):
        # x has shape [N, in_channels]
        # edge_index has shape [2, E]

        # Step 2: Linearly transform node feature matrix.
        x = self.lin(x)

        # Step 4-5: Start propagating messages.
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)

        # Step 6: Apply a final bias vector.
        out = out + self.bias

        return out

    def message(self, x_j, edge_attr):
        # x_j has shape [E, out_channels]
        return torch.cat([x_j, edge_attr], dim=1)


class MPNetwork(nn.Module):
    @staticmethod
    def set_convs(num_layers, dim_embedding):
        convs = []
        for _ in range(num_layers):
            mlp = MLP(dim_input=dim_embedding, dim_output=dim_embedding)
            convs.append(GINConv(nn=mlp, train_eps=True))
        return nn.ModuleList(convs)

    def __init__(self, num_layers, dim_nodes, dim_edges, dim_embedding, dim_output):
        super().__init__()

        self.mix = MixConv(dim_nodes, dim_edges, dim_embedding)
        self.convs = self.set_convs(num_layers, dim_embedding + dim_edges)
        self.out = nn.Linear(dim_embedding + dim_edges, dim_output)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.mix(x, edge_index, edge_attr)

        for layer in self.convs:
            x = layer(x, edge_index)

        x = global_max_pool(x, batch)

        return self.out(x)
