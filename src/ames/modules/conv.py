import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing, GINConv, global_add_pool

from .mlp import MLP


class MixConv(MessagePassing):
    """Mixes nodes and edge features."""

    def __init__(self, in_channels, e_channels, out_channels):
        super().__init__(aggr="add")  # "Add" aggregation (Step 5).
        self.nodes_lin = nn.Linear(in_channels, out_channels)
        self.edges_lin = nn.Linear(e_channels, out_channels)
        self.lin = nn.Linear(out_channels * 2, out_channels)

        self.reset_parameters()

    def reset_parameters(self):
        self.nodes_lin.reset_parameters()
        self.edges_lin.reset_parameters()
        self.lin.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        # x has shape [N, in_channels]
        # edge_index has shape [2, E]
        x = self.nodes_lin(x)
        edge_attr = self.edges_lin(edge_attr)

        # Step 4-5: Start propagating messages.
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)

        return self.lin(F.relu(out))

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
            # convs.append(GraphConv(dim_embedding, dim_embedding))
        return nn.ModuleList(convs)

    def __init__(self, num_layers, dim_nodes, dim_edges, dim_embedding, dim_output):
        super().__init__()

        self.mix = MixConv(dim_nodes, dim_edges, dim_embedding)
        self.convs = self.set_convs(num_layers, dim_embedding)
        self.out = nn.Linear(dim_embedding, dim_output)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.get_node_embeddings(x, edge_index, edge_attr)
        x = global_add_pool(x, batch)
        return self.out(x)

    def get_node_embeddings(self, x, edge_index, edge_attr, index=None):
        x = self.mix(x, edge_index, edge_attr)

        convs = self.convs[:index] if index is not None else self.convs

        for layer in convs:
            x = layer(x, edge_index)

        return x

    def predict(self, data):
        output = self(data.x, data.edge_index, data.edge_attr, data.batch)
        predictions = torch.sigmoid(output)
        return predictions.round().int()
