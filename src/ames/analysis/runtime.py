from torch_geometric.data import Batch


def batch_graph(dataset, index: int = 0) -> Batch:
    """Wrap one dataset graph in a PyG batch for qualitative analysis."""
    return Batch.from_data_list([dataset[index]])
