"""Post-hoc node attributions for one graph: IG, GradientSHAP, DeepLift, saliency, occlusion.

These are the gradient and perturbation methods the SMILES-model benchmark
applies to its token embeddings, transferred to the GNN's input node features
with the same settings (zero baselines, 50 IG steps, 50 SHAP samples, absolute
saliency, per-unit zero occlusion, a fixed seed before every molecule/class
pair). Each attribution is summed over the node-feature axis so
every method yields one score per atom and class, like CAM.

Edge features and the graph structure are held fixed: only node features are
attributed. Occlusion zeroes one atom's feature vector and records the drop in
the class logit, so it measures the atom's input features, not the removal of
the atom from the graph.
"""

from collections.abc import Sequence

import numpy as np
import torch
from captum.attr import DeepLift, GradientShap, IntegratedGradients, Saliency
from torch import nn

METHODS = ("ig", "shap", "deeplift", "saliency", "occlusion")


class NodeFeatureForward(nn.Module):
    """Class logits of one fixed graph as a function of its node features.

    Captum treats the first input axis as the batch, so the input has shape
    ``[copies, num_nodes, num_features]``. The copies are evaluated as disjoint
    graphs in one PyG batch, which lets IG and SHAP evaluate all their
    interpolation points or samples in a single forward pass.
    """

    def __init__(self, mpnet: nn.Module, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        super().__init__()
        self.mpnet = mpnet
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_attr", edge_attr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        copies, num_nodes, num_features = x.shape
        num_edges = self.edge_index.size(1)
        shift = (torch.arange(copies, device=x.device) * num_nodes).repeat_interleave(num_edges)
        edge_index = self.edge_index.repeat(1, copies) + shift
        edge_attr = self.edge_attr.repeat(copies, 1)
        batch = torch.arange(copies, device=x.device).repeat_interleave(num_nodes)
        return self.mpnet(x.reshape(copies * num_nodes, num_features), edge_index, edge_attr, batch)


@torch.no_grad()
def occlusion(forward: NodeFeatureForward, x: torch.Tensor) -> torch.Tensor:
    """Return ``[num_nodes, num_classes]`` logit drops when each atom's features are zeroed."""
    num_nodes = x.size(1)
    base = forward(x)[0]
    perturbed = x.repeat(num_nodes, 1, 1)
    index = torch.arange(num_nodes, device=x.device)
    perturbed[index, index, :] = 0.0
    return base.unsqueeze(0) - forward(perturbed)


def attribute_graph(
    mpnet: nn.Module,
    graph,
    classes: Sequence[int],
    *,
    methods: Sequence[str] = METHODS,
    n_steps: int = 50,
    n_samples: int = 50,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Attribute the logits of ``classes`` for one graph to its atoms.

    Returns a mapping from method name to an array ``[num_nodes, len(classes)]``.
    The seed is reset to ``seed + j`` before the ``j``-th class, matching the
    per-pair seeding of the SMILES benchmark when the caller passes a running
    pair counter as ``seed``.
    """

    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {METHODS}")
    was_training = mpnet.training
    mpnet.eval()
    try:
        forward = NodeFeatureForward(mpnet, graph.edge_index, graph.edge_attr)
        x = graph.x.unsqueeze(0).float()
        baseline = torch.zeros_like(x)
        explainers = {
            "ig": IntegratedGradients(forward),
            "shap": GradientShap(forward),
            "deeplift": DeepLift(forward),
            "saliency": Saliency(forward),
        }
        occluded = occlusion(forward, x) if "occlusion" in methods else None

        result = {method: np.empty((x.size(1), len(classes))) for method in methods}
        for j, c in enumerate(classes):
            # Captum's GradientShap draws its interpolation points with NumPy, so seed both.
            torch.manual_seed(seed + j)
            np.random.seed(seed + j)
            for method in methods:
                if method == "occlusion":
                    scores = occluded[:, c]
                elif method == "ig":
                    scores = explainers["ig"].attribute(x, baselines=baseline, target=c, n_steps=n_steps)
                elif method == "shap":
                    scores = explainers["shap"].attribute(x, baselines=baseline, target=c, n_samples=n_samples)
                elif method == "deeplift":
                    scores = explainers["deeplift"].attribute(x, baselines=baseline, target=c)
                else:
                    scores = explainers["saliency"].attribute(x, target=c, abs=True)
                if method != "occlusion":
                    scores = scores.squeeze(0).sum(-1)
                result[method][:, j] = scores.detach().cpu().numpy()
    finally:
        mpnet.train(was_training)
    return result
