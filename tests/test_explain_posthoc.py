import numpy as np
import pytest
import torch

from ames.datamodule.features import from_smiles
from ames.explain.posthoc import METHODS, NodeFeatureForward, attribute_graph, occlusion
from ames.modules.conv import MPNetwork


def tiny_network():
    torch.manual_seed(0)
    return MPNetwork(num_layers=2, dim_nodes=22, dim_edges=8, dim_embedding=16, dim_output=10, self_contribution=True)


def tiny_graph():
    return from_smiles("CC(=O)Oc1ccccc1")


def test_forward_copies_match_single_graph():
    network, graph = tiny_network().eval(), tiny_graph()
    forward = NodeFeatureForward(network, graph.edge_index, graph.edge_attr)
    batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    single = network(graph.x, graph.edge_index, graph.edge_attr, batch)
    copies = forward(graph.x.unsqueeze(0).repeat(3, 1, 1))
    assert torch.allclose(copies, single.repeat(3, 1), atol=1e-5)


def test_attributions_have_one_score_per_atom_and_class():
    network, graph = tiny_network(), tiny_graph()
    network.train()
    result = attribute_graph(network, graph, [1, 4], n_steps=8, n_samples=4)
    assert set(result) == set(METHODS)
    for scores in result.values():
        assert scores.shape == (graph.num_nodes, 2)
        assert np.isfinite(scores).all()
    assert (result["saliency"] >= 0).all()
    assert network.training


def test_integrated_gradients_is_complete():
    network, graph = tiny_network().eval(), tiny_graph()
    forward = NodeFeatureForward(network, graph.edge_index, graph.edge_attr)
    with torch.no_grad():
        gap = forward(graph.x.unsqueeze(0))[0] - forward(torch.zeros_like(graph.x).unsqueeze(0))[0]
    result = attribute_graph(network, graph, [2], methods=("ig",), n_steps=200)
    assert result["ig"][:, 0].sum() == pytest.approx(gap[2].item(), rel=0.02, abs=1e-3)


def test_occlusion_is_the_logit_drop_of_zeroing_one_atom():
    network, graph = tiny_network().eval(), tiny_graph()
    forward = NodeFeatureForward(network, graph.edge_index, graph.edge_attr)
    x = graph.x.unsqueeze(0)
    drops = occlusion(forward, x)
    perturbed = x.clone()
    perturbed[0, 3] = 0.0
    with torch.no_grad():
        expected = forward(x)[0] - forward(perturbed)[0]
    assert torch.allclose(drops[3], expected, atol=1e-5)


def test_seeded_shap_is_reproducible_and_unknown_methods_raise():
    network, graph = tiny_network(), tiny_graph()
    first = attribute_graph(network, graph, [0], methods=("shap",), n_samples=4, seed=7)
    second = attribute_graph(network, graph, [0], methods=("shap",), n_samples=4, seed=7)
    np.testing.assert_array_equal(first["shap"], second["shap"])
    with pytest.raises(ValueError, match="unknown"):
        attribute_graph(network, graph, [0], methods=("gnnexplainer",))


def test_posthoc_methods_run_on_a_multi_layer_readout():
    net = MPNetwork(num_layers=2, dim_nodes=22, dim_edges=8, dim_embedding=16, dim_output=10, readout="all").eval()
    values = attribute_graph(net, from_smiles("CCCl"), [0], methods=("ig", "occlusion"), n_steps=8)
    assert all(np.isfinite(v).all() for v in values.values())
