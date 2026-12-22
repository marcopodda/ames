import pytest
import torch
from lightning import Trainer
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from ames.datamodule.features import from_smiles
from ames.explain.cam import cam, compute_importances
from ames.modules.conv import MixConv, classify_logits
from ames.modules.model import (
    Model,
    build_metrics,
    complete_mp_params,
    require_matching_architecture,
)


def make_model(*, scheduler=False):
    return Model(
        mp_params={
            "num_layers": 2,
            "dim_nodes": 22,
            "dim_edges": 8,
            "dim_embedding": 16,
            "dim_output": 10,
        },
        opt_params={"lr": 1e-3},
        sched_params={"mode": "min"} if scheduler else None,
    )


def test_model_returns_one_logit_per_graph_and_label():
    batch = Batch.from_data_list([from_smiles("CCO"), from_smiles("c1ccccc1")])
    model = make_model()

    logits = model(batch)

    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_structural_dimensions_are_canonical_and_checkpoint_compatible():
    assert complete_mp_params({"num_layers": 2, "dim_embedding": 16}) == {
        "num_layers": 2,
        "dim_embedding": 16,
        "dim_nodes": 22,
        "dim_edges": 8,
        "dim_output": 10,
    }
    with pytest.raises(ValueError, match="structural model dimensions"):
        complete_mp_params({"dim_output": 9})


def test_mixconv_self_contribution_adds_the_atom_encoding():
    layer = MixConv(dim=2, self_contribution=False)
    nodes = torch.eye(2)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.empty((0, 2))

    without_self = layer(nodes, edge_index, edge_attr)
    layer.self_contribution = True
    with_self = layer(nodes, edge_index, edge_attr)

    torch.testing.assert_close(without_self[0], without_self[1])
    torch.testing.assert_close(with_self - without_self, nodes)


def test_model_loss_is_finite_and_backpropagates():
    batch = Batch.from_data_list([from_smiles("CCO"), from_smiles("c1ccccc1")])
    model = make_model()
    targets = torch.zeros((2, 10))

    loss = model.criterion(model(batch), targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_classification_metrics_are_explicitly_macro_averaged():
    metrics, ranking_metrics = build_metrics("val", 10)

    assert all(metric.average == "macro" for metric in metrics.values())
    assert all(metric.average == "macro" for metric in ranking_metrics.values())
    assert set(ranking_metrics.keys()) == {"val/ap", "val/auroc"}


def test_prediction_threshold_is_inclusive_at_half_probability():
    logits = torch.tensor([-1e-6, 0.0, 1e-6])

    assert classify_logits(logits).tolist() == [False, True, True]


def test_scheduler_monitors_validation_loss():
    configuration = make_model(scheduler=True).configure_optimizers()

    assert configuration["lr_scheduler"]["monitor"] == "val/loss"


def test_lightning_training_and_validation_contract():
    graphs = []
    for smiles, target in (("CCO", 0.0), ("CCN", 1.0)):
        graph = from_smiles(smiles)
        graph.smiles = smiles
        graph.y = torch.full((1, 10), target)
        graphs.append(graph)

    loader = DataLoader(graphs, batch_size=2)
    model = make_model(scheduler=True)
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )

    trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)

    assert {"val/f1", "val/auroc", "val/ap"} <= set(trainer.callback_metrics)
    assert all(torch.isfinite(trainer.callback_metrics[name]) for name in ("val/f1", "val/auroc", "val/ap"))


def test_node_importances_reconstruct_sum_pooled_logits():
    embeddings = torch.tensor([[1.0, 2.0], [-1.0, 3.0], [0.5, -2.0]])
    weights = torch.tensor([[2.0, -1.0], [0.5, 3.0]])
    bias = torch.tensor([0.25, -0.75])

    importances = compute_importances(embeddings, weights, bias)

    expected_logits = embeddings.sum(dim=0) @ weights.t() + bias
    torch.testing.assert_close(importances.sum(dim=0) + bias, expected_logits)
    distributed = compute_importances(embeddings, weights, bias, distribute_bias=True)
    torch.testing.assert_close(distributed.sum(dim=0), expected_logits)


def test_cam_preserves_model_state_and_returns_portable_results():
    graph = from_smiles("CCO")
    graph.y = torch.zeros((1, 10))
    batch = Batch.from_data_list([graph])
    model = make_model()
    model.train()

    expected_logits = model(batch).detach()
    results = cam(model, batch, index=7)

    assert model.training
    assert next(model.parameters()).device.type == "cpu"
    assert results["index"] == 7
    assert results["imp"].device.type == "cpu"
    torch.testing.assert_close(results["imp"].sum(dim=0) + results["bias"], expected_logits[0])
    torch.testing.assert_close(results["logits"], expected_logits[0])


def save_model_checkpoint(path, *, self_contribution):
    model = Model(
        mp_params={"num_layers": 1, "dim_embedding": 8, "self_contribution": self_contribution},
        opt_params={"lr": 1e-3},
        sched_params=None,
    )
    torch.save({"hyper_parameters": dict(model.hparams), "state_dict": model.state_dict()}, path)
    return model


def test_architecture_check_rejects_a_parameter_free_difference(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    save_model_checkpoint(checkpoint, self_contribution=True)

    require_matching_architecture(
        {"num_layers": 1, "dim_embedding": 8, "self_contribution": True}, checkpoint
    )
    with pytest.raises(ValueError, match="self_contribution"):
        require_matching_architecture({"num_layers": 1, "dim_embedding": 8, "self_contribution": False}, checkpoint)


def test_checkpoint_loading_restores_the_saved_architecture(tmp_path):
    batch = Batch.from_data_list([from_smiles("CCO"), from_smiles("c1ccccc1")])
    checkpoint = tmp_path / "model.ckpt"
    model = save_model_checkpoint(checkpoint, self_contribution=True)
    torch.save({**torch.load(checkpoint, weights_only=False), "pytorch-lightning_version": "2.6.0"}, checkpoint)

    loaded = Model.load_from_checkpoint(checkpoint, weights_only=False)

    assert loaded.mpnet.mix.self_contribution is True
    torch.testing.assert_close(loaded.eval()(batch), model.eval()(batch))


@pytest.mark.parametrize(("readout", "views"), [("last", 1), ("local", 2), ("all", 4)])
def test_readout_variants_keep_cam_an_exact_logit_decomposition(readout, views):
    model = Model(
        mp_params={"num_layers": 2, "dim_embedding": 16, "readout": readout},
        opt_params={"lr": 1e-3},
        sched_params=None,
    )
    assert model.mpnet.out.in_features == 16 * views
    graph = from_smiles("ClCc1ccccc1")
    graph.y = torch.zeros(1, 10)

    result = cam(model, Batch.from_data_list([graph]))

    assert result["imp"].shape == (8, 10)
    torch.testing.assert_close(result["imp"].sum(0) + result["bias"], result["logits"], rtol=1e-5, atol=1e-5)


def test_local_readout_carries_the_neighbour_free_atom_encoding():
    model = Model(
        mp_params={"num_layers": 2, "dim_embedding": 16, "readout": "local"},
        opt_params={"lr": 1e-3},
        sched_params=None,
    )
    graph = from_smiles("CCCl")
    net = model.mpnet
    embeddings = net.get_node_embeddings(graph.x, graph.edge_index, graph.edge_attr)
    torch.testing.assert_close(embeddings[:, :16], net.enc_node(graph.x))
    # The atom view of an atom does not change when its neighbours do.
    other = from_smiles("CCBr")
    other_embeddings = net.get_node_embeddings(other.x, other.edge_index, other.edge_attr)
    torch.testing.assert_close(other_embeddings[0, :16], embeddings[0, :16])


def test_readout_is_validated_and_checked_against_the_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="readout must be"):
        Model(mp_params={"num_layers": 1, "dim_embedding": 8, "readout": "mean"}, opt_params={"lr": 1e-3}, sched_params=None)
    checkpoint = tmp_path / "model.ckpt"
    save_model_checkpoint(checkpoint, self_contribution=True)
    require_matching_architecture({"num_layers": 1, "dim_embedding": 8}, checkpoint)
    with pytest.raises(ValueError, match="readout"):
        require_matching_architecture({"num_layers": 1, "dim_embedding": 8, "readout": "last"}, checkpoint)
