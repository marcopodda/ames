import torch

from ames.modules.conv import classify_logits


def cam(model, batch, index=None, device=None, *, distribute_bias=False):
    """Compute per-node class evidence for one graph without lasting state changes.

    By default, the class-level output bias is returned separately instead of
    being presented as atom evidence. Set ``distribute_bias=True`` to reproduce
    the legacy, exactly summing node contributions.
    """
    if batch.num_graphs != 1:
        raise ValueError("cam expects a batch containing exactly one graph")
    original_device = next(model.parameters()).device
    target_device = original_device if device is None else torch.device(device)
    was_training = model.training
    model.to(target_device).eval()
    batch = batch.clone().to(target_device)

    try:
        with torch.no_grad():
            net = model.mpnet
            logits = model(batch)

            true = batch.y[0].cpu().tolist()
            pred = classify_logits(logits)[0].int().cpu().tolist()

            embeddings = net.get_node_embeddings(
                x=batch.x,
                edge_index=batch.edge_index,
                edge_attr=batch.edge_attr,
            )

            importances = compute_importances(
                embeddings=embeddings,
                weights=net.out.weight,
                bias=net.out.bias,
                distribute_bias=distribute_bias,
            ).cpu()
            bias = net.out.bias.detach().cpu()
    finally:
        model.to(original_device).train(was_training)

    results = {
        "smiles": batch.smiles[0],
        "true": true,
        "pred": pred,
        "imp": importances,
        "bias": bias,
        "logits": logits[0].detach().cpu(),
    }
    if index is not None:
        results["index"] = index
    return results


def compute_importances(embeddings, weights, bias, *, distribute_bias=False):
    """Compute atom evidence, optionally distributing output bias over atoms."""
    importances = embeddings @ weights.t()
    if distribute_bias:
        importances = importances + bias / embeddings.size(0)
    return importances
