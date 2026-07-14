import torch

from ames.modules.conv import classify_logits


def cam(model, batch, index=None, device=None):
    """Compute per-node class contributions for one graph without lasting state changes."""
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
            ).cpu()
    finally:
        model.to(original_device).train(was_training)

    results = {
        "smiles": batch.smiles[0],
        "true": true,
        "pred": pred,
        "imp": importances,
    }
    if index is not None:
        results["index"] = index
    return results


def compute_importances(embeddings, weights, bias):
    """Distribute a sum-pooled linear logit exactly across graph nodes."""
    num_nodes = embeddings.size(0)
    return embeddings @ weights.t() + (bias / num_nodes)
