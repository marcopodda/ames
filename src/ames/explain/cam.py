import torch


def cam(model, batch, index=None, device="cpu"):
    model = model.to(device)
    batch = batch.to(device)

    with torch.no_grad():
        net = model.mpnet

        true = batch.y[0].tolist()
        pred = net.predict(batch)[0].tolist()

        out = net.get_node_embeddings(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_attr=batch.edge_attr,
        )

        imp = compute_importances(
            embeddings=out,
            W=net.out.weight.t(),
            b=net.out.bias,
        )

    results = {"smiles": batch.smiles[0], "true": true, "pred": pred, "imp": imp}
    if index is not None:
        results["index"] = index
    return results


def compute_importances(embeddings, W, b):
    num_nodes = embeddings.size(0)
    imp = embeddings @ W + (b / num_nodes)
    return imp
