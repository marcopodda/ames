"""Dataset-wide analysis and presentation helpers for notebooks."""

from html import escape
from math import isfinite

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool

from ames import settings
from ames.modules.conv import classify_logits

from ames.explain.metrics import PLAUSIBILITY_METRICS, plausibility_metrics
from notebooks.explanation import METRIC_LABELS, PALETTE, html_to_png, html_to_svg


def evaluate_dataset(model, dataset, *, batch_size=128, device="cpu", distribute_bias=False):
    """Evaluate classification and CAM plausibility with one model pass per batch.

    Localization metrics are averaged over molecule/class pairs with a non-empty
    SMARTS mask. ``mask_coverage`` shows how often a positive dataset label has
    such a reference mask; low coverage points to the annotation SMARTS before
    it points to the explainer.
    """
    model = model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    targets, predictions = [], []
    localization = [[] for _ in settings.SMARTS_NAMES]
    positive_counts = np.zeros(len(settings.SMARTS_NAMES), dtype=int)
    localized_counts = np.zeros(len(settings.SMARTS_NAMES), dtype=int)

    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            net = model.mpnet
            embeddings = net.get_node_embeddings(batch.x, batch.edge_index, batch.edge_attr)
            importances = embeddings @ net.out.weight.t()
            logits = global_add_pool(importances, batch.batch) + net.out.bias
            if distribute_bias:
                counts = torch.bincount(batch.batch)
                importances = importances + net.out.bias / counts[batch.batch, None]

            targets.append(batch.y.detach().cpu().numpy())
            predictions.append(classify_logits(logits).int().cpu().numpy())
            masks = batch.mask.detach().cpu()
            importances = importances.cpu()

            for graph_index in range(batch.num_graphs):
                start, stop = batch.ptr[graph_index : graph_index + 2].cpu().tolist()
                graph_mask = masks[start:stop]
                graph_importance = importances[start:stop]
                graph_target = batch.y[graph_index].detach().cpu().bool()
                positive_counts += graph_target.numpy()
                for class_index in range(len(settings.SMARTS_NAMES)):
                    if not graph_target[class_index] or not graph_mask[:, class_index].any():
                        continue
                    localized_counts[class_index] += 1
                    localization[class_index].append(
                        plausibility_metrics(
                            graph_mask[:, class_index], graph_importance[:, class_index]
                        )
                    )

    targets = np.concatenate(targets).astype(int)
    predictions = np.concatenate(predictions).astype(int)
    rows = []
    for index, name in enumerate(settings.SMARTS_NAMES):
        target, prediction = targets[:, index], predictions[:, index]
        scores = localization[index]
        row = {
            "class": name.replace("_", " ").title(),
            "positives": int(positive_counts[index]),
            "localized": int(localized_counts[index]),
            "mask_coverage": (
                localized_counts[index] / positive_counts[index] if positive_counts[index] else np.nan
            ),
            "classification_accuracy": accuracy_score(target, prediction),
            "classification_f1": f1_score(target, prediction, zero_division=0.0),
            "classification_precision": precision_score(target, prediction, zero_division=0.0),
            "classification_recall": recall_score(target, prediction, zero_division=0.0),
        }
        row.update(
            {metric: _nanmean([item[metric] for item in scores]) for metric in PLAUSIBILITY_METRICS}
        )
        rows.append(row)

    table = pd.DataFrame(rows)
    overview = {
        "molecules": len(dataset),
        "positive_labels": int(positive_counts.sum()),
        "localized_labels": int(localized_counts.sum()),
        "mask_coverage": float(localized_counts.sum() / positive_counts.sum()),
        "classification_f1": _nanmean(table["classification_f1"]),
        "localization_f1": _weighted_mean(table["f1"], table["localized"]),
        "localization_roc_auc": _weighted_mean(table["roc_auc"], table["localized"]),
    }
    return overview, table


def render_dataset_metrics(overview, table, *, partition="test"):
    """Return a self-contained HTML dashboard for dataset-wide metrics."""
    cards = "".join(
        f'<div class="ames-dataset-stat"><span>{escape(label)}</span><strong>{value}</strong></div>'
        for label, value in (
            ("Molecules", f'{overview["molecules"]:,}'),
            ("Coverage", _format_percent(overview["mask_coverage"])),
            ("Classification F1 · macro", _format(overview["classification_f1"])),
            ("Explanation F1", _format(overview["localization_f1"])),
            ("Explanation ROC AUC", _format(overview["localization_roc_auc"])),
        )
    )
    rows = "".join(
        f'<tr><td><i style="--class-color:{_color(index)}"></i>{escape(row["class"])}</td>'
        f'<td>{int(row["positives"])}</td><td>{int(row["localized"])}</td>'
        f'<td>{_format_percent(row["mask_coverage"])}</td>'
        f'<td>{_format(row["classification_f1"])}</td><td>{_format(row["classification_precision"])}</td>'
        f'<td>{_format(row["classification_recall"])}</td>'
        f'<td>{_format(row["classification_accuracy"])}</td><td>{_format(row["roc_auc"])}</td>'
        f'<td>{_format(row["f1"])}</td><td>{_format(row["jaccard"])}</td></tr>'
        for index, (_, row) in enumerate(table.iterrows())
    )
    return f"""
<style>
.ames-dataset {{ --ink:#18222d; --muted:#6f7c89; --line:#dfe5ea; box-sizing:border-box;
 max-width:1180px; margin:1rem auto; padding:24px; color:var(--ink);
 background:linear-gradient(145deg,#f7f9fb,#eef2f5); border:1px solid #dce3e8;
 border-radius:12px; box-shadow:0 18px 45px rgba(35,50,65,.10);
 font-family:Inter,Cantarell,"DejaVu Sans",sans-serif; }}
.ames-dataset * {{ box-sizing:border-box }}
.ames-dataset header {{ display:flex; justify-content:space-between; align-items:end; gap:20px; margin-bottom:20px }}
.ames-dataset h2 {{ margin:4px 0 0; font-size:28px; letter-spacing:-.025em }}
.ames-dataset .eyebrow {{ color:var(--muted); font-size:11px; font-weight:750; letter-spacing:.13em }}
.ames-dataset .split {{ padding:7px 11px; background:#e5ebf0; border-radius:7px; color:#53606d;
 font-size:11px; font-weight:750; letter-spacing:.06em; text-transform:uppercase }}
.ames-dataset-stats {{ display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin-bottom:16px }}
.ames-dataset-stat,.ames-dataset-card {{ background:#fff; border:1px solid var(--line); border-radius:9px;
 box-shadow:0 5px 15px rgba(43,57,72,.045) }}
.ames-dataset-stat {{ padding:16px }} .ames-dataset-stat span {{ display:block; min-height:25px; color:var(--muted);
 font-size:10px; font-weight:750; letter-spacing:.07em; text-transform:uppercase }}
.ames-dataset-stat strong {{ font-size:24px; font-variant-numeric:tabular-nums }}
.ames-dataset-card {{ padding:12px 16px 16px; overflow-x:auto }}
.ames-dataset table {{ width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums }}
.ames-dataset th {{ padding:11px 5px; color:var(--muted); border-bottom:1px solid var(--line);
 text-align:right; font-size:10px; letter-spacing:.055em; text-transform:uppercase; white-space:nowrap }}
.ames-dataset th span {{ display:block; margin-bottom:3px; color:#9aa5af; font-size:8px; letter-spacing:.08em }}
.ames-dataset th:first-child,.ames-dataset td:first-child {{ text-align:left }}
.ames-dataset td {{ padding:11px 5px; border-bottom:1px solid #edf0f3; text-align:right; white-space:nowrap }}
.ames-dataset tr:last-child td {{ border-bottom:0 }} .ames-dataset td:first-child {{ font-weight:650 }}
.ames-dataset td i {{ display:inline-block; width:8px; height:8px; margin-right:8px; border-radius:50%;
 background:var(--class-color) }}
.ames-dataset .note {{ margin:14px 4px 0; color:var(--muted); font-size:11px; line-height:1.5 }}
@media(max-width:850px) {{ .ames-dataset-stats {{ grid-template-columns:repeat(2,1fr) }} }}
@media print {{ .ames-dataset {{ max-width:none; background:white; border:0; box-shadow:none }} }}
</style>
<section class="ames-dataset">
 <header><div><span class="eyebrow">AMES · DATASET EVALUATION</span><h2>Classification &amp; explanation plausibility</h2></div>
 <span class="split">{escape(partition)} split</span></header>
 <div class="ames-dataset-stats">{cards}</div>
 <div class="ames-dataset-card"><table><thead><tr><th>Functional group</th>
 <th>Count</th><th>SMARTS match</th><th>Coverage</th>
 <th><span>Classification</span>F1</th><th><span>Classification</span>Precision</th>
 <th><span>Classification</span>Recall</th><th><span>Classification</span>Accuracy</th>
 <th><span>Explanation</span>{METRIC_LABELS['roc_auc']}</th>
 <th><span>Explanation</span>F1</th><th><span>Explanation</span>Jaccard</th>
 </tr></thead><tbody>{rows}</tbody></table></div>
 <p class="note">Summary classification F1 is macro-averaged across classes; table classification metrics are per class.
 Classification uses a sigmoid probability threshold of ≥ 0.5.
 Explanation rows average molecule-level scores within each class and include only non-empty SMARTS reference masks.
 Coverage is the percentage of ground-truth positive examples for which the class SMARTS finds at least one atom.</p>
</section>"""


def export_dataset_metrics(overview, table, output_path, *, partition="test"):
    """Export the dataset dashboard as an exact 16:9 PNG or SVG."""
    from pathlib import Path

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard = render_dataset_metrics(overview, table, partition=partition)
    slide_css = """
    <style>
    html,body{width:1600px;height:900px;overflow:hidden}
    .ames-dataset{width:1600px;height:900px;max-width:none;margin:0!important;padding:40px 48px;
      border:0;border-radius:0;box-shadow:none;background:#f4f7f9}
    .ames-dataset header{margin-bottom:22px}.ames-dataset-stats{margin-bottom:20px}
    .ames-dataset-stats{grid-template-columns:repeat(5,minmax(0,1fr))!important}
    .ames-dataset-stat{padding:19px 18px}.ames-dataset-stat span{min-height:24px}
    .ames-dataset-stat strong{font-size:27px}.ames-dataset-card{padding:12px 16px 14px;
      overflow:visible;box-shadow:none}
    .ames-dataset-stat{box-shadow:none}
    .ames-dataset th{padding:14px 5px}.ames-dataset td{padding:18px 5px}
    .ames-dataset .note{margin-top:14px}
    </style>
    """
    dashboard += slide_css
    if output_path.suffix.lower() == ".svg":
        content = html_to_svg(dashboard, page_size=(1600, 900))
    elif output_path.suffix.lower() == ".png":
        content = html_to_png(
            dashboard, window_size=(1600, 900), crop=False, scale=3
        )
    else:
        raise ValueError("dataset export path must end in .png or .svg")
    output_path.write_bytes(content)
    return output_path


def _nanmean(values):
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if values.size and not np.isnan(values).all() else np.nan


def _weighted_mean(values, weights):
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & (weights > 0)
    return float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan


def _format(value):
    return f"{value:.3f}" if isfinite(value) else "—"


def _format_percent(value):
    return f"{100 * value:.1f}%" if isfinite(value) else "—"


def _color(index):
    return "#%02X%02X%02X" % tuple(round(channel * 255) for channel in PALETTE[index])
