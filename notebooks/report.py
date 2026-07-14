"""Markdown reporting helpers for molecule explanation notebooks."""

from pathlib import Path

import numpy as np
from rdkit import Chem

from ames import settings
from ames.explain.metrics import plausibility_metrics, top_k_mask


def save_explanation_report(results, ground_truth, metrics, output_path, *, image_path=None):
    """Save a deterministic Markdown report for one molecular explanation."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = build_explanation_report(
        results,
        ground_truth,
        metrics,
        image_path=_relative_image_path(output_path, image_path),
    )
    output_path.write_text(report, encoding="utf-8")
    return output_path


def build_explanation_report(results, ground_truth, metrics, *, image_path=None):
    """Build an evidence-based explanation report without model-generated prose."""
    masks = _numpy(ground_truth).astype(int)
    importances = _numpy(results["imp"])
    mol = Chem.MolFromSmiles(results["smiles"])
    atom_names = [f"{atom.GetSymbol()}{atom.GetIdx()}" for atom in mol.GetAtoms()]
    active = [index for index in range(masks.shape[1]) if masks[:, index].any()]

    title = f"Molecule {results['index']}" if "index" in results else "Molecular explanation"
    lines = [f"# CAM explanation report — {title}", ""]
    if image_path is not None:
        lines.extend([f"![CAM explanation dashboard]({image_path})", ""])

    lines.extend(
        [
            "## Summary",
            "",
            f"- **SMILES:** `{results['smiles']}`",
            f"- **Ground-truth labels:** {_label_names(results['true'])}",
            f"- **Predicted labels:** {_label_names(results['pred'])}",
            f"- **Localized classes:** {', '.join(settings.SMARTS_NAMES[index] for index in active) or 'none'}",
            "",
            "## Aggregate plausibility",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
    )
    lines.extend(f"| {name.replace('_', ' ').title()} | {_format(value)} |" for name, value in metrics.items())
    lines.extend(
        [
            "",
            "## Per-class localization",
            "",
            "| Class | Ground-truth atoms | Top-k atoms | ROC AUC | AP | F1 | Jaccard |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )

    findings = []
    for index in active:
        mask = masks[:, index]
        scores = importances[:, index]
        class_metrics = plausibility_metrics(mask, scores)
        ground_atoms = np.flatnonzero(mask)
        selected_atoms = np.flatnonzero(top_k_mask(scores, int(mask.sum())))
        lines.append(
            "| "
            + " | ".join(
                [
                    settings.SMARTS_NAMES[index].replace("_", " "),
                    _atoms(atom_names, ground_atoms),
                    _atoms(atom_names, selected_atoms),
                    _format(class_metrics["roc_auc"]),
                    _format(class_metrics["average_precision"]),
                    _format(class_metrics["f1"]),
                    _format(class_metrics["jaccard"]),
                ]
            )
            + " |"
        )
        if class_metrics["roc_auc"] >= 0.75 and class_metrics["f1"] < 0.5:
            finding = (
                f"**{settings.SMARTS_NAMES[index].replace('_', ' ').title()}: ranking–overlap "
                f"discrepancy.** ROC AUC is {_format(class_metrics['roc_auc'])}, but the exact "
                f"top-{int(mask.sum())} F1 is {_format(class_metrics['f1'])}. Ground truth: "
                f"{_atoms(atom_names, ground_atoms)}; selected: {_atoms(atom_names, selected_atoms)}."
            )
            if _all_adjacent(mol, selected_atoms, ground_atoms):
                finding += (
                    " **Probable cause: an incomplete SMARTS-derived mask.** Every selected atom "
                    "neighbors a ground-truth atom, so the explanation remains on the annotated "
                    "functional group while highlighting atoms omitted by the query. Inspect whether "
                    "recursive SMARTS atoms constrain the match without being returned as mask atoms."
                )
            findings.append(finding)

    for index, target in enumerate(results["true"]):
        if bool(target) and not masks[:, index].any():
            findings.append(
                f"**{settings.SMARTS_NAMES[index].replace('_', ' ').title()}: label–mask inconsistency.** "
                "The dataset label is positive, but its SMARTS-derived atom mask is empty; the class "
                "is therefore excluded from localization metrics. **Probable cause: the SMARTS does "
                "not cover this valid labeled form** (for example, it may require explicit atoms where "
                "RDKit stores implicit hydrogens). This is an annotation-query failure, not evidence "
                "that the class label or model prediction is wrong."
            )

    lines.extend(["", "## Diagnostic findings", ""])
    lines.extend(f"- {finding}" for finding in findings)
    if not findings:
        lines.append("- No rule-based annotation or ranking/overlap discrepancy was detected.")
    lines.extend(
        [
            "",
            "## Metric interpretation",
            "",
            "- Ranking metrics use the continuous CAM scores; hard overlap metrics use exactly as many top-ranked atoms as the ground-truth mask contains.",
            "- Labels with empty ground-truth masks are excluded from every macro plausibility metric.",
            "- The visualization shows positive CAM support only and normalizes opacity once over the molecule’s full atom-by-class matrix.",
            "- When a high-ranking/low-overlap finding selects atoms adjacent to the reference mask, interpret the low F1/Jaccard as probable SMARTS boundary error before treating it as explanation failure.",
            "- When a positive dataset label has an empty mask, localization metrics cannot assess that class; audit the SMARTS coverage rather than the classifier label.",
            "- Findings are deterministic diagnostics, not final chemical adjudications; confirm proposed SMARTS corrections with representative molecules and regression tests.",
            "",
        ]
    )
    return "\n".join(lines)


def _numpy(values):
    if hasattr(values, "detach"):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def _label_names(values):
    names = [name.replace("_", " ") for name, value in zip(settings.SMARTS_NAMES, values) if bool(value)]
    return ", ".join(names) or "none"


def _atoms(names, indices):
    return ", ".join(names[index] for index in indices) or "none"


def _format(value):
    return "—" if not np.isfinite(value) else f"{value:.3f}"


def _all_adjacent(mol, selected, ground_truth):
    ground_truth = set(ground_truth)
    return bool(selected.size) and all(
        any(neighbor.GetIdx() in ground_truth for neighbor in mol.GetAtomWithIdx(int(index)).GetNeighbors())
        for index in selected
    )


def _relative_image_path(report_path, image_path):
    if image_path is None:
        return None
    try:
        return Path(image_path).resolve().relative_to(report_path.parent.resolve()).as_posix()
    except ValueError:
        return Path(image_path).resolve().as_posix()
