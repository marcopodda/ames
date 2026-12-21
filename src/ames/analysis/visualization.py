"""Presentation and export helpers for molecular explanations."""

import shutil
import subprocess
import tempfile
from html import escape
from io import BytesIO
from math import isfinite
from pathlib import Path

import datamol as dm
import torch
from PIL import Image, ImageChops
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

from ames import settings

PALETTE = {
    0: (0.1215686275, 0.4666666667, 0.7058823529),
    1: (1.0000000000, 0.4980392157, 0.0549019608),
    2: (0.1725490196, 0.6274509804, 0.1725490196),
    3: (0.8392156863, 0.1529411765, 0.1568627451),
    4: (0.5803921569, 0.4039215686, 0.7411764706),
    5: (0.5490196078, 0.3372549020, 0.2941176471),
    6: (0.8901960784, 0.4666666667, 0.7607843137),
    7: (0.4980392157, 0.4980392157, 0.4980392157),
    8: (0.7372549020, 0.7411764706, 0.1333333333),
    9: (0.0901960784, 0.7450980392, 0.8117647059),
}

METRIC_LABELS = {
    "roc_auc": "ROC AUC",
    "average_precision": "Average precision",
    "accuracy": "Accuracy",
    "f1": "F1",
    "precision": "Precision",
    "recall": "Recall",
    "jaccard": "Jaccard",
    "sparsity": "Sparsity",
}


def highlight_atoms(mol, importances, *, encode_magnitude=True):
    """Draw per-class values as segmented atom rings.

    CAM contributions use opacity to encode positive magnitude. Binary SMARTS
    references use fully opaque rings so they read as membership rather than a
    second attribution score.
    """
    values = torch.as_tensor(importances).detach().cpu().clamp_min(0)
    if encode_magnitude:
        values = values / values.max().clamp_min(1e-8)
    atom_colors = {}
    atom_radii = {}
    for atom, row in enumerate(values):
        colors = [
            (*PALETTE[label], 0.4 + 0.6 * value.item() if encode_magnitude else 1.0)
            for label, value in enumerate(row)
            if value > 0
        ]
        if colors:
            atom_colors[atom] = colors
            atom_radii[atom] = 0.4

    drawer = Draw.MolDraw2DSVG(700, 440)
    options = drawer.drawOptions()
    options.useBWAtomPalette()
    options.fillHighlights = False
    options.atomHighlightsAreCircles = True
    options.multiColourHighlightStyle = rdMolDraw2D.MultiColourHighlightStyle.CircleAndLine
    options.bondLineWidth = 1.8
    options.baseFontSize = 0.65
    options.padding = 0.08
    drawer.DrawMoleculeWithHighlights(mol, "", atom_colors, {}, atom_radii, {})
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg[svg.index("<svg") :]


def render_explanation(results, metrics=None, ground_truth=None):
    """Return a self-contained HTML dashboard for a CAM explanation.

    Display the returned string with ``IPython.display.HTML``. Use
    :func:`export_explanation` when a shareable PNG is needed.
    """
    mol = dm.to_mol(results["smiles"])
    svg = highlight_atoms(mol, results["imp"])
    reference = None
    if ground_truth is not None:
        reference_values = torch.as_tensor(ground_truth).detach().cpu()
        reference = highlight_atoms(mol, reference_values, encode_magnitude=False)
    index = (
        f'<span class="ames-index">INDEX&nbsp;&nbsp;{escape(str(results["index"]))}</span>'
        if "index" in results
        else ""
    )
    legend = "".join(
        f'<li><i style="--class-color:{_color(index)}"></i>{escape(name.replace("_", " "))}</li>'
        for index, name in enumerate(settings.SMARTS_NAMES)
    )
    metric_rows = (
        "".join(
            f'<div class="ames-metric"><span>{label}</span><strong>{_format_metric(metrics[name])}</strong></div>'
            for name, label in METRIC_LABELS.items()
        )
        if metrics is not None
        else '<p class="ames-empty">No ground-truth metrics</p>'
    )

    method = escape(results.get("method", "CAM explanation").upper())
    note = escape(
        results.get("note", "Positive CAM contribution · Opacity represents magnitude")
    )
    dashboard = f"""
<style>
.ames-dashboard {{
  --ink:#18222d; --muted:#6f7c89; --line:#dfe5ea; --paper:#fff;
  box-sizing:border-box; width:min(800px,100%); aspect-ratio:8/9; margin:1rem auto; padding:24px;
  color:var(--ink); background:linear-gradient(145deg,#f7f9fb,#eef2f5);
  border:1px solid #dce3e8; border-radius:12px;
  box-shadow:0 18px 45px rgba(35,50,65,.10);
  font-family:Inter,Cantarell,"DejaVu Sans",sans-serif;
}}
.ames-dashboard * {{ box-sizing:border-box; }}
.ames-header {{ display:grid; grid-template-columns:1fr auto; align-items:center; gap:8px 16px; }}
.ames-eyebrow {{ color:var(--muted); font-size:13px; font-weight:700; letter-spacing:.13em; }}
.ames-smiles {{
  grid-column:1/-1; grid-row:2; margin:0; text-align:center; overflow-wrap:anywhere; color:#111a23;
  font:600 19px/1.4 "DejaVu Sans Mono",monospace;
}}
.ames-index {{
  justify-self:end; width:max-content; white-space:nowrap;
  padding:7px 11px; color:#53606d; background:#e5ebf0; border-radius:999px;
  font-size:12px; font-weight:750; letter-spacing:.05em;
}}
.ames-panel-labels {{ min-height:32px; margin:10px 0 0; text-align:center; }}
.ames-chip-list {{ display:flex; flex-wrap:wrap; justify-content:center; gap:7px; align-items:center; }}
.ames-chip {{
  padding:3px 8px; border:1px solid currentColor; border-radius:999px;
  background:rgba(255,255,255,.72); font-size:13px; font-weight:650;
}}
.ames-main {{ display:grid; grid-template-columns:1fr; gap:16px; }}
.ames-side {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
.ames-card {{
  min-width:0; padding:20px; background:var(--paper); border:1px solid var(--line);
  border-radius:9px; box-shadow:0 5px 15px rgba(43,57,72,.045);
}}
.ames-card h3 {{ margin:0 0 17px; font-size:18px; font-weight:700; }}
.ames-molecule-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
.ames-molecule-panel {{ min-width:0; display:grid; grid-template-rows:auto 1fr auto; }}
.ames-panel-title {{
  margin:0; text-align:center; color:#53606d; font-size:12px; font-weight:750;
  letter-spacing:.065em; text-transform:uppercase;
}}
.ames-molecule {{ display:grid; place-items:center; height:255px; }}
.ames-molecule svg {{ width:100%; height:auto; max-height:245px; }}
.ames-reference-status {{
  min-height:17px; margin:0; text-align:center; color:var(--muted); font-size:11px;
}}
.ames-legend {{ list-style:none; margin:0; padding:0; display:grid; grid-template-columns:1fr 1fr; gap:11px 18px; }}
.ames-legend li {{ display:flex; align-items:center; gap:9px; color:#35414d; font-size:15px; }}
.ames-legend i {{ width:10px; height:10px; flex:none; border-radius:50%; background:var(--class-color); }}
.ames-metrics {{ display:grid; }}
.ames-metric {{
  display:flex; justify-content:space-between; align-items:baseline; gap:16px;
  padding:4px 0; border-bottom:1px solid #edf0f3;
}}
.ames-metric:last-child {{ border-bottom:0; }}
.ames-metric span {{
  color:var(--muted); font-size:12px; font-weight:700; letter-spacing:.045em; text-transform:uppercase;
}}
.ames-metric strong {{ font-size:17px; font-variant-numeric:tabular-nums; }}
.ames-empty {{ margin-top:35%; text-align:center; color:var(--muted); font-size:12px; }}
.ames-note {{ margin:16px 0 0; text-align:center; color:var(--muted); font-size:12px; }}
@media (max-width:850px) {{
  .ames-dashboard {{ aspect-ratio:8/9; }}
}}
@media (max-width:560px) {{
  .ames-legend {{ grid-template-columns:1fr; }}
  .ames-molecule-grid {{ grid-template-columns:1fr; }}
  .ames-molecule {{ height:210px; }}
}}
@media print {{
  .ames-dashboard {{ max-width:none; padding:10px; background:white; border:0; box-shadow:none; }}
  .ames-card {{ box-shadow:none; break-inside:avoid; }}
}}
</style>
<section class="ames-dashboard">
  <header class="ames-header">
    <span class="ames-eyebrow">{method}</span>
    <h2 class="ames-smiles">{escape(results["smiles"])}</h2>
    {index}
  </header>
  <div class="ames-main">
    <article class="ames-card">
      {_molecule_panels(svg, reference, ground_truth, results["true"], results["pred"])}
    </article>
    <div class="ames-side">
      <aside class="ames-card"><h3>Functional groups</h3><ul class="ames-legend">{legend}</ul></aside>
      <aside class="ames-card"><h3>Plausibility</h3><div class="ames-metrics">{metric_rows}</div></aside>
    </div>
  </div>
  <p class="ames-note">{note}</p>
</section>
"""
    return dashboard


def export_explanation(results, metrics, output_path, *, ground_truth=None):
    """Render an explanation dashboard to an exact 8:9 PNG or SVG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard = render_explanation(results, metrics, ground_truth)
    slide_css = """
    <style>
    html,body{width:800px;height:900px;overflow:hidden}
    .ames-dashboard{width:800px;height:900px;max-width:none;margin:0!important;padding:18px;
      border:0;border-radius:0;box-shadow:none}
    .ames-molecule{height:255px}.ames-molecule svg{max-height:245px}
    .ames-card{padding:14px}.ames-note{margin-top:6px}
    </style>
    """
    dashboard += slide_css
    if output_path.suffix.lower() == ".svg":
        content = html_to_svg(dashboard, page_size=(800, 900))
    elif output_path.suffix.lower() == ".png":
        content = html_to_png(dashboard, window_size=(800, 900), crop=False, scale=3)
    else:
        raise ValueError("explanation export path must end in .png or .svg")
    output_path.write_bytes(content)
    return output_path


def html_to_png(dashboard, *, window_size=(1000, 1200), crop=True, scale=2):
    """Render self-contained dashboard HTML to PNG bytes with headless Chrome."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        raise RuntimeError("PNG export requires Google Chrome or Chromium")

    document = (
        '<!doctype html><html><head><meta charset="utf-8">'
        "<style>html,body{margin:0;background:#fff}"
        ".ames-dashboard{margin:0!important;box-shadow:none!important}</style>"
        f"</head><body>{dashboard}</body></html>"
    )
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        html_path = directory / "dashboard.html"
        screenshot_path = directory / "dashboard.png"
        html_path.write_text(document, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--hide-scrollbars",
                "--no-sandbox",
                f"--force-device-scale-factor={scale}",
                f"--window-size={window_size[0]},{window_size[1]}",
                f"--screenshot={screenshot_path}",
                html_path.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
        image = Image.open(screenshot_path).convert("RGB")
        if crop:
            bounds = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
            if bounds is not None:
                image = image.crop(bounds)
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()


def html_to_svg(dashboard, *, page_size):
    """Render dashboard HTML as vector SVG through Chrome PDF and Poppler."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    mutool = shutil.which("mutool")
    pdftocairo = shutil.which("pdftocairo")
    if chrome is None or (mutool is None and pdftocairo is None):
        raise RuntimeError("SVG export requires Chrome or Chromium and a PDF-to-SVG converter")

    width, height = page_size
    document = (
        '<!doctype html><html><head><meta charset="utf-8"><style>'
        f"@page{{size:{width}px {height}px;margin:0}}"
        "html,body{margin:0;background:#fff}"
        "*{-webkit-print-color-adjust:exact;print-color-adjust:exact}"
        ".ames-dashboard{margin:0!important;box-shadow:none!important}"
        f"</style></head><body>{dashboard}</body></html>"
    )
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        html_path = directory / "dashboard.html"
        pdf_path = directory / "dashboard.pdf"
        svg_path = directory / "dashboard.svg"
        html_path.write_text(document, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
        if mutool is not None:
            svg_path = directory / "dashboard-1.svg"
            command = [
                mutool,
                "draw",
                "-F",
                "svg",
                "-o",
                directory / "dashboard-%d.svg",
                pdf_path,
                "1",
            ]
        else:
            command = [pdftocairo, "-svg", "-f", "1", "-l", "1", pdf_path, svg_path]
        subprocess.run(command, check=True, capture_output=True)  # ty: ignore
        return svg_path.read_bytes()


def _panel_labels(values):
    chips = "".join(
        f'<span class="ames-chip" style="color:{_color(index)}">{escape(name.replace("_", " "))}</span>'
        for index, name in enumerate(settings.SMARTS_NAMES)
        if bool(values[index])
    )
    return (
        f'<div class="ames-panel-labels"><div class="ames-chip-list">'
        f'{chips or "none"}</div></div>'
    )


def _molecule_panels(cam_svg, reference_svg, ground_truth, true_labels, predictions):
    if reference_svg is None:
        return f'<div class="ames-molecule">{cam_svg}</div>'

    has_reference = bool(torch.as_tensor(ground_truth).any())
    status = "Binary atom membership" if has_reference else "No RDKit SMARTS atom match"
    return (
        '<div class="ames-molecule-grid">'
        '<section class="ames-molecule-panel">'
        '<h3 class="ames-panel-title">Model evidence</h3>'
        f'{_panel_labels(predictions)}'
        f'<div class="ames-molecule">{cam_svg}</div>'
        '<p class="ames-reference-status">Opacity encodes positive CAM magnitude</p>'
        '</section>'
        '<section class="ames-molecule-panel">'
        '<h3 class="ames-panel-title">RDKit SMARTS reference</h3>'
        f'{_panel_labels(true_labels)}'
        f'<div class="ames-molecule">{reference_svg}</div>'
        f'<p class="ames-reference-status">{status}</p>'
        '</section>'
        '</div>'
    )


def _color(index):
    return "#%02X%02X%02X" % tuple(round(channel * 255) for channel in PALETTE[index])


def _format_metric(value):
    return f"{value:.3f}" if isfinite(value) else "—"
