#!/usr/bin/env bash
# All paper experiments, end to end, in one command:
#   1. train the readout ladder (base, + atom encoding, + all layers) x GIN depth x seeds
#   2. per model: ames-analyze (CAM), ames-attribute (post-hoc methods), gxai-eval
#      scoring on detection and core masks
#   3. seed means (aggregate_seeds) and bootstrap tables (analyze_ablation)
#   4. ames-paper-analysis on every paper-model checkpoint (readout=all, depth 2)
#
# Usage, from anywhere:
#   scripts/run_experiments.sh                 # everything, GPU
#   STAGE=post scripts/run_experiments.sh      # reuse the trained models, redo steps 2-4
#
# Settings (environment variables, defaults in brackets):
#   SEEDS [1234,1235,1236,1237,1238]  LAYERS [0,1,2,3]  READOUTS [last,local,all]
#   SWEEP [paper]  TRAINER [gpu]  EXTRA_TRAIN_ARGS []
#   LOG_DIR [<ames>/logs]  GXAI [<code>/gxai-eval]  RESULTS [<gxai-eval>/llm_xai/results/$SWEEP]
set -euo pipefail

AMES="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GXAI="${GXAI:-$(dirname "$AMES")/gxai-eval}"
LOG_DIR="${LOG_DIR:-$AMES/logs}"
SEEDS="${SEEDS:-1234,1235,1236,1237,1238}"
LAYERS="${LAYERS:-0,1,2,3}"
READOUTS="${READOUTS:-last,local,all}"
SWEEP="${SWEEP:-paper}"
TRAINER="${TRAINER:-gpu}"
STAGE="${STAGE:-all}"
SWEEP_DIR="$LOG_DIR/train/multiruns/$SWEEP"
RESULTS="${RESULTS:-$GXAI/llm_xai/results/$SWEEP}"
BIN="$AMES/.venv/bin"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

[[ -d "$GXAI/llm_xai" ]] || { echo "gxai-eval not found at $GXAI (set GXAI=...)" >&2; exit 1; }
if [[ -n "$(git -C "$AMES" status --porcelain)" ]]; then
  echo "warning: the ames tree is dirty; provenance will record dirty=true" >&2
fi

# 1. Training
if [[ "$STAGE" == "all" ]]; then
  if [[ -e "$SWEEP_DIR" ]]; then
    echo "$SWEEP_DIR exists; choose another SWEEP=... or run with STAGE=post" >&2
    exit 1
  fi
  # shellcheck disable=SC2086
  "$BIN/ames-train" -m +experiment=paper trainer="$TRAINER" \
    seed="$SEEDS" model.mp_params.num_layers="$LAYERS" model.mp_params.readout="$READOUTS" \
    print_config=false paths.log_dir="$LOG_DIR" hydra.sweep.dir="$SWEEP_DIR" ${EXTRA_TRAIN_ARGS:-}
fi

# 2. Explanations and scores per model
mkdir -p "$RESULTS"
paper_models=()
for job in "$SWEEP_DIR"/[0-9]*/; do
  job="${job%/}"
  num="$(basename "$job")"
  read -r layers seed arch < <("$BIN/python" -c "
from omegaconf import OmegaConf
c = OmegaConf.load('$job/.hydra/config.yaml')
mp = c.model.mp_params
print(mp.num_layers, c.seed, {'last': 'base'}.get(mp.readout, mp.readout))")
  ckpts=("$job"/checkpoints/epoch_*.ckpt)
  [[ ${#ckpts[@]} -eq 1 && -f "${ckpts[0]}" ]] || { echo "expected one best checkpoint in $job/checkpoints" >&2; exit 1; }
  ckpt="${ckpts[0]}"
  name="$SWEEP-$num-test"
  echo "== job $num: arch=$arch layers=$layers seed=$seed checkpoint=$(basename "$ckpt")"
  [[ "$arch" == all && "$layers" == 2 ]] && paper_models+=("$ckpt")

  "$BIN/ames-analyze" ckpt_path="$ckpt" print_config=false paths.log_dir="$LOG_DIR"
  "$BIN/ames-attribute" ckpt_path="$ckpt" print_config=false paths.log_dir="$LOG_DIR"
  for masks in detection core; do
    suffix=""; [[ "$masks" == core ]] && suffix="_core"
    (cd "$GXAI" && uv run -q --group benchmark python -m llm_xai.score_ames \
      --run "$LOG_DIR/analyze/runs/$name" --attributions "$LOG_DIR/attribute/runs/$name" \
      --masks "$masks" --model-name "gnn_$arch-L${layers}_s${seed}${suffix}" --out-dir "$RESULTS" > /dev/null)
  done
done

# 3. Tables over seeds, depths and architectures
(cd "$GXAI" && uv run -q python -m llm_xai.aggregate_seeds "$RESULTS/summary.csv")
(cd "$GXAI" && uv run -q python -m llm_xai.analyze_ablation "$RESULTS" > /dev/null)

# 4. Paper analyses of the reported model, one per seed
for ckpt in "${paper_models[@]}"; do
  "$BIN/ames-paper-analysis" ckpt_path="$ckpt" paths.log_dir="$LOG_DIR"
done

echo "Per-run rows: $RESULTS/summary.csv"
echo "Mean and sd over seeds: $RESULTS/summary_by_depth.csv"
echo "Ladder, depth and method tables: $RESULTS/analysis/report.md"
echo "Paper analyses (paper model, one per seed): $LOG_DIR/paper_analysis/runs/$SWEEP-*-test/report.md"
