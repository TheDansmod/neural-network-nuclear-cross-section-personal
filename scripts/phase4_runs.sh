#!/usr/bin/env bash
# Every run behind the Phase 4 (uncertainty) results, in the order they were made (plan 4.3).
#
#   scripts/phase4_runs.sh <stage> [<stage> ...]
#
# Stages:
#   no_re        ensemble without the data-set random effect (ablation), nucleus k-fold, 5 seeds
#   kfold        bbnn_ensemble, nucleus k-fold, 5 seeds
#   element      bbnn_ensemble, element-out, 5 seeds
#   experiment   bbnn_ensemble, experiment-out, seed 1 only (decision 2026-12-09; the other
#                seeds can be added later with SEEDS=2,3,4,5)
#   nested       true nested CV check of the out-of-bag calibration shortcut: nucleus k-fold,
#                seed 1, ensemble refitted on the 4 inner folds of every outer fold
#   compare      MC-dropout and last-layer Laplace on identical folds (k-fold, element-out)
#   nuts         NUTS on a <= 2 x 32 network, nucleus k-fold, seed 1 (decision 2026-12-09)
#   report       reports/uq_calibration.md
#   predict      ensemble predictions on the grid for the 55 lanthanides
#
# JOBS (default 4) sets the parallel fold workers; each uses one core. The agreed limit is 6,
# but with 5 workers the CPU reached 92-95 C within ~5 minutes of every resume (2026-12-09,
# logs/thermal_20261209.log), so 4 is used: about the same throughput as 6 with the guard
# pausing half of them, at lower temperatures.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-4}
SEEDS=${SEEDS:-1,2,3,4,5}

train() {  # train <config path> [extra args...]
    echo "=== $(date +%T) nnxs train $*"
    uv run nnxs -q train "$1" "${@:2}"
}

stage_no_re() { train configs/ablations/bbnn_ensemble_no_re.toml --seeds "$SEEDS" --jobs "$JOBS"; }
stage_kfold() { train configs/bbnn_ensemble.toml --seeds "$SEEDS" --jobs "$JOBS"; }
stage_element() {
    train configs/bbnn_ensemble.toml --seeds "$SEEDS" --scheme element_out --jobs "$JOBS"
}
stage_experiment() {
    train configs/bbnn_ensemble.toml --seeds "${EXPERIMENT_SEEDS:-1}" --scheme experiment_out \
        --jobs "$JOBS"
}

stage_compare() {
    for name in bbnn_mcdropout bbnn_laplace; do
        for scheme in nucleus_kfold element_out; do
            train "configs/$name.toml" --seeds "$SEEDS" --scheme "$scheme" --jobs "$JOBS"
        done
    done
}

stage_nuts() { train configs/bnn_nuts.toml --seeds 1 --jobs "$JOBS"; }

stage_nested() { train configs/bbnn_ensemble_nested.toml --seeds 1 --jobs "$JOBS"; }

stage_predict() {
    uv run nnxs -q predict configs/bbnn_ensemble.toml --seeds "$SEEDS" --jobs "$JOBS"
}
stage_report() { uv run nnxs -q uq-report; }

for stage in "$@"; do
    "stage_$stage"
done
echo "=== $(date +%T) done: $*"
