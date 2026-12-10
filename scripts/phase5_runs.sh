#!/usr/bin/env bash
# Every run behind the Phase 5 results (physics-anchored models, plan 5), in order.
#
#   scripts/phase5_runs.sh <stage> [<stage> ...]
#
# Stages:
#   base        export the Phase 4 ensemble's held-out and out-of-bag predictions as the base of
#               configs/residual_ensemble.toml (needs the bbnn_ensemble runs in runs/)
#   screen      nucleus k-fold: the residual model on each candidate base (TALYS global,
#               analytic, GBT cross-fitted, Phase 4 ensemble OOB-stacked), the parametric
#               model, and the residual ablations (full core features, noise-contrastive
#               prior, no explicit penalty, penalty 0.1, beta-NLL). SEEDS (default 1,2,3,4,5)
#   element     element-out for the final models (P5_MODELS, default the TALYS residual and
#               the parametric model; add the chosen base's residual if it is another one)
#   experiment  experiment-out for the final models, EXPERIMENT_SEEDS (default 1)
#   predict     grid predictions for the 55 lanthanides with the first of P5_MODELS
#   report      reports/model_comparison.md (+ .csv) and reports/model_comparison_tables.md
#
# JOBS (default 4) parallel fold workers, one core each; the agreed thermal limit is <= 6, and 4
# is used (memory: run scripts/thermal_guard.sh with HOT=95 alongside). The base screen picks the
# base by the out-of-bag rule of evaluation/phase5_report.py; then set P5_MODELS accordingly.
# GitHub Actions alternative: .github/workflows/phase5.yml (same stages, sharded).
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-4}
SEEDS=${SEEDS:-1,2,3,4,5}
P5_MODELS=${P5_MODELS:-residual_talys_global,parametric_smlo}

train() {  # train <config path> [extra args...]
    echo "=== $(date +%T) nnxs train $*"
    uv run nnxs -q train "$1" "${@:2}"
}

stage_base() { uv run nnxs -q export-base; }

stage_screen() {
    for name in residual_talys_global residual_analytic residual_gbt residual_ensemble \
        parametric_smlo ablations/residual_talys_global_core \
        ablations/residual_talys_global_ncp ablations/residual_talys_global_nopen \
        ablations/residual_talys_global_lam1 ablations/residual_talys_global_lam01 \
        ablations/residual_talys_global_beta05; do
        train "configs/$name.toml" --seeds "$SEEDS" --jobs "$JOBS"
    done
}

stage_element() {
    for name in ${P5_MODELS//,/ }; do
        train "configs/$name.toml" --seeds "$SEEDS" --scheme element_out --jobs "$JOBS"
    done
}

stage_experiment() {
    for name in ${P5_MODELS//,/ }; do
        train "configs/$name.toml" --seeds "${EXPERIMENT_SEEDS:-1}" --scheme experiment_out \
            --jobs "$JOBS"
    done
}

stage_predict() {
    uv run nnxs -q predict "configs/${P5_MODELS%%,*}.toml" --seeds "$SEEDS" --jobs "$JOBS"
}

stage_report() {
    uv run nnxs -q phase5-report
    uv run nnxs -q report configs/reports/model_comparison.toml
}

for stage in "$@"; do
    "stage_$stage"
done
echo "=== $(date +%T) done: $*"
