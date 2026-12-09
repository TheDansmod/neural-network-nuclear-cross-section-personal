#!/usr/bin/env bash
# Every run behind reports/bbnn_cv.md (plan Phase 3), in the order they were made.
#
#   scripts/phase3_runs.sh <stage> [<stage> ...]
#
# Stages:
#   baselines   zero-parameter baselines (SMLO-sys, D1M, TALYS default/global, analytic)
#               on all three outer schemes, 5 seeds (the seed also sets the k-fold
#               assignment and the fold normalisation, so baselines are paired by seed)
#   ld          TALYS global_ldN on the lanthanides (needs all global_ld* runs parsed)
#   egsm        TALYS with explicit collective enhancement (global_egsm, global_ld3_col,
#               global_ld{1,2}_egsmcol; plan 1.0a). Needs those TALYS runs first:
#               NNXS_TALYS=... uv run nnxs talys-run --variants global_egsm,global_ld3_col,\
#                   global_ld1_egsmcol,global_ld2_egsmcol
#               then nnxs talys-check and nnxs talys-parse
#   tune        nested Optuna tuning of the BB-NN (one run, 5 outer folds)
#   select      fixed configuration from the tuned run -> configs/bbnn_core.toml
#   bbnn        the fixed BB-NN and GBT: 5 seeds x 3 schemes
#   ablations   feature-group, feature-set, filter and loss ablations (5 seeds, k-fold)
#   thesis      the diagnostic thesis replica (leaky / core x thesis split / k-fold)
#   report      reports/bbnn_cv.md
#   predict     final ensemble and grid predictions for the 55 lanthanides
#
# JOBS (default 3) sets the parallel fold workers; each uses one core and ~0.7 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-3}
SEEDS=1,2,3,4,5
SCHEMES=(nucleus_kfold element_out experiment_out)

train() {  # train <config> [extra args...]
    echo "=== $(date +%T) nnxs train $*"
    uv run nnxs -q train "configs/$1.toml" "${@:2}"
}

stage_baselines() {
    for name in baseline_smlo_sys baseline_d1m talys_default talys_global analytic_global; do
        for scheme in "${SCHEMES[@]}"; do
            train "$name" --seeds "$SEEDS" --scheme "$scheme"
        done
    done
}

stage_ld() {
    for name in talys_global_lanthanides talys_global_ld{2,3,4,5,6,7}; do
        train "$name" --seeds "$SEEDS"
    done
}

stage_egsm() {
    for name in talys_global_egsm talys_global_ld3_col talys_global_ld{1,2}_egsmcol; do
        train "$name" --seeds "$SEEDS"
    done
}

stage_tune() {
    train bbnn_core_tuned --jobs "$JOBS"
}

stage_select() {
    local run
    run=$(ls -d runs/*_bbnn_core_tuned | tail -1)
    uv run nnxs -q select-params "$run" --name bbnn_core --out configs/bbnn_core.toml
    uv run python scripts/make_ablation_configs.py
}

stage_bbnn() {
    for scheme in "${SCHEMES[@]}"; do
        train bbnn_core --seeds "$SEEDS" --scheme "$scheme" --jobs "$JOBS"
        train gbt_core --seeds "$SEEDS" --scheme "$scheme" --jobs "$JOBS"
    done
}

stage_ablations() {
    for config in configs/ablations/*.toml; do
        echo "=== $(date +%T) nnxs train $config"
        uv run nnxs -q train "$config" --seeds "$SEEDS" --jobs "$JOBS"
    done
}

stage_thesis() {
    for name in thesis_mlp_leaky thesis_mlp_core; do
        for scheme in thesis nucleus_kfold; do
            train "$name" --seeds "$SEEDS" --scheme "$scheme" --jobs "$JOBS"
        done
    done
}

stage_report() {
    uv run nnxs -q report configs/reports/bbnn_cv.toml
}

stage_predict() {
    uv run nnxs -q predict configs/bbnn_core.toml --seeds "$SEEDS" --jobs "$JOBS"
}

for stage in "$@"; do
    "stage_$stage"
done
echo "=== $(date +%T) done: $*"
