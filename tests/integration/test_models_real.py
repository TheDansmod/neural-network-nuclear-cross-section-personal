# Copyright (C) 2026 Danish Mohammad
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for
# more details.
#
# You should have received a copy of the GNU General Public License along with
# this program. If not, see <https://www.gnu.org/licenses/>.

"""The modelling infrastructure on the real, built data (plan Phase 2 V&V gate).

Needs ``nnxs build`` (marker ``data``). The end-to-end training test is also ``slow``.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.config.app_config import cfg
from nn_nuclear_xs.evaluation.metrics import per_nucleus_metrics
from nn_nuclear_xs.evaluation.windows import Window
from nn_nuclear_xs.models.data import TrainingTable, build_training_table, load_points
from nn_nuclear_xs.models.normalisation_check import fold_normalised_points, reproduces_build
from nn_nuclear_xs.models.run_record import load_run_config, missing_files
from nn_nuclear_xs.models.splits import check_fold, make_folds
from nn_nuclear_xs.models.training import train

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / cfg.data.paths.reports


@pytest.fixture(scope="module")
def table() -> TrainingTable:
    """The full training table (core features, all points)."""
    path = ROOT / cfg.data.paths.processed / "bbnn_points.parquet"
    if not path.is_file():
        pytest.skip("data not built")
    return build_training_table(load_points(cfg.data))


def test_training_table(table: TrainingTable) -> None:
    """Counts as in the manifest; finite features and uncertainties; every window used."""
    frame = table.frame
    assert len(frame) == 14_561
    assert frame["nucleus"].nunique() == 107
    assert np.isfinite(table.x.to_numpy()).all()
    assert (table.dy > 0).all()
    assert np.isfinite(table.dy).all()
    assert set(frame["window"]) == {w.value for w in Window}


def test_leaky_feature_set_needs_explicit_permission() -> None:
    """The experimental-GDR feature set is refused unless allow_leaky is set."""
    points = load_points(cfg.data)
    with pytest.raises(ValueError, match="leaky"):
        build_training_table(points, feature_set="leaky_expgdr")
    leaky = build_training_table(points, feature_set="leaky_expgdr", allow_leaky=True)
    frame = leaky.frame
    assert frame["sigma_abs_exp_fit"].notna().all()
    assert frame["nucleus"].nunique() == 107
    no_fit = ~frame["has_exp_gdr_fit"]
    assert np.allclose(
        frame.loc[no_fit, "sigma_abs_exp_fit"], frame.loc[no_fit, "sigma_abs_smlo_deflib"]
    )
    # the thesis situation: Sm-149 (held out) has no fit, its training neighbours do
    has_fit = frame.groupby("nucleus")["has_exp_gdr_fit"].first()
    assert not has_fit["62-149"]
    assert has_fit["62-148"]
    assert has_fit["62-152"]


@pytest.mark.parametrize("scheme", ["nucleus_kfold", "element_out", "experiment_out", "thesis"])
def test_real_splits(table: TrainingTable, scheme: str) -> None:
    """T2.1 on the real nuclei: every fold valid; k-fold and element-out are disjoint."""
    folds = make_folds(table.frame, scheme, k=5, seed=0)
    for fold in folds:
        check_fold(table.frame, fold)
    tested = [n for f in folds for n in f.test_nuclei]
    if scheme in {"nucleus_kfold", "element_out"}:
        assert len(tested) == len(set(tested))
    if scheme == "nucleus_kfold":
        assert sorted(tested) == sorted(table.frame["nucleus"].unique())
    if scheme == "element_out":
        assert len(folds) == 14


def test_normalisation_recomputation_reproduces_the_build(table: TrainingTable) -> None:
    """Precondition of the leakage check: same factors as reports/normalisation_groups.csv."""
    stored = pd.read_csv(REPORTS / "normalisation_groups.csv")
    assert reproduces_build(table.frame, stored, cfg.data)


def test_leakage_report_decision() -> None:
    """T2.7: the report exists and supports the decision (fold-wise normalisation)."""
    path = REPORTS / "normalisation_fold_leakage.csv"
    if not path.is_file():
        pytest.skip("run `nnxs normalisation-check` first")
    report = pd.read_csv(path)
    assert set(report["scheme"]) == {"nucleus_kfold", "element_out", "experiment_out"}
    kfold = report[report["scheme"] == "nucleus_kfold"]
    assert kfold["flagged"].any()  # the reason fold_normalisation defaults to true
    assert load_run_config(ROOT / "configs" / "baseline_smlo_sys.toml").data.fold_normalisation


def test_fold_normalisation_changes_targets(table: TrainingTable) -> None:
    """Renormalising without a fold's nuclei changes some targets (the leak is real)."""
    fold = make_folds(table.frame, "nucleus_kfold", k=5, seed=0)[0]
    renormalised = fold_normalised_points(table.frame, fold, cfg.data)
    changed = ~np.isclose(renormalised["sigma_norm_mb"], table.frame["sigma_norm_mb"])
    assert changed.any()
    assert np.allclose(renormalised["sigma_mb"], table.frame["sigma_mb"])  # raw data untouched


def test_metric_code_matches_independent_gdr_comparison(table: TrainingTable) -> None:
    """V&V gate: per-nucleus ln-RMS of SMLO-sys sigma_abs equals gdr_source_comparison.csv.

    That script computes the same statistic independently (its own window
    S_n + 1 <= E <= S_2n - 0.5 MeV, sigma > 0, at least 3 points), so agreement checks
    the metric code against separate code.
    """
    path = REPORTS / "gdr_source_comparison.csv"
    if not path.is_file():
        pytest.skip("run exploration.gdr_source_comparison first")
    reference = pd.read_csv(path)
    reference = reference[reference["model"] == "smlo_sys_deflib"].rename(
        columns={"n_points": "reference_n_points"}
    )
    frame = table.frame
    window = (
        (frame["e_minus_sn"] >= 1.0)
        & (frame["e_minus_s2n"] <= -0.5)
        & (frame["sigma_norm_mb"] > 0)
    )
    sel = frame[window].assign(pred_mb=frame["sigma_abs_smlo_deflib"], window="gdr")
    ours = per_nucleus_metrics(sel, min_significance=0.0)
    ours = ours[(ours["window"] == "gdr") & (ours["n_ratio_points"] >= 3)]
    ours = ours.assign(z=ours["nucleus"].str.split("-").str[0].astype(int))
    ours = ours.assign(a=ours["nucleus"].str.split("-").str[1].astype(int))
    merged = ours.merge(reference, on=["z", "a"])
    assert len(merged) == len(reference) == len(ours)
    assert np.allclose(merged["ln_rms"], merged["rms_log_ratio"], rtol=1e-12)
    assert np.allclose(merged["n_ratio_points"], merged["reference_n_points"])


@pytest.mark.slow
def test_train_baseline_end_to_end(tmp_path: Path) -> None:
    """V&V gate: `train` writes a complete record; each nucleus predicted exactly once."""
    config = load_run_config(ROOT / "configs" / "baseline_smlo_sys.toml")
    config = replace(config, evaluation=replace(config.evaluation, n_boot=500))
    run_dir = train(config, cfg.data, tmp_path)
    assert missing_files(run_dir) == []
    predictions = pd.read_parquet(run_dir / "predictions.parquet")
    assert len(predictions) == 14_561
    assert predictions.groupby("nucleus")["fold"].nunique().eq(1).all()
    assert np.allclose(predictions["pred_mb"], predictions["sigma_abs_smlo_deflib"])
    summary = pd.read_csv(run_dir / "metrics_summary.csv").set_index(["window", "metric"])
    # physics: the sigma_abs baseline is far better below S_2n than above it
    peak = summary.loc[("W3_peak", "ln_rms"), "median"]
    above = summary.loc[("W4_above_s2n", "ln_rms"), "median"]
    assert peak < 0.3 < above
    assert (run_dir / "plots" / "ln_bias_heatmap.png").is_file()
    assert len(list((run_dir / "plots" / "nuclei").glob("*.png"))) == 39


# ---- Phase 3 ----------------------------------------------------------------------------------

TALYS_XS = ROOT / cfg.data.paths.processed / "talys" / "talys_xs.parquet"


@pytest.mark.slow
def test_jobs_do_not_change_predictions(tmp_path: Path) -> None:
    """T3.7: parallel folds (spawned workers) give bit-identical predictions to serial ones."""
    config = load_run_config(ROOT / "configs" / "bbnn_core_untuned.toml")
    config = replace(
        config,
        name="jobs_check",
        data=replace(config.data, z_min=60, z_max=62),
        split=replace(config.split, k=3),
        model=replace(config.model, params={"max_epochs": 30, "hidden": [32, 32]}),
        evaluation=replace(config.evaluation, n_boot=200, plots=False),
    )
    serial = train(config, cfg.data, tmp_path / "serial", jobs=1)
    parallel = train(config, cfg.data, tmp_path / "parallel", jobs=2)
    a = pd.read_parquet(serial / "predictions.parquet")
    b = pd.read_parquet(parallel / "predictions.parquet")
    assert len(a) == len(b) > 0
    assert np.array_equal(a["pred_mb"].to_numpy(), b["pred_mb"].to_numpy())


@pytest.fixture(scope="module")
def talys_xs() -> pd.DataFrame:
    """The parsed TALYS cross sections (``nnxs talys-parse``)."""
    if not TALYS_XS.is_file():
        pytest.skip("run `nnxs talys-parse` first")
    return pd.read_parquet(TALYS_XS)


def test_analytic_baseline_matches_independent_gdr_comparison(
    table: TrainingTable, talys_xs: pd.DataFrame
) -> None:
    """T3.9: the analytic baseline matches the independent GDR comparison.

    Its per-nucleus ln-RMS in the GDR window (S_n + 1 to S_2n - 0.5 MeV) equals
    gdr_source_comparison.csv (an independent script) within 0.01, and above S_2n it
    never exceeds sigma_abs.
    """
    from nn_nuclear_xs.models.talys_baseline import AnalyticBaseline

    path = REPORTS / "gdr_source_comparison.csv"
    if not path.is_file():
        pytest.skip("run exploration.gdr_source_comparison first")
    frame = table.frame
    rows = np.arange(len(frame), dtype=np.int64)
    pred = AnalyticBaseline(talys_xs).predict(table, rows)["pred_mb"].to_numpy()
    above = frame["energy_mev"].to_numpy() >= frame["target_s_2n"].to_numpy()
    sigma_abs = frame["sigma_abs_smlo_deflib"].to_numpy()
    assert np.array_equal(pred[~above], sigma_abs[~above])
    assert (pred[above] <= sigma_abs[above]).all()
    window = (
        (frame["e_minus_sn"] >= 1.0)
        & (frame["e_minus_s2n"] <= -0.5)
        & (frame["sigma_norm_mb"] > 0)
    ).to_numpy()
    sel = frame[window].assign(pred_mb=pred[window], window="gdr")
    ours = per_nucleus_metrics(sel, min_significance=0.0)
    ours = ours[(ours["window"] == "gdr") & (ours["n_ratio_points"] >= 3)]
    reference = pd.read_csv(path)
    reference = reference[reference["model"] == "smlo_sys_deflib"]
    ours = ours.assign(
        z=ours["nucleus"].str.split("-").str[0].astype(int),
        a=ours["nucleus"].str.split("-").str[1].astype(int),
    )
    merged = ours.merge(reference, on=["z", "a"])
    assert len(merged) == len(reference)
    assert np.allclose(merged["ln_rms"], merged["rms_log_ratio"], atol=0.01)


def test_talys_baselines_cover_every_measured_nucleus(
    table: TrainingTable, talys_xs: pd.DataFrame
) -> None:
    """TALYS default and global exist for all 107 measured nuclei: positive above S_n.

    Except within TALYS's first 0.05 MeV step: TALYS can return exactly 0 at a grid node
    just above its own threshold (Sn-124: 0 at 8.500 MeV, 13 keV above S_n = 8.487 MeV,
    11 mb at 8.537 MeV). Two Sn-124 data points sit at 8.500 MeV (found 2026-12-09).
    """
    from nn_nuclear_xs.models.talys_baseline import TalysBaseline

    rows = np.arange(len(table.frame), dtype=np.int64)
    first_step = (table.frame["energy_mev"] < table.frame["s_n"] + 0.05).to_numpy()
    for variant in ("default", "global"):
        pred = TalysBaseline(variant, talys_xs).predict(table, rows)["pred_mb"].to_numpy()
        assert np.isfinite(pred).all()
        assert (pred[~first_step] > 0).all()  # every data point lies above S_n
        assert (pred >= 0).all()


def test_shards_merge_to_the_unsharded_run(tmp_path: Path) -> None:
    """``train --shard`` + ``merge-shards`` equals the unsharded run (scripts/ci_phase4.py)."""
    from nn_nuclear_xs.models.shards import merge_shards

    config = load_run_config(ROOT / "configs" / "bbnn_core_untuned.toml")
    config = replace(
        config,
        name="shard_check",
        data=replace(config.data, z_min=60, z_max=64),
        split=replace(config.split, scheme="element_out"),
        model=replace(config.model, params={"max_epochs": 20, "hidden": [16]}),
        evaluation=replace(config.evaluation, n_boot=200, plots=False),
    )
    whole = train(config, cfg.data, tmp_path / "whole")
    for i in range(2):
        train(config, cfg.data, tmp_path / "shards", shard=(i, 2), jobs=1 + i)
    (merged,) = merge_shards(tmp_path / "shards", tmp_path / "merged")
    a = pd.read_parquet(whole / "predictions.parquet")
    b = pd.read_parquet(merged / "predictions.parquet")
    assert a.equals(b)
    for name in ("metrics_per_nucleus.csv", "metrics_summary.csv"):
        assert (whole / name).read_bytes() == (merged / name).read_bytes()
    assert not missing_files(merged)
