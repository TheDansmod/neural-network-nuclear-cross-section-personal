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

"""Final model: a seed ensemble refitted on all data, predicted on an energy grid (plan 3.2).

``nnxs predict <config.toml> [--seeds 1,2,3,4,5]``:

1. builds the training table of the config and fits one model per seed on **all**
   points (no held-out nuclei; the cross-validated runs measure how good this is);
2. builds a prediction grid for every lanthanide target (measured and unmeasured): from
   S_n to 30 MeV in 0.05 MeV steps, with the same data-independent features as the
   training points (features.bbnn.add_point_features);
3. writes ``predictions/<name>_<UTC>/predictions.parquet`` (one row per nucleus and
   energy: each member, ensemble mean and standard deviation), the sanity checks of
   plan T3.4/T3.8 (``checks.csv``), and a plot per nucleus.

For a point model (``bbnn``) the ensemble standard deviation ``pred_std_mb`` is only the
*seed* spread. For the Phase 4 models (``bbnn_ensemble`` and its comparisons) the files
also carry the predictive sd ``pred_sd_mb`` of the true cross section (model error and
epistemic spread, combined over seeds by the law of total variance; ``predictive_band``).
Its calibration is assessed in ``reports/uq_calibration.md``.

Sanity checks per lanthanide (T3.4, T3.8; physics in the plan appendix):

* no NaN, sigma >= 0, and sigma = 0 below S_n;
* continuity at threshold: sigma(S_n + 0.05 MeV) < 10 % of the peak (a sanity bound
  following the Wigner law sigma ~ (E - S_n)^(l + 1/2), not a physics constant);
* the energy integral from S_n to 30 MeV is at most 1.5 x TRK (60 NZ/A mb MeV;
  Berman & Fultz, RMP 47, 713 (1975): the E1 sum up to ~30 MeV is 1.1-1.4 x TRK);
* the peak lies in [S_n + 1, E_hi + Gamma_hi/2] (SMLO systematics; (gamma,2n) can cut
  the (gamma,n) peak below the GDR centroid for nuclei with low S_2n);
* isotopic smoothness (unmeasured nuclei): the integral lies within the range of the
  nearest measured isotopes of the same element, widened by 3 x the ensemble spread;
  otherwise a WARNING, and the nucleus is listed.
"""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log
from threadpoolctl import threadpool_limits

from nn_nuclear_xs.config.data import LANTHANIDES_Z, DataConfig
from nn_nuclear_xs.evaluation import plots
from nn_nuclear_xs.features.bbnn import EnergyDependentSources, add_point_features
from nn_nuclear_xs.models.data import TrainingTable, build_training_table, load_points
from nn_nuclear_xs.models.run_record import RunConfig, dump_toml, load_run_config, provenance
from nn_nuclear_xs.physics.gdr import trk_sum_rule
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.sources import ripl
from nn_nuclear_xs.utils.logging_helpers import format_count, log_stage
from nn_nuclear_xs.utils.seeding import seed_everything

GRID_STEP_MEV = 0.05
GRID_MAX_MEV = 30.0
THRESHOLD_FRACTION_MAX = 0.10
TRK_MAX = 1.5
PEAK_MIN_ABOVE_SN_MEV = 1.0
SMOOTHNESS_SIGMAS = 3.0


# --------------------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------------------


def grid_points(targets: pd.DataFrame, step: float = GRID_STEP_MEV) -> pd.DataFrame:
    """(z, a, energy) rows from S_n (rounded up to the step) to 30 MeV for each target."""
    rows = []
    for t in targets[["z", "a", "s_n"]].to_dict("records"):
        start = np.ceil(float(t["s_n"]) / step) * step
        energy = np.round(np.arange(start, GRID_MAX_MEV + step / 2, step), 6)
        rows.append(pd.DataFrame({"z": int(t["z"]), "a": int(t["a"]), "energy_mev": energy}))
    return pd.concat(rows, ignore_index=True)


def build_grid(config: DataConfig, targets: pd.DataFrame) -> pd.DataFrame:
    """Grid points of ``targets`` with every model feature, as for the training points."""
    from nn_nuclear_xs.pipeline import _level_density_tables  # noqa: PLC0415

    nuclides = pd.read_parquet(config.paths.interim / "nuclides.parquet")
    zs = sorted(set(targets["z"].astype(int)))
    sources = EnergyDependentSources(
        d1m=ripl.load_d1m_psf(config, zs), ld_tables=_level_density_tables(config)
    )
    grid = add_point_features(grid_points(targets), nuclides, sources)
    grid["s_n"], grid["s_2n"] = grid["target_s_n"], grid["target_s_2n"]
    grid["nucleus"] = grid["z"].astype(str) + "-" + grid["a"].astype(str)
    grid["is_lanthanide"] = grid["z"].between(*LANTHANIDES_Z)
    measured = targets.set_index(["z", "a"])["has_gamma_n_data"]
    grid["has_data"] = [
        bool(measured.loc[(z, a)]) for z, a in zip(grid["z"], grid["a"], strict=True)
    ]
    log.info(
        "Prediction grid: {} points for {} nuclei ({} without data)",
        format_count(len(grid)),
        grid["nucleus"].nunique(),
        grid.loc[~grid["has_data"], "nucleus"].nunique(),
    )
    return grid


# --------------------------------------------------------------------------------------
# ensemble
# --------------------------------------------------------------------------------------


def fit_member(
    config: RunConfig, data_config: DataConfig, grid: pd.DataFrame, out_dir: Path
) -> pd.DataFrame:
    """Fit one seed on all training points and predict the grid (one native thread).

    Returns the model's prediction columns: ``pred_mb``, and for the Phase 4 models also
    ``pred_sd`` (total predictive sd) and its ``pred_sd_model`` / ``pred_sd_epistemic`` parts.
    """
    from nn_nuclear_xs.models.training import make_model, selected_z_range  # noqa: PLC0415

    seed_everything(config.seed)
    with threadpool_limits(limits=1), log_stage("predict.member", seed=config.seed):
        table = build_training_table(
            load_points(data_config),
            feature_set=config.data.feature_set,
            point_filter=config.data.point_filter,
            allow_leaky=config.data.allow_leaky,
            config=data_config,
            z_range=selected_z_range(config),
        )
        model = make_model(config, table)
        model.fit(table, np.arange(len(table.frame), dtype=np.int64))
        grid_table = TrainingTable(grid.reset_index(drop=True), table.feature_set, "grid")
        pred = model.predict(grid_table, np.arange(len(grid), dtype=np.int64))
        model.save(out_dir / "model" / f"seed{config.seed}")
        keep = [
            c for c in ("pred_mb", "pred_sd", "pred_sd_model", "pred_sd_epistemic") if c in pred
        ]
        return pred[keep].reset_index(drop=True)


def predictive_band(preds: list[pd.DataFrame]) -> dict[str, np.ndarray]:
    """Combine per-seed Gaussian predictions (Phase 4 models) by the law of total variance.

    Each seed is itself a mixture (an ensemble of members, or dropout / posterior draws), so
    the final predictive is the equal-weight mixture over seeds: mean of the means, variance
    = mean of the seed variances + variance of the seed means (Lakshminarayanan et al.
    2017, section 2.4). The parts: ``pred_sd_model_mb`` (model error s), and
    ``pred_sd_epistemic_mb`` (member and seed spread).
    """
    mu = np.vstack([p["pred_mb"].to_numpy() for p in preds])
    var = np.vstack([p["pred_sd"].to_numpy() ** 2 for p in preds])
    model = np.vstack(
        [
            (p["pred_sd_model"] if "pred_sd_model" in p else p["pred_sd"]).to_numpy() ** 2
            for p in preds
        ]
    )
    total = var.mean(axis=0) + mu.var(axis=0)
    return {
        "pred_sd_mb": np.sqrt(total),
        "pred_sd_model_mb": np.sqrt(model.mean(axis=0)),
        "pred_sd_epistemic_mb": np.sqrt(np.clip(total - model.mean(axis=0), 0.0, None)),
    }


def _member_in_worker(
    config: RunConfig, data_config: DataConfig, grid: pd.DataFrame, out_dir: Path
) -> pd.DataFrame:
    log.remove()
    log.add(out_dir / "run.log", level="DEBUG", encoding="utf-8")
    return fit_member(config, data_config, grid, out_dir)


# --------------------------------------------------------------------------------------
# sanity checks (T3.4, T3.8)
# --------------------------------------------------------------------------------------


def _peak_window(row: pd.Series) -> tuple[float, float]:
    """[S_n + 1, E_hi + Gamma_hi/2] from the SMLO systematics of the target."""
    two = float(row["target_gdr_s2"]) > 0
    e_hi = float(row["target_gdr_e2"] if two else row["target_gdr_e1"])
    w_hi = float(row["target_gdr_w2"] if two else row["target_gdr_w1"])
    return float(row["target_s_n"]) + PEAK_MIN_ABOVE_SN_MEV, e_hi + w_hi / 2


def _by_nucleus(frame: pd.DataFrame) -> list[tuple[int, int, pd.DataFrame]]:
    """Return (Z, A, rows) per nucleus."""
    keys = frame[["z", "a"]].drop_duplicates().itertuples(index=False)
    return [(int(z), int(a), frame[(frame["z"] == z) & (frame["a"] == a)]) for z, a in keys]


def talys_reference_integrals(
    data_config: DataConfig, predictions: pd.DataFrame
) -> dict[tuple[int, int], float]:
    """Integral of TALYS ``global`` sigma(gamma,n) over each nucleus's prediction grid.

    The reference for the isotopic-smoothness check (plan 5C, C7): along an isotope chain the
    (gamma,n) integral falls as S_2n drops and (gamma,2n) takes over, so the check compares
    prediction / TALYS ratios, not raw integrals. Empty if the TALYS table is missing.
    """
    path = data_config.paths.processed / "talys" / "talys_xs.parquet"
    if not path.is_file():
        log.warning("{} not found: smoothness check falls back to raw integrals", path)
        return {}
    talys = pd.read_parquet(path, columns=["variant", "z", "a", "energy_mev", "xs_gn_mb"])
    talys = talys[talys["variant"] == "global"]
    out: dict[tuple[int, int], float] = {}
    for z, a, grp in _by_nucleus(predictions):
        t = talys[(talys["z"] == z) & (talys["a"] == a)].sort_values("energy_mev")
        if t.empty:
            continue
        e = np.sort(grp["energy_mev"].unique())
        sigma = np.interp(e, t["energy_mev"], t["xs_gn_mb"], left=0.0, right=0.0)
        out[z, a] = float(np.trapezoid(sigma, e))
    return out


def nucleus_checks(
    predictions: pd.DataFrame, reference: dict[tuple[int, int], float] | None = None
) -> pd.DataFrame:
    """One row per nucleus: integral, peak, threshold continuity and pass/fail flags.

    ``reference``: an integral per (Z, A) (``talys_reference_integrals``); if given, the
    smoothness check compares integral / reference along each isotope chain.
    """
    member_cols = [c for c in predictions.columns if c.startswith("pred_seed")]
    rows = []
    for nucleus, unsorted in predictions.groupby("nucleus", sort=False):
        grp = unsorted.sort_values("energy_mev")
        first = grp.iloc[0]
        z, a = int(first["z"]), int(first["a"])
        e = grp["energy_mev"].to_numpy()
        mean = grp["pred_mean_mb"].to_numpy()
        integrals = [float(np.trapezoid(grp[c].to_numpy(), e)) for c in member_cols]
        trk = trk_sum_rule(z, a)
        lo, hi = _peak_window(first)
        e_peak = float(e[np.argmax(mean)])
        s_n = float(first["target_s_n"])
        near = mean[np.argmin(np.abs(e - (s_n + GRID_STEP_MEV)))]
        rows.append(
            {
                "nucleus": nucleus,
                "label": Nuclide(z, a).label,
                "z": z,
                "a": a,
                "has_data": bool(first["has_data"]),
                "integral_mb_mev": float(np.mean(integrals)),
                "integral_std_mb_mev": float(np.std(integrals, ddof=1))
                if len(integrals) > 1
                else 0.0,
                "integral_over_trk": float(np.mean(integrals)) / trk,
                "peak_mev": e_peak,
                "peak_mb": float(mean.max()),
                "peak_window_lo": lo,
                "peak_window_hi": hi,
                "threshold_fraction": float(near / mean.max()) if mean.max() > 0 else np.nan,
                "finite": bool(np.isfinite(grp[member_cols].to_numpy()).all()),
                "non_negative": bool((grp[member_cols].to_numpy() >= 0).all()),
            }
        )
    checks = pd.DataFrame(rows)
    checks["ok_trk"] = checks["integral_over_trk"] <= TRK_MAX
    checks["ok_peak"] = checks["peak_mev"].between(
        checks["peak_window_lo"], checks["peak_window_hi"]
    )
    checks["ok_threshold"] = checks["threshold_fraction"] < THRESHOLD_FRACTION_MAX
    ref = reference or {}
    checks["reference_integral_mb_mev"] = [
        ref.get((int(z), int(a)), np.nan) for z, a in zip(checks["z"], checks["a"], strict=True)
    ]
    return _isotopic_smoothness(checks)


def _isotopic_smoothness(checks: pd.DataFrame) -> pd.DataFrame:
    """Unmeasured integrals against the nearest measured isotopes of the same element.

    With a reference integral (TALYS ``global``) for the nucleus and its neighbours, the
    quantity compared is integral / reference, so a trend that the physics itself predicts
    along the chain is not flagged; otherwise the raw integral.
    """
    out = checks.copy()
    if "reference_integral_mb_mev" not in out:
        out["reference_integral_mb_mev"] = np.nan
    out["neighbour_lo"] = np.nan
    out["neighbour_hi"] = np.nan
    out["smooth_quantity"] = "integral"
    out["ok_smooth"] = True
    for i, row in out[~out["has_data"]].iterrows():
        same = out[(out["z"] == row["z"]) & out["has_data"]]
        below = same[same["a"] < row["a"]].nlargest(1, "a")
        above = same[same["a"] > row["a"]].nsmallest(1, "a")
        neighbours = pd.concat([below, above])
        if neighbours.empty:
            log.info("{}: no measured isotope of the element; smoothness not tested", row["label"])
            continue
        refs = pd.concat(
            [
                neighbours["reference_integral_mb_mev"],
                pd.Series([row["reference_integral_mb_mev"]]),
            ]
        )
        if np.isfinite(refs.to_numpy(dtype=float)).all() and (refs > 0).all():
            values = neighbours["integral_mb_mev"] / neighbours["reference_integral_mb_mev"]
            value = row["integral_mb_mev"] / row["reference_integral_mb_mev"]
            margin = (
                SMOOTHNESS_SIGMAS * row["integral_std_mb_mev"] / row["reference_integral_mb_mev"]
            )
            out.loc[i, "smooth_quantity"] = "integral / TALYS"
        else:
            values, value = neighbours["integral_mb_mev"], row["integral_mb_mev"]
            margin = SMOOTHNESS_SIGMAS * float(row["integral_std_mb_mev"])
        lo, hi = float(values.min()), float(values.max())
        out.loc[i, ["neighbour_lo", "neighbour_hi"]] = [lo, hi]
        ok = lo - margin <= value <= hi + margin
        out.loc[i, "ok_smooth"] = ok
        if not ok:
            log.warning(
                "{}: {} {:.3g} outside its measured neighbours' range [{:.3g}, {:.3g}] "
                "+- {:.3g} (3 x ensemble spread)",
                row["label"],
                out.loc[i, "smooth_quantity"],
                value,
                lo,
                hi,
                margin,
            )
    return out


# --------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------


def predict_from_file(
    config_path: Path,
    data_config: DataConfig,
    out_root: Path = Path("predictions"),
    *,
    seeds: list[int],
    jobs: int = 1,
) -> Path:
    """``nnxs predict``: ensemble refit, grid predictions, checks and plots; returns the dir."""
    config = load_run_config(config_path)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_root / f"{config.name}_{stamp}"
    out_dir.mkdir(parents=True)
    sink = log.add(out_dir / "run.log", level="DEBUG", encoding="utf-8")
    try:
        with log_stage("predict", model=config.name):
            (out_dir / "config.toml").write_text(dump_toml(config), encoding="utf-8")
            state = seed_everything(config.seed)
            info = provenance(config, data_config, asdict(state)) | {"ensemble_seeds": seeds}
            (out_dir / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
            targets = pd.read_parquet(data_config.paths.processed / "targets.parquet")
            lanthanides = targets[targets["is_lanthanide"]]
            grid = build_grid(data_config, lanthanides)
            members = [replace(config, seed=s) for s in seeds]
            if jobs > 1:
                context = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
                    futures = [
                        pool.submit(_member_in_worker, m, data_config, grid, out_dir)
                        for m in members
                    ]
                    preds = [f.result() for f in futures]
            else:
                preds = [fit_member(m, data_config, grid, out_dir) for m in members]
            result = grid.copy()
            for seed, pred in zip(seeds, preds, strict=True):
                result[f"pred_seed{seed}_mb"] = pred["pred_mb"].to_numpy()
            stacked = np.vstack([p["pred_mb"].to_numpy() for p in preds])
            result["pred_mean_mb"] = stacked.mean(axis=0)
            result["pred_std_mb"] = stacked.std(axis=0, ddof=1) if len(seeds) > 1 else 0.0
            if all("pred_sd" in p for p in preds):
                result = result.assign(**predictive_band(preds))
            keep = [
                c
                for c in result.columns
                if c in {"z", "a", "nucleus", "energy_mev", "has_data", "s_n", "s_2n"}
                or c.startswith(("pred_", "target_gdr", "target_s_"))
            ]
            result[keep].to_parquet(out_dir / "predictions.parquet", index=False)
            checks = nucleus_checks(result, talys_reference_integrals(data_config, result))
            checks.to_csv(out_dir / "checks.csv", index=False)
            _log_checks(checks)
            _plot_all(result, data_config, out_dir)
    finally:
        log.remove(sink)
    return out_dir


def _log_checks(checks: pd.DataFrame) -> None:
    flags = ["finite", "non_negative", "ok_trk", "ok_peak", "ok_threshold", "ok_smooth"]
    for flag in flags:
        bad = checks.loc[~checks[flag].astype(bool), "label"].tolist()
        if bad:
            log.warning("Check {} fails for {} nuclei: {}", flag, len(bad), ", ".join(bad))
        else:
            log.success("Check {} passes for all {} nuclei", flag, len(checks))


def _plot_all(result: pd.DataFrame, data_config: DataConfig, out_dir: Path) -> None:
    """sigma(E) with the ensemble band per nucleus; data and TALYS global where available."""
    points = load_points(data_config)
    talys_path = data_config.paths.processed / "talys" / "talys_xs.parquet"
    talys = pd.read_parquet(talys_path) if talys_path.is_file() else None
    for nucleus, grp in result.groupby("nucleus"):
        first = grp.iloc[0]
        z, a = int(first["z"]), int(first["a"])
        data = points[(points["z"] == z) & (points["a"] == a)]
        curve = None
        if talys is not None:
            sel = talys[(talys["variant"] == "global") & (talys["z"] == z) & (talys["a"] == a)]
            if not sel.empty:
                curve = sel.rename(columns={"xs_gn_mb": "xs_mb"})[["energy_mev", "xs_mb"]]
        fig = plots.plot_prediction(
            grp,
            f"{Nuclide(z, a).label} ({'measured' if first['has_data'] else 'no data'})",
            data=data if not data.empty else None,
            curve=curve,
            curve_label="TALYS global",
        )
        plots.save(fig, out_dir / "plots" / f"{nucleus}.png")
    log.info("Plots for {} nuclei written to {}", result["nucleus"].nunique(), out_dir / "plots")
