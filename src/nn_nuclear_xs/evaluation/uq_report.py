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

"""Phase 4 calibration report (plan 4.2 V&V gate, 4.3 item 3): ``reports/uq_calibration.md``.

Everything is computed from the run directories (``runs/``), never from memory:

* **Raw calibration** of every method on held-out nuclei: z = (y - mu) / sd_meas, where
  sd_meas is the sd of a *measurement* around mu (``MeasurementModel.measurement_sd`` with
  the run's own settings: predictive sd, statistical dy, a new data set's normalisation
  tau mu, floor). Nucleus-level coverage of the 68 / 95 % intervals and the
  nucleus-balanced Gaussian NLL, per window, averaged over seeds.
* **Recalibration of the ensemble, fitted on out-of-bag predictions** (plan 4.3, decision
  1 - the "bootstrap shortcut"): per outer fold, a variance temperature T and conformal
  scales q_68, q_95 are fitted on that fold's ``oob_predictions.parquet`` and applied to the
  fold's held-out nuclei. No information from the held-out nuclei is used.
* **Nested check** (``bbnn_ensemble_nested``, k-fold, seed 1): the same recalibration fitted
  on true inner folds; both are applied to the same outer predictions.
* **Uncertainty budget** per window: nucleus-balanced mean share of the measurement
  variance from the model error s^2, the epistemic spread, the normalisation (tau mu)^2
  and the statistical dy^2 + s0^2.
* **c_d posterior check** of the normalisation widths: z_d = log c_d / tau_d of the
  training data sets (mean over members) should have sd <= 1, ~1 for data sets with many
  points.
* **Decision rule** of plan §B: paired bootstrap over nuclei of the per-nucleus NLL and of
  the aggregate coverage error, each method against the ensemble on common seeds.
"""

import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.evaluation.calibration import (
    conformal_scale,
    fit_variance_temperature,
    half_width,
    nucleus_scores,
    quantile_interval,
    reliability_curve,
)
from nn_nuclear_xs.evaluation.report import RunIndex
from nn_nuclear_xs.models.data import TARGET_COLUMN
from nn_nuclear_xs.models.uq import MeasurementModel, statistical_uncertainty

LEVELS = (0.68, 0.95)
GATE_TOLERANCE = {0.68: 0.05, 0.95: 0.03}  # plan 4.2 V&V gate (nucleus level)
MIN_POINTS_CD = 10  # c_d check: data sets with at least this many training points
WINDOW_ALL = "all"
MISSING = "n/a"


@dataclass(frozen=True)
class Method:
    """A method in the report: run name, schemes, and whether it has OOB predictions."""

    label: str
    name: str
    schemes: tuple[str, ...]


METHODS = (
    Method("ensemble", "bbnn_ensemble", ("nucleus_kfold", "element_out", "experiment_out")),
    Method("ensemble, no random effect", "bbnn_ensemble_no_re", ("nucleus_kfold", "element_out")),
    Method("MC-dropout", "bbnn_mcdropout", ("nucleus_kfold", "element_out")),
    Method("last-layer Laplace", "bbnn_laplace", ("nucleus_kfold", "element_out")),
    Method("NUTS (2 x 32)", "bnn_nuts", ("nucleus_kfold",)),
)
REFERENCE = "bbnn_ensemble"


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------


def measurement_model(run_dir: Path) -> MeasurementModel:
    """Return the measurement model of a run, from its ``config.toml``."""
    with (run_dir / "config.toml").open("rb") as fh:
        params = tomllib.load(fh)["model"]["params"]
    return MeasurementModel(
        bool(params.get("random_effect", True)),
        float(params.get("tau_reference", 0.05)),
        float(params.get("tau_unnormalised", 0.15)),
        float(params.get("abs_floor_mb", 0.5)),
    )


def with_z(frame: pd.DataFrame, model: MeasurementModel) -> pd.DataFrame:
    """Add sd_meas, z and the variance components to a prediction frame."""
    out = frame.copy()
    mu = out["pred_mb"].to_numpy(dtype=np.float64)
    out["sd_meas"] = model.measurement_sd(out, mu, out["pred_sd"].to_numpy(dtype=np.float64))
    out["z"] = (out[TARGET_COLUMN].to_numpy(dtype=np.float64) - mu) / out["sd_meas"]
    dy = statistical_uncertainty(out) if model.random_effect else out["dy"].to_numpy()
    out["var_noise"] = np.asarray(dy) ** 2 + model.abs_floor_mb**2
    out["var_norm"] = (model.tau(out) * mu) ** 2
    model_sd = out["pred_sd_model"] if "pred_sd_model" in out else out["pred_sd"]
    out["var_model"] = model_sd**2
    out["var_epistemic"] = out["pred_sd_epistemic"] ** 2 if "pred_sd_epistemic" in out else 0.0
    return out


def load_run(run_dir: Path) -> pd.DataFrame:
    """Held-out predictions of a run with z scores."""
    pred = pd.read_parquet(run_dir / "predictions.parquet")
    return with_z(pred, measurement_model(run_dir))


# --------------------------------------------------------------------------------------
# calibration tables
# --------------------------------------------------------------------------------------


def coverage_table(frame: pd.DataFrame, z_col: str = "z") -> pd.DataFrame:
    """Per (nucleus, window) and (nucleus, 'all'): coverage at each level, NLL, points."""
    z = frame[z_col].to_numpy()
    base = pd.DataFrame(
        {
            "nucleus": frame["nucleus"].to_numpy(),
            "window": frame["window"].astype(str).to_numpy(),
            "nll": 0.5 * (np.log(2 * np.pi) + 2 * np.log(frame["sd_meas"].to_numpy()) + z**2),
        }
    )
    for level in LEVELS:
        base[f"cov_{round(100 * level)}"] = np.abs(z) <= half_width(level)
    both = pd.concat([base, base.assign(window=WINDOW_ALL)], ignore_index=True)
    agg = {c: (c, "mean") for c in ("nll", *[f"cov_{round(100 * lv)}" for lv in LEVELS])}
    return both.groupby(["nucleus", "window"]).agg(n_points=("nll", "size"), **agg).reset_index()


def summarise(per_nucleus: pd.DataFrame) -> pd.DataFrame:
    """Nucleus-level summary per window: mean coverage and mean NLL over nuclei."""
    cols = ["nll", *[f"cov_{round(100 * lv)}" for lv in LEVELS]]
    out = per_nucleus.groupby("window")[cols].mean()
    out["n_nuclei"] = per_nucleus.groupby("window")["nucleus"].nunique()
    return out.reset_index()


def seed_averaged_coverage(frames: dict[int, pd.DataFrame], z_col: str = "z") -> pd.DataFrame:
    """Per-(nucleus, window) coverage and NLL averaged over seeds."""
    tables = [coverage_table(f, z_col).assign(seed=s) for s, f in frames.items()]
    stacked = pd.concat(tables, ignore_index=True)
    cols = ["n_points", "nll", *[f"cov_{round(100 * lv)}" for lv in LEVELS]]
    return stacked.groupby(["nucleus", "window"], as_index=False)[cols].mean()


# --------------------------------------------------------------------------------------
# recalibration on out-of-bag (or nested inner) predictions
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Recalibration:
    """Per-fold temperature and conformal scales, fitted on calibration predictions."""

    temperature: float
    conformal: dict[float, float]
    quantile: dict[float, tuple[float, float]] = field(default_factory=dict)


def fit_recalibration(calibration: pd.DataFrame) -> Recalibration:
    """T and conformal scales from calibration rows that carry ``nucleus`` and ``z``."""
    t = fit_variance_temperature(calibration["nucleus"], calibration["z"])
    q = {
        level: conformal_scale(
            nucleus_scores(calibration["nucleus"], calibration["z"], 1 - level), 1 - level
        )
        for level in LEVELS
    }
    quant = {
        level: quantile_interval(calibration["nucleus"], calibration["z"], level)
        for level in LEVELS
    }
    return Recalibration(t, q, quant)


def apply_recalibration(held: pd.DataFrame, recal: dict[str, Recalibration]) -> pd.DataFrame:
    """Add z_temp (z / T_fold) and conformal coverage columns to held-out rows."""
    out = held.copy()
    temp = out["fold"].map({f: r.temperature for f, r in recal.items()})
    out["z_temp"] = out["z"] / temp
    for level in LEVELS:
        q = out["fold"].map({f: r.conformal[level] for f, r in recal.items()})
        # coverage of the conformal interval mu +/- q sd_meas, expressed as a z for reuse
        out[f"z_conf_{round(100 * level)}"] = out["z"] * half_width(level) / q
        # quantile recalibration: covered iff lo <= z <= hi; mapped onto +-half_width so
        # the coverage code can be reused (z_q in [-h, h] <=> z in [lo, hi])
        if not all(level in r.quantile for r in recal.values()):
            continue  # no quantile recalibration fitted (e.g. hand-made Recalibration)
        lo = out["fold"].map({f: r.quantile[level][0] for f, r in recal.items()})
        hi = out["fold"].map({f: r.quantile[level][1] for f, r in recal.items()})
        h = half_width(level)
        mid, half = (hi + lo) / 2, (hi - lo) / 2
        out[f"z_quant_{round(100 * level)}"] = (out["z"] - mid) * h / half
    return out


def oob_recalibration(run_dir: Path, model: MeasurementModel) -> dict[str, Recalibration]:
    """Per outer fold: recalibration fitted on that fold's out-of-bag predictions."""
    out = {}
    for fold_dir in sorted((run_dir / "model").iterdir()):
        path = fold_dir / "oob_predictions.parquet"
        if path.is_file():
            out[fold_dir.name] = fit_recalibration(with_z(pd.read_parquet(path), model))
    return out


def nested_recalibration(run_dir: Path, model: MeasurementModel) -> dict[str, Recalibration]:
    """Per outer fold: recalibration fitted on the true inner-fold predictions."""
    out = {}
    for fold_dir in sorted((run_dir / "model").iterdir()):
        path = fold_dir / "inner_predictions.parquet"
        if path.is_file():
            out[fold_dir.name] = fit_recalibration(with_z(pd.read_parquet(path), model))
    return out


def recalibrated_coverage(held: pd.DataFrame) -> pd.DataFrame:
    """Nucleus-level coverage ('all' window) after temperature and after conformal."""
    rows = []
    per_t = coverage_table(held.assign(z=held["z_temp"]))
    for level in LEVELS:
        key = f"cov_{round(100 * level)}"
        conf = coverage_table(held.assign(z=held[f"z_conf_{round(100 * level)}"]))
        frac = conf[conf["window"] == WINDOW_ALL]
        quant_col = f"z_quant_{round(100 * level)}"
        quant = coverage_table(held.assign(z=held.get(quant_col, np.nan)))
        rows.append(
            {
                "level": level,
                "temperature": float(per_t.loc[per_t["window"] == WINDOW_ALL, key].mean()),
                "conformal": float(frac[key].mean()),
                "conformal_nuclei_covered": float((frac[key] >= level).mean()),
                "quantile": (
                    float(quant.loc[quant["window"] == WINDOW_ALL, key].mean())
                    if quant_col in held
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# budget and c_d check
# --------------------------------------------------------------------------------------


def uncertainty_budget(frame: pd.DataFrame) -> pd.DataFrame:
    """Nucleus-balanced mean share of each variance component, per window."""
    parts = ["var_model", "var_epistemic", "var_norm", "var_noise"]
    total = frame[parts].sum(axis=1)
    shares = (
        frame[parts]
        .div(total, axis=0)
        .assign(nucleus=frame["nucleus"], window=frame["window"].astype(str))
    )
    both = pd.concat([shares, shares.assign(window=WINDOW_ALL)], ignore_index=True)
    per_nucleus = both.groupby(["window", "nucleus"])[parts].mean()
    return per_nucleus.groupby("window").mean().reset_index()


def dataset_factor_check(run_dir: Path, points: pd.DataFrame) -> pd.DataFrame:
    """Return sd(z_d), z_d = log c_d / tau_d, by normalisation status (mean over members)."""
    model = measurement_model(run_dir)
    if not model.random_effect:
        return pd.DataFrame()
    first = points.groupby("dataset_id").head(1).set_index("dataset_id")
    tau = pd.Series(model.tau(first.reset_index()), index=first.index)
    counts = points.groupby("dataset_id").size()
    rows = []
    for fold_dir in sorted((run_dir / "model").iterdir()):
        files = sorted(fold_dir.glob("m*/dataset_factors.csv"))
        if not files:
            continue
        logs = pd.concat(
            [np.log(pd.read_csv(f, index_col="dataset_id")["c_d"]) for f in files], axis=1
        ).mean(axis=1)
        frame = pd.DataFrame({"log_c": logs})
        frame["tau"] = tau.reindex(frame.index)
        frame["status"] = first["norm_status"].reindex(frame.index)
        frame["n_points"] = counts.reindex(frame.index)
        rows.append(frame.assign(fold=fold_dir.name))
    if not rows:
        return pd.DataFrame()
    all_rows = pd.concat(rows)
    big = all_rows[all_rows["n_points"] >= MIN_POINTS_CD].copy()
    big["z"] = big["log_c"] / big["tau"]
    return (
        big.groupby("status")
        .agg(
            n=("z", "size"),
            sd_z=("z", "std"),
            sd_log_c=("log_c", "std"),
            median_tau=("tau", "median"),
        )
        .reset_index()
    )


# --------------------------------------------------------------------------------------
# decision rule (plan §B)
# --------------------------------------------------------------------------------------


def paired_decision(
    ref: pd.DataFrame, other: pd.DataFrame, n_boot: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap over common nuclei ('all' window): NLL and coverage error.

    Returns the mean NLL difference (other - ref) with a 95 % interval, and the
    difference in aggregate coverage error sum_level |coverage - level| (other - ref).
    """
    a = ref[ref["window"] == WINDOW_ALL].set_index("nucleus")
    b = other[other["window"] == WINDOW_ALL].set_index("nucleus")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    d_nll = (b["nll"] - a["nll"]).to_numpy()
    boot_nll = d_nll[idx].mean(axis=1)

    def cov_err(t: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        err = np.zeros(rows.shape[0])
        for level in LEVELS:
            vals = t[f"cov_{round(100 * level)}"].to_numpy()[rows].mean(axis=1)
            err += np.abs(vals - level)
        return err

    boot_cov = cov_err(b, idx) - cov_err(a, idx)
    full = np.arange(len(common))[None, :]
    return {
        "n_nuclei": len(common),
        "d_nll": float(d_nll.mean()),
        "d_nll_lo": float(np.quantile(boot_nll, 0.025)),
        "d_nll_hi": float(np.quantile(boot_nll, 0.975)),
        "d_cov_err": float((cov_err(b, full) - cov_err(a, full))[0]),
        "d_cov_err_lo": float(np.quantile(boot_cov, 0.025)),
        "d_cov_err_hi": float(np.quantile(boot_cov, 0.975)),
    }


# --------------------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------------------


def _fmt(x: float, digits: int = 3) -> str:
    return MISSING if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _reliability_figure(curves: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="ideal")
    for label, curve in curves.items():
        ax.plot(curve["nominal"], curve["observed"], marker="o", ms=3, label=label)
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("observed coverage (nucleus level)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_uq_report(  # noqa: C901, PLR0912, PLR0915 - one linear report
    runs_root: Path = Path("runs"),
    out: Path = Path("reports/uq_calibration.md"),
    points_path: Path = Path("data/processed/bbnn_points.parquet"),
) -> Path:
    """Write the Markdown report, its CSV tables and reliability figures; return the path."""
    index = RunIndex.scan(runs_root)
    lines = [
        "# Phase 4: calibration of predictive uncertainties",
        "",
        (
            "Generated by `uv run nnxs uq-report` from the run directories; see "
            "`evaluation/uq_report.py` for every definition. Coverage is **nucleus level** "
            "(each held-out nucleus counts once: the mean over nuclei of its fraction of "
            "covered points); NLL is the nucleus-balanced Gaussian NLL of a *measurement* "
            "(predictive sd, statistical dy, a new data set's normalisation τμ and the "
            "0.5 mb floor)."
        ),
        "",
        (
            "**Recalibration uses the bootstrap (out-of-bag) shortcut** (plan 4.3, decision 1): "
            "the temperature and conformal scales of each outer fold are fitted on that fold's "
            "out-of-bag ensemble predictions (each training nucleus predicted by the members "
            "whose bootstrap did not contain it, ~M/e of them), not on refitted inner folds. "
            "Known approximations: the OOB mixture has fewer members, and each member "
            "early-stops on its own OOB nuclei. Its effect is measured against true nested "
            "CV in the section 'Nested check'."
        ),
        "",
    ]
    csv_rows: list[pd.DataFrame] = []
    per_nucleus: dict[tuple[str, str], pd.DataFrame] = {}
    curves: dict[str, dict[str, pd.DataFrame]] = {}
    frames_by: dict[tuple[str, str], dict[int, pd.DataFrame]] = {}

    lines += ["## Raw calibration on held-out nuclei", ""]
    lines += [
        "| method | scheme | seeds | window | nuclei | cov 68 % | cov 95 % | NLL |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for method in METHODS:
        for scheme in method.schemes:
            runs = index.get(method.name, scheme)
            if not runs:
                lines.append(f"| {method.label} | {scheme} | 0 | n/a | n/a | n/a | n/a | n/a |")
                continue
            frames = {s: load_run(p) for s, p in sorted(runs.items())}
            frames_by[(method.name, scheme)] = frames
            table = seed_averaged_coverage(frames)
            per_nucleus[(method.name, scheme)] = table
            summary = summarise(table)
            for _, r in summary.iterrows():
                lines.append(
                    f"| {method.label} | {scheme} | {len(runs)} | {r['window']} | "
                    f"{int(r['n_nuclei'])} | {_fmt(r['cov_68'])} | {_fmt(r['cov_95'])} | "
                    f"{_fmt(r['nll'], 2)} |"
                )
            csv_rows.append(summary.assign(method=method.label, scheme=scheme, kind="raw"))
            pooled = pd.concat(frames.values(), ignore_index=True)
            curves.setdefault(scheme, {})[method.label] = reliability_curve(
                pooled["nucleus"], pooled["z"]
            )
    lines.append("")

    # ---- recalibration (ensemble, OOB) and the gate ----------------------------------
    lines += ["## Ensemble recalibrated on out-of-bag predictions (decision 1)", ""]
    lines += [
        (
            "| scheme | seed | median T | level | temperature cov | quantile cov | "
            "conformal cov | "
            "nuclei with ≥ level covered (conformal) |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    gate_rows = []
    recal_frames: dict[str, list[pd.DataFrame]] = {}
    for scheme in METHODS[0].schemes:
        for seed, run_dir in sorted(index.get(REFERENCE, scheme).items()):
            model = measurement_model(run_dir)
            recal = oob_recalibration(run_dir, model)
            if not recal:
                continue
            held = apply_recalibration(frames_by[(REFERENCE, scheme)][seed], recal)
            recal_frames.setdefault(scheme, []).append(held)
            cov = recalibrated_coverage(held)
            t_med = float(np.median([r.temperature for r in recal.values()]))
            for _, r in cov.iterrows():
                lines.append(
                    f"| {scheme} | {seed} | {_fmt(t_med, 2)} | {r['level']:.2f} | "
                    f"{_fmt(r['temperature'])} | {_fmt(r['quantile'])} | {_fmt(r['conformal'])} | "
                    f"{_fmt(r['conformal_nuclei_covered'])} |"
                )
            csv_rows.append(cov.assign(method="ensemble", scheme=scheme, seed=seed, kind="oob"))
    lines.append("")
    lines += [
        "### V&V gate (plan 4.2): nucleus-level coverage within ±5 % (68 %), ±3 % (95 %)",
        "",
    ]
    lines += ["| scheme | recalibration | cov 68 % | cov 95 % | gate |", "|---|---|---|---|---|"]
    for scheme, helds in recal_frames.items():
        pooled = pd.concat(helds, ignore_index=True)
        for name, column in (("temperature (OOB)", "z_temp"), ("none (raw)", "z")):
            table = seed_averaged_coverage({0: pooled.assign(z=pooled[column])})
            s = summarise(table).set_index("window").loc[WINDOW_ALL]
            ok = all(abs(s[f"cov_{round(100 * lv)}"] - lv) <= GATE_TOLERANCE[lv] for lv in LEVELS)
            gate_rows.append({"scheme": scheme, "recalibration": name, "pass": ok})
            lines.append(
                f"| {scheme} | {name} | {_fmt(s['cov_68'])} | {_fmt(s['cov_95'])} | "
                f"{'PASS' if ok else 'FAIL'} |"
            )
        # quantile recalibration: one z column per level
        cov = {}
        for lv in LEVELS:
            key = f"cov_{round(100 * lv)}"
            table = seed_averaged_coverage({0: pooled.assign(z=pooled[f"z_quant_{key[4:]}"])})
            cov[lv] = float(summarise(table).set_index("window").loc[WINDOW_ALL, key])
        ok = all(abs(cov[lv] - lv) <= GATE_TOLERANCE[lv] for lv in LEVELS)
        gate_rows.append({"scheme": scheme, "recalibration": "quantile (OOB)", "pass": ok})
        lines.append(
            f"| {scheme} | quantile (OOB) | {_fmt(cov[0.68])} | {_fmt(cov[0.95])} | "
            f"{'PASS' if ok else 'FAIL'} |"
        )
    lines.append("")

    # ---- nested check -----------------------------------------------------------------
    lines += ["## Nested check of the shortcut (nucleus k-fold, seed 1)", ""]
    nested_runs = index.get("bbnn_ensemble_nested", "nucleus_kfold")
    if nested_runs:
        run_dir = nested_runs[min(nested_runs)]
        model = measurement_model(run_dir)
        held = load_run(run_dir)
        lines += [
            "| fold | T (OOB) | T (nested) | q95 (OOB) | q95 (nested) |",
            "|---|---|---|---|---|",
        ]
        oob, nested = oob_recalibration(run_dir, model), nested_recalibration(run_dir, model)
        for fold in sorted(nested):
            lines.append(
                f"| {fold} | {_fmt(oob[fold].temperature, 2)} | "
                f"{_fmt(nested[fold].temperature, 2)} | {_fmt(oob[fold].conformal[0.95], 2)} | "
                f"{_fmt(nested[fold].conformal[0.95], 2)} |"
            )
        lines += [
            "",
            "| recalibration | level | temperature cov | quantile cov | conformal cov |",
            "|---|---|---|---|---|",
        ]
        for label, recal in (("OOB shortcut", oob), ("true nested", nested)):
            cov = recalibrated_coverage(apply_recalibration(held, recal))
            for _, r in cov.iterrows():
                lines.append(
                    f"| {label} | {r['level']:.2f} | {_fmt(r['temperature'])} | "
                    f"{_fmt(r['quantile'])} | {_fmt(r['conformal'])} |"
                )
            csv_rows.append(cov.assign(method="ensemble", scheme="nucleus_kfold", kind=label))
    else:
        lines.append("Not run yet (`scripts/phase4_runs.sh nested`).")
    lines.append("")

    # ---- budget -----------------------------------------------------------------------
    lines += ["## Uncertainty budget (ensemble, nucleus k-fold)", ""]
    frames = frames_by.get((REFERENCE, "nucleus_kfold"))
    if frames:
        budget = uncertainty_budget(pd.concat(frames.values(), ignore_index=True))
        lines += [
            "Nucleus-balanced mean share of the measurement variance.",
            "",
            "| window | model error s² | epistemic | normalisation (τμ)² | statistical + floor |",
            "|---|---|---|---|---|",
        ]
        for _, r in budget.iterrows():
            lines.append(
                f"| {r['window']} | {_fmt(r['var_model'], 2)} | {_fmt(r['var_epistemic'], 2)} | "
                f"{_fmt(r['var_norm'], 2)} | {_fmt(r['var_noise'], 2)} |"
            )
        csv_rows.append(budget.assign(kind="budget"))
    lines.append("")

    # ---- c_d check ----------------------------------------------------------------------
    lines += ["## Data-set factors against their prior widths (τ check)", ""]
    runs = index.get(REFERENCE, "nucleus_kfold")
    if runs and points_path.is_file():
        points = pd.read_parquet(points_path)
        check = dataset_factor_check(runs[min(runs)], points)
        lines += [
            (
                f"Training data sets with ≥ {MIN_POINTS_CD} points, all folds of seed "
                f"{min(runs)}; z = log c_d / τ_d (mean over members). Under the prior, "
                "sd(z) ≈ 1 for well-measured data sets; sd(z) ≫ 1 means τ is too narrow."
            ),
            "",
            "| status | data sets x folds | sd(z) | sd(log c_d) | median τ |",
            "|---|---|---|---|---|",
        ]
        for _, r in check.iterrows():
            lines.append(
                f"| {r['status']} | {int(r['n'])} | {_fmt(r['sd_z'], 2)} | "
                f"{_fmt(r['sd_log_c'], 3)} | {_fmt(r['median_tau'], 3)} |"
            )
        csv_rows.append(check.assign(kind="c_d_check"))
    lines.append("")

    # ---- decision ---------------------------------------------------------------------
    lines += [
        "## Decision rule (plan §B)",
        "",
        (
            "Paired bootstrap over common held-out nuclei ('all' window), method minus "
            "ensemble, on common seeds. A method replaces the ensemble only if it is better "
            "on **both** NLL (interval below 0) and coverage error (interval below 0)."
        ),
        "",
        "| method | scheme | nuclei | ΔNLL [95 % CI] | Δ coverage error [95 % CI] | wins |",
        "|---|---|---|---|---|---|",
    ]
    for method in METHODS[1:]:
        for scheme in method.schemes:
            other_frames = frames_by.get((method.name, scheme))
            ref_frames = frames_by.get((REFERENCE, scheme))
            if not other_frames or not ref_frames:
                continue
            seeds = sorted(set(other_frames) & set(ref_frames))
            if not seeds:
                continue
            ref = seed_averaged_coverage({s: ref_frames[s] for s in seeds})
            oth = seed_averaged_coverage({s: other_frames[s] for s in seeds})
            d = paired_decision(ref, oth)
            wins = d["d_nll_hi"] < 0 and d["d_cov_err_hi"] < 0
            lines.append(
                f"| {method.label} | {scheme} | {d['n_nuclei']} | {d['d_nll']:+.3f} "
                f"[{d['d_nll_lo']:+.3f}, {d['d_nll_hi']:+.3f}] | {d['d_cov_err']:+.3f} "
                f"[{d['d_cov_err_lo']:+.3f}, {d['d_cov_err_hi']:+.3f}] | "
                f"{'yes' if wins else 'no'} |"
            )
            csv_rows.append(
                pd.DataFrame([d]).assign(method=method.label, scheme=scheme, kind="decision")
            )
    lines.append("")

    # ---- NUTS diagnostics ----------------------------------------------------------------
    nuts_runs = index.get("bnn_nuts", "nucleus_kfold")
    if nuts_runs:
        lines += [
            "## NUTS diagnostics (T4.4)",
            "",
            "| fold | max R̂ | min ESS bulk | min ESS tail | divergences | accepted |",
            "|---|---|---|---|---|---|",
        ]
        run_dir = nuts_runs[min(nuts_runs)]
        for fold_dir in sorted((run_dir / "model").iterdir()):
            meta = json.loads((fold_dir / "nuts.json").read_text())
            d = meta["diagnostics"]
            lines.append(
                f"| {fold_dir.name} | {_fmt(d['max_rhat'], 4)} | {_fmt(d['min_ess_bulk'], 0)} | "
                f"{_fmt(d['min_ess_tail'], 0)} | {d['divergences']} | "
                f"{'yes' if d['accepted'] else '**no (rejected)**'} |"
            )
        lines.append("")

    # ---- figures ------------------------------------------------------------------------
    fig_dir = out.parent / "uq"
    for scheme, by_method in curves.items():
        path = fig_dir / f"reliability_{scheme}.png"
        _reliability_figure(by_method, path, f"Reliability, {scheme}")
        lines.append(f"![reliability {scheme}](uq/{path.name})")
    lines.append("")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    if csv_rows:
        pd.concat(csv_rows, ignore_index=True).to_csv(out.with_suffix(".csv"), index=False)
    log.info("UQ report written to {}", out)
    return out
