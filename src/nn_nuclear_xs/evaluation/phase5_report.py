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

"""Phase 5 report (plan 5, V&V gate): ``nnxs phase5-report`` -> ``reports/model_comparison.md``.

Everything is computed from the run directories and the built data:

1. **Base selection** for the error-correcting (residual) model, by a rule fixed before the
   results were seen and using *training nuclei only*: the out-of-bag (OOB) predictions of
   each residual ensemble (nucleus k-fold; every training nucleus predicted by the members
   that did not see it). Per candidate base, the nucleus-balanced NLL of a measurement and
   the ln-RMS on the common OOB points, averaged over outer folds and seeds; paired
   bootstrap over nuclei against the TALYS base. **Rule:** the base with the lowest mean
   OOB NLL is chosen; if its interval against the TALYS base includes 0, the TALYS base is
   kept (physics fallback, data-independent, the plan's primary model).
2. **The gate** (plan 5): every Phase 5 model against TALYS ``global`` on held-out nuclei,
   per window and scheme: mean and median per-nucleus difference of ln-RMS, bootstrap
   interval, Wilcoxon p. The residual model must beat TALYS in W1 or W3 (interval < 0).
3. **Accuracy against the Phase 3/4 models** (``bbnn_ensemble``, ``gbt_core``) likewise.
4. **Calibration** of the Phase 5 ensembles on held-out nuclei: raw, and recalibrated on
   OOB predictions (temperature, quantile; as ``reports/uq_calibration.md``).
5. **Size of the correction** g = ln(mu / base) per window on held-out points, next to the
   base's own ln-RMS against the data.
6. **Parametric model, GDR parameters** of held-out nuclei against the RIPL experimental
   SMLO fits (validation only, plan 5.2): mean and RMS difference, next to the same for
   the systematics the model starts from.
7. **LD-model study** (plan 5.3): TALYS ``global`` (ldmodel 1) and ``global_ld2..7``,
   ``global_egsm``, ``global_ld3_col``, ``global_ld{1,2}_egsmcol`` (same data-independent
   PSF) against reference-quality lanthanide data: per-nucleus ln-RMS and chi2/N in each
   window, paired bootstrap against ``global``, and the spread between models per window
   (physics expectation: largest in W1 and W4, small at the peak W3).
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import LANTHANIDES_Z, DataConfig
from nn_nuclear_xs.evaluation import noise_floor as nf
from nn_nuclear_xs.evaluation.metrics import bootstrap_ci, paired_comparison, per_nucleus_metrics
from nn_nuclear_xs.evaluation.report import RunIndex, seed_averaged
from nn_nuclear_xs.evaluation.uq_report import (
    LEVELS,
    WINDOW_ALL,
    apply_recalibration,
    coverage_table,
    measurement_model,
    oob_recalibration,
    seed_averaged_coverage,
    summarise,
    with_z,
)
from nn_nuclear_xs.models.data import TARGET_COLUMN

WINDOWS = ("W1_threshold", "W2_flank", "W3_peak", "W4_above_s2n", "all")
SCHEMES = ("nucleus_kfold", "element_out", "experiment_out")
TALYS_REFERENCE = "talys_global"
MIN_SIGNIFICANCE = 2.0


@dataclass(frozen=True)
class Candidate:
    """A residual model and the base it corrects."""

    name: str
    label: str


CANDIDATES = (
    Candidate("residual_talys_global", "TALYS global"),
    Candidate("residual_analytic", "analytic (SMLO-sys x P_n)"),
    Candidate("residual_gbt", "GBT, cross-fitted"),
    Candidate("residual_ensemble", "Phase 4 ensemble, OOB-stacked"),
)
PHASE5_MODELS = (
    *(c.name for c in CANDIDATES),
    "parametric_smlo",
    "residual_talys_global_core",
    "residual_talys_global_ncp",
    "residual_talys_global_nopen",
    "residual_talys_global_lam01",
    "residual_talys_global_lam1",
    "residual_talys_global_beta05",
)
# step A of the selection: TALYS base with lambda = 1, 0.1, 0 (strongest prior first)
PENALTY_LADDER = (
    "residual_talys_global_lam1",
    "residual_talys_global_lam01",
    "residual_talys_global_nopen",
)
LD_VARIANTS = (
    "global",
    "global_ld2",
    "global_ld3",
    "global_ld4",
    "global_ld5",
    "global_ld6",
    "global_ld7",
    "global_egsm",
    "global_ld3_col",
    "global_ld1_egsmcol",
    "global_ld2_egsmcol",
)


def _fmt(x: Any, digits: int = 3) -> str:  # noqa: ANN401 - numbers from pandas rows
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _signed(x: Any, digits: int = 3) -> str:  # noqa: ANN401 - numbers from pandas rows
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{digits}f}"


# --------------------------------------------------------------------------------------
# 1. base selection on out-of-bag predictions
# --------------------------------------------------------------------------------------


def oob_frame(run_dir: Path) -> pd.DataFrame:
    """All out-of-bag rows of a run (every outer fold) with z and the measurement sd."""
    model = measurement_model(run_dir)
    parts = [
        pd.read_parquet(path).assign(fold=path.parent.name)
        for path in sorted((run_dir / "model").glob("*/oob_predictions.parquet"))
    ]
    if not parts:
        return pd.DataFrame()
    return with_z(pd.concat(parts, ignore_index=True), model)


def oob_per_nucleus(frame: pd.DataFrame, keys: pd.Index | None) -> pd.DataFrame:
    """Per nucleus: NLL of a measurement and ln-RMS on the (common) OOB rows."""
    if keys is not None:
        idx = pd.MultiIndex.from_frame(frame[["dataset_id", "row", "fold"]])
        frame = frame[idx.isin(keys)]
    y, mu, dy = frame[TARGET_COLUMN], frame["pred_mb"], frame["dy"]
    usable = (y > MIN_SIGNIFICANCE * dy) & (mu > 0) & (y > 0)
    work = pd.DataFrame(
        {
            "nucleus": frame["nucleus"],
            "nll": 0.5 * (np.log(2 * np.pi) + 2 * np.log(frame["sd_meas"]) + frame["z"] ** 2),
            "ln2": np.where(
                usable, np.log(mu.where(usable, 1.0) / y.where(usable, 1.0)) ** 2, np.nan
            ),
        }
    )
    out = work.groupby("nucleus").agg(nll=("nll", "mean"), ln2=("ln2", "mean"))
    out["ln_rms"] = np.sqrt(out.pop("ln2"))
    return out


def oob_comparison(
    index: RunIndex, names: tuple[str, ...], reference: str, n_boot: int
) -> tuple[pd.DataFrame, list[int]]:
    """OOB NLL and ln-RMS per model on the OOB rows common to all, paired vs ``reference``.

    Per nucleus the metrics are averaged over outer folds and seeds (common seeds only).
    Returns one row per available model and the seeds used.
    """
    frames: dict[str, dict[int, pd.DataFrame]] = {}
    for name in names:
        loaded = {s: oob_frame(p) for s, p in index.get(name, "nucleus_kfold").items()}
        frames[name] = {s: f for s, f in loaded.items() if not f.empty}
    available = [n for n in names if frames[n]]
    if reference not in available:
        return pd.DataFrame(), []
    seeds = sorted(set.intersection(*(set(frames[n]) for n in available)))
    per: dict[str, pd.DataFrame] = {}
    for name in available:
        tables = []
        for seed in seeds:
            shared: pd.Index | None = None
            for other in available:
                f = frames[other][seed]
                k = pd.MultiIndex.from_frame(f[["dataset_id", "row", "fold"]])
                shared = k if shared is None else shared.intersection(k)
            tables.append(oob_per_nucleus(frames[name][seed], shared))
        per[name] = pd.concat(tables).groupby(level=0).mean()
    ref = per[reference]
    rows = []
    for name in available:
        table = per[name]
        common = ref.index.intersection(table.index)
        d = (table.loc[common, "nll"] - ref.loc[common, "nll"]).to_numpy()
        est, lo, hi = bootstrap_ci(d, n_boot=n_boot)
        rows.append(
            {
                "model": name,
                "nuclei": len(common),
                "oob_nll": float(table.loc[common, "nll"].mean()),
                "oob_ln_rms_median": float(table.loc[common, "ln_rms"].median()),
                "d_nll": est,
                "d_nll_lo": lo,
                "d_nll_hi": hi,
            }
        )
    return pd.DataFrame(rows), seeds


def _paired_nll_ci(index: RunIndex, a: str, b: str, n_boot: int) -> tuple[float, float, float]:
    """OOB NLL difference a - b with its bootstrap interval (common rows of the two)."""
    table, _ = oob_comparison(index, (b, a), b, n_boot)
    row = table.set_index("model").loc[a]
    return float(row["d_nll"]), float(row["d_nll_lo"]), float(row["d_nll_hi"])


def _oob_markdown(table: pd.DataFrame, labels: dict[str, str], ref_label: str) -> list[str]:
    lines = [
        f"| model | | nuclei | OOB NLL | median OOB ln-RMS | ΔNLL vs {ref_label} [95 % CI] |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| `{r['model']}` | {labels.get(r['model'], '')} | {r['nuclei']} | "
            f"{_fmt(r['oob_nll'])} | {_fmt(r['oob_ln_rms_median'])} | {_signed(r['d_nll'])} "
            f"[{_signed(r['d_nll_lo'])}, {_signed(r['d_nll_hi'])}] |"
        )
    return [*lines, ""]


def penalty_selection(index: RunIndex, n_boot: int) -> tuple[list[str], pd.DataFrame, str]:
    """Step A: the strength of the g -> 0 penalty (TALYS base), by the OOB rule.

    Candidates from strongest to weakest prior: lambda = 1, 0.1, 0. The lowest mean OOB NLL
    wins, unless its interval against the next stronger candidate includes 0, in which case
    that stronger one is taken (and the comparison repeats from there).
    """
    lines = ["## 1a. Strength of the prior on g (out-of-bag, TALYS base)", ""]
    table, seeds = oob_comparison(index, PENALTY_LADDER, PENALTY_LADDER[0], n_boot)
    if table.empty:
        return [*lines, "Not available.", ""], table, PENALTY_LADDER[0]
    available = [n for n in PENALTY_LADDER if n in set(table["model"])]
    nll = table.set_index("model")["oob_nll"]
    chosen = str(nll.idxmin())
    while chosen != available[0]:
        stronger = available[available.index(chosen) - 1]
        _, _, hi = _paired_nll_ci(index, chosen, stronger, n_boot)
        if hi < 0:
            break
        chosen = stronger
    labels = {n: f"λ = {lam}" for n, lam in zip(PENALTY_LADDER, (1.0, 0.1, 0.0), strict=True)}
    lines += [
        (
            f"Seeds {', '.join(map(str, seeds))}. Rule (fixed before the numbers were seen): "
            "lowest OOB NLL, unless its interval against the next stronger penalty includes 0."
        ),
        "",
        *_oob_markdown(table, labels, "λ = 1"),
        f"**Chosen: `{chosen}`.**",
        "",
    ]
    return lines, table.assign(chosen=chosen, kind_detail="penalty"), chosen


def base_selection(index: RunIndex, n_boot: int) -> tuple[list[str], pd.DataFrame, str]:
    """Step B: the base, at the chosen penalty (see the module doc, item 1)."""
    names = tuple(c.name for c in CANDIDATES)
    table, seeds = oob_comparison(index, names, CANDIDATES[0].name, n_boot)
    lines = ["## 1b. Base selection (out-of-bag, training nuclei only; rule fixed in advance)", ""]
    if table.empty:
        lines += ["Not available: the residual runs on nucleus k-fold are missing.", ""]
        return lines, table, CANDIDATES[0].name
    best = table.sort_values("oob_nll").iloc[0]
    chosen = (
        str(best["model"])
        if best["model"] == CANDIDATES[0].name or best["d_nll_hi"] < 0
        else CANDIDATES[0].name
    )
    labels = {c.name: c.label for c in CANDIDATES}
    lines += [
        (
            f"Seeds {', '.join(map(str, seeds))}; OOB rows common to all candidates. Rule: the "
            "lowest mean OOB NLL wins, unless its interval against the TALYS base includes 0 "
            "(then the TALYS base is kept)."
        ),
        "",
        *_oob_markdown(table, labels, "TALYS base"),
        f"**Chosen base: `{chosen}`.**",
        "",
    ]
    return lines, table.assign(chosen=chosen, kind_detail="base"), chosen


# --------------------------------------------------------------------------------------
# 2-3. paired accuracy
# --------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------
# nested selection (independent review, issue 1): Steps A and B inside each outer fold
# --------------------------------------------------------------------------------------

LAMBDA_TO_MODEL = {  # chosen prior strength (Step A) -> the model run scored if the base is TALYS
    "residual_talys_global_lam1": "residual_talys_global_lam1",
    "residual_talys_global_lam01": "residual_talys_global_lam01",
    "residual_talys_global_nopen": "residual_talys_global",
}


def _fold_nll(frames: dict[str, pd.DataFrame], fold: str) -> dict[str, pd.DataFrame]:
    """Per-nucleus OOB NLL of each model on the OOB rows of ``fold`` common to all of them."""
    sub = {n: f[f["fold"] == fold] for n, f in frames.items()}
    shared: pd.Index | None = None
    for f in sub.values():
        k = pd.MultiIndex.from_frame(f[["dataset_id", "row", "fold"]])
        shared = k if shared is None else shared.intersection(k)
    return {n: oob_per_nucleus(f, shared) for n, f in sub.items()}


def _d_hi(a: pd.DataFrame, b: pd.DataFrame, n_boot: int) -> tuple[float, float]:
    """Mean NLL difference a - b over common nuclei and the upper end of its interval."""
    common = a.index.intersection(b.index)
    est, _, hi = bootstrap_ci(
        (a.loc[common, "nll"] - b.loc[common, "nll"]).to_numpy(), n_boot=n_boot
    )
    return est, hi


def _select_in_fold(frames: dict[str, pd.DataFrame], fold: str, n_boot: int) -> tuple[str, str]:
    """Apply the pre-declared Steps A and B to one outer fold's OOB rows only.

    Returns (chosen prior strength, model run to score for the fold's held-out nuclei).
    """
    ladder = [n for n in PENALTY_LADDER if n in frames]
    per = _fold_nll({n: frames[n] for n in ladder}, fold)
    chosen = min(ladder, key=lambda n: float(per[n]["nll"].mean()))
    while chosen != ladder[0]:
        stronger = ladder[ladder.index(chosen) - 1]
        _, hi = _d_hi(per[chosen], per[stronger], n_boot)
        if hi < 0:
            break
        chosen = stronger
    model = LAMBDA_TO_MODEL[chosen]
    bases = [c.name for c in CANDIDATES if c.name in frames]
    if chosen == PENALTY_LADDER[-1] and len(bases) > 1:  # bases exist only at lambda = 0
        per_b = _fold_nll({n: frames[n] for n in bases}, fold)
        best = min(bases, key=lambda n: float(per_b[n]["nll"].mean()))
        if best != CANDIDATES[0].name:
            _, hi = _d_hi(per_b[best], per_b[CANDIDATES[0].name], n_boot)
            model = best if hi < 0 else CANDIDATES[0].name
    return chosen, model


def nested_selection(index: RunIndex, n_boot: int) -> tuple[list[str], pd.DataFrame]:
    """Make Steps A and B inside every outer fold of every seed, and score the result.

    The headline selection (sections 1a, 1b) pools the OOB rows of all outer folds, so a
    nucleus that is a test nucleus in one fold also informs the choice through its OOB rows in
    the other folds. Here each fold chooses from its own OOB rows (training nuclei of that
    fold only), and the fold's test nuclei are scored with that fold's choice.
    """
    names = (*PENALTY_LADDER, *(c.name for c in CANDIDATES))
    seeds = sorted(set.intersection(*(set(index.get(n, "nucleus_kfold")) for n in PENALTY_LADDER)))
    lines = ["## 1c. Nested selection (Steps A and B inside each outer fold)", ""]
    if not seeds or not index.get(TALYS_REFERENCE, "nucleus_kfold"):
        return [*lines, "Not available.", ""], pd.DataFrame()
    choices = []
    per_seed = []
    for seed in seeds:
        frames = {}
        for n in names:
            run = index.get(n, "nucleus_kfold").get(seed)
            if run is not None:
                f = oob_frame(run)
                if not f.empty:
                    frames[n] = f
        fold_of = (
            pd.read_parquet(
                index.get(CANDIDATES[0].name, "nucleus_kfold")[seed] / "predictions.parquet",
                columns=["nucleus", "fold"],
            )
            .drop_duplicates("nucleus")
            .set_index("nucleus")["fold"]
        )
        parts = []
        for fold in sorted(fold_of.unique()):
            lam, model = _select_in_fold(frames, fold, n_boot)
            choices.append({"seed": seed, "fold": fold, "lambda": lam, "model": model})
            metrics = pd.read_csv(
                index.get(model, "nucleus_kfold")[seed] / "metrics_per_nucleus.csv"
            )
            test = set(fold_of[fold_of == fold].index)
            parts.append(metrics[metrics["nucleus"].isin(test)])
        per_seed.append(pd.concat(parts).assign(seed=seed))
    stacked = pd.concat(per_seed)
    numeric = [c for c in stacked.columns if c not in {"nucleus", "window", "seed"}]
    nested = stacked.groupby(["nucleus", "window"], as_index=False)[numeric].mean()
    ref, _ = seed_averaged(index.get(TALYS_REFERENCE, "nucleus_kfold"))
    chosen = pd.DataFrame(choices)
    counts = chosen.value_counts(["lambda", "model"]).rename("folds").reset_index()
    rows = []
    for window in WINDOWS:
        pc = paired_comparison(nested, ref, "ln_rms", window, n_boot=n_boot)
        rows.append(
            {
                "window": window,
                "n": pc.n_nuclei,
                "median_model": float(nested.loc[nested["window"] == window, "ln_rms"].median()),
                "d_mean": pc.mean_difference,
                "d_lo": pc.ci_low,
                "d_hi": pc.ci_high,
            }
        )
    gate_rows = pd.DataFrame(rows)
    lines += [
        (
            f"Seeds {', '.join(map(str, seeds))}, 5 outer folds each: every fold applies the "
            "Step A and Step B rules to its own out-of-bag rows (its training nuclei only); "
            "its held-out nuclei are scored with that fold's choice."
        ),
        "",
        "| chosen prior | scored model | folds |",
        "|---|---|---|",
        *(
            f"| `{r['lambda']}` | `{r['model']}` | {r['folds']} |"
            for r in counts.to_dict("records")
        ),
        "",
        "Nested model against TALYS `global` (nucleus k-fold, held-out nuclei):",
        "",
        "| window | nuclei | median ln-RMS | Δ mean [95 % CI] |",
        "|---|---|---|---|",
        *(
            f"| {r['window']} | {r['n']} | {_fmt(r['median_model'])} | {_signed(r['d_mean'])} "
            f"[{_signed(r['d_lo'])}, {_signed(r['d_hi'])}] |"
            for r in gate_rows.to_dict("records")
        ),
        "",
    ]
    out = pd.concat(
        [chosen.assign(kind="nested_choice"), gate_rows.assign(kind="nested_vs_talys")],
        ignore_index=True,
    )
    return lines, out


def paired_rows(
    index: RunIndex, models: tuple[str, ...], reference: str, scheme: str, n_boot: int
) -> pd.DataFrame:
    """Paired ln-RMS differences (model - reference) per window, on common seeds' averages."""
    ref_runs = index.get(reference, scheme)
    if not ref_runs:
        return pd.DataFrame()
    ref, _ = seed_averaged(ref_runs)
    rows = []
    for name in models:
        runs = index.get(name, scheme)
        if not runs or name == reference:
            continue
        table, _ = seed_averaged(runs)
        for window in WINDOWS:
            pc = paired_comparison(table, ref, "ln_rms", window, n_boot=n_boot)
            merged = table[table["window"] == window].merge(
                ref[ref["window"] == window], on=["nucleus", "window"], suffixes=("_a", "_b")
            )
            diff = (merged["ln_rms_a"] - merged["ln_rms_b"]).dropna()
            rows.append(
                {
                    "scheme": scheme,
                    "model": name,
                    "reference": reference,
                    "seeds": len(runs),
                    "window": window,
                    "n": pc.n_nuclei,
                    "median_model": float(table.loc[table["window"] == window, "ln_rms"].median()),
                    "median_reference": float(ref.loc[ref["window"] == window, "ln_rms"].median()),
                    "d_mean": pc.mean_difference,
                    "d_lo": pc.ci_low,
                    "d_hi": pc.ci_high,
                    "d_median": float(diff.median()) if len(diff) else np.nan,
                    "p": pc.wilcoxon_p,
                }
            )
    return pd.DataFrame(rows)


def _verdict(r: pd.Series) -> str:
    if r["d_hi"] < 0:
        return "**better**"
    if r["d_lo"] > 0:
        return "worse"
    return "n.s."


def paired_markdown(table: pd.DataFrame) -> list[str]:
    """One Markdown table: rows = model x window."""
    if table.empty:
        return ["No runs.", ""]
    lines = [
        (
            "| model | seeds | window | nuclei | median ln-RMS (model / ref) | "
            "Δ mean [95 % CI] | Δ median | p | verdict |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| `{r['model']}` | {r['seeds']} | {r['window']} | {r['n']} | "
            f"{_fmt(r['median_model'])} / {_fmt(r['median_reference'])} | {_signed(r['d_mean'])} "
            f"[{_signed(r['d_lo'])}, {_signed(r['d_hi'])}] | {_signed(r['d_median'])} | "
            f"{_fmt(r['p'], 4)} | {_verdict(r)} |"
        )
    return [*lines, ""]


def gate(table: pd.DataFrame, model: str) -> dict[str, bool]:
    """Per scheme: whether ``model`` beats the reference in W1 or W3 (interval below 0)."""
    out = {}
    for scheme, grp in table[table["model"] == model].groupby("scheme"):
        sel = grp[grp["window"].isin(["W1_threshold", "W3_peak"])]
        out[str(scheme)] = bool((sel["d_hi"] < 0).any())
    return out


# --------------------------------------------------------------------------------------
# 4. calibration
# --------------------------------------------------------------------------------------


def calibration_rows(index: RunIndex, models: tuple[str, ...]) -> pd.DataFrame:
    """Nucleus-level coverage (raw, OOB temperature, OOB quantile) and NLL per model/scheme."""
    rows = []
    for name in models:
        for scheme in SCHEMES:
            runs = index.get(name, scheme)
            if not runs:
                continue
            helds = []
            for _seed, run_dir in sorted(runs.items()):
                pred = pd.read_parquet(run_dir / "predictions.parquet")
                if "pred_sd" not in pred:
                    break
                held = with_z(pred, measurement_model(run_dir))
                recal = oob_recalibration(run_dir, measurement_model(run_dir))
                helds.append(apply_recalibration(held, recal) if recal else held)
            if not helds:
                continue
            pooled = pd.concat(helds, ignore_index=True)
            raw = summarise(seed_averaged_coverage({0: pooled})).set_index("window")
            row = {
                "model": name,
                "scheme": scheme,
                "seeds": len(helds),
                "nll": float(raw.loc[WINDOW_ALL, "nll"]),
                "raw_68": float(raw.loc[WINDOW_ALL, "cov_68"]),
                "raw_95": float(raw.loc[WINDOW_ALL, "cov_95"]),
            }
            for kind, col in (("temp", "z_temp"), ("quant", "z_quant")):
                for level in LEVELS:
                    key = f"cov_{round(100 * level)}"
                    column = col if kind == "temp" else f"{col}_{key[4:]}"
                    if column not in pooled:
                        row[f"{kind}_{key[4:]}"] = np.nan
                        continue
                    table = coverage_table(pooled.assign(z=pooled[column]))
                    row[f"{kind}_{key[4:]}"] = float(
                        table.loc[table["window"] == WINDOW_ALL, key].mean()
                    )
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 5. correction size
# --------------------------------------------------------------------------------------


def correction_rows(index: RunIndex) -> pd.DataFrame:
    """Per residual model and window: RMS of g = ln(mu/base) and the base's ln-RMS vs data."""
    rows = []
    for cand in CANDIDATES:
        runs = index.get(cand.name, "nucleus_kfold")
        if not runs:
            continue
        pred = pd.concat(
            [pd.read_parquet(p / "predictions.parquet") for p in runs.values()], ignore_index=True
        )
        ok = (pred["pred_mb"] > 0) & (pred["base_mb"] > 0)
        pred = pred[ok].assign(g=np.log(pred.loc[ok, "pred_mb"] / pred.loc[ok, "base_mb"]))
        base_metrics = per_nucleus_metrics(pred, "base_mb", min_significance=MIN_SIGNIFICANCE)
        for window in WINDOWS:
            sel = pred if window == "all" else pred[pred["window"] == window]
            per_n = sel.groupby("nucleus")["g"].apply(lambda v: float(np.sqrt(np.mean(v**2))))
            bm = base_metrics[base_metrics["window"] == window]["ln_rms"]
            rows.append(
                {
                    "model": cand.name,
                    "window": window,
                    "median_rms_g": float(per_n.median()),
                    "median_mean_g": float(sel.groupby("nucleus")["g"].mean().median()),
                    "median_base_ln_rms": float(bm.median()),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 6. parametric GDR parameters against RIPL experimental fits
# --------------------------------------------------------------------------------------


def gdr_validation(index: RunIndex, data_config: DataConfig) -> pd.DataFrame:
    """Held-out fitted (E, Gamma, sigma_peak) vs RIPL experimental SMLO fits (and sys vs exp)."""
    runs = index.get("parametric_smlo", "nucleus_kfold")
    if not runs:
        return pd.DataFrame()
    from nn_nuclear_xs.sources.ripl import load_gdr_experimental  # noqa: PLC0415

    exp = load_gdr_experimental(data_config)
    exp = exp.assign(nucleus=exp["z"].astype(str) + "-" + exp["a"].astype(str)).set_index(
        "nucleus"
    )
    cols = [
        "nucleus",
        "target_gdr_s2",
        *(f"par_{p}" for p in ("e1", "w1", "sig1", "e2", "w2", "sig2")),
    ]
    sys_cols = [
        "target_gdr_e1",
        "target_gdr_w1",
        "target_gdr_sig1",
        "target_gdr_e2",
        "target_gdr_w2",
        "target_gdr_sig2",
    ]
    fitted = (
        pd.concat(
            [
                pd.read_parquet(p / "predictions.parquet", columns=cols + sys_cols)
                for p in runs.values()
            ]
        )
        .groupby("nucleus")
        .mean()
    )
    common = fitted.index.intersection(exp.index)
    # Compare a component only where the experimental fit and the systematics agree on the
    # number of components: otherwise "component 1" holds S = 1.2 TRK in one table and
    # ~0.4 TRK in the other (CSp = 2 S / (pi W) TRK in both; RIPL-4 readme), and the
    # difference measures the deformation classification, not the fitted parameters.
    exp_two = pd.to_numeric(exp.loc[common, "Er2"], errors="coerce").fillna(0) > 0
    sys_two = fitted.loc[common, "target_gdr_s2"] > 0
    same_shape = exp_two == sys_two
    rows = []
    pairs = (("E1", "e1", "Er1"), ("Gamma1", "w1", "Wr1"), ("sigma1", "sig1", "CSp1"))
    pairs += (("E2", "e2", "Er2"), ("Gamma2", "w2", "Wr2"), ("sigma2", "sig2", "CSp2"))
    for label, par, exp_col in pairs:
        e = pd.to_numeric(exp.loc[common, exp_col], errors="coerce")
        f = fitted.loc[common, f"par_{par}"]
        s = fitted.loc[common, f"target_gdr_{par}"]
        deformed = (fitted.loc[common, "target_gdr_s2"] > 0) | (par[-1] == "1")
        ok = e.notna() & deformed & (e > 0) & same_shape
        if not ok.any():
            continue
        rel = par.startswith(("w", "sig"))
        diff_f = (np.log(f[ok] / e[ok])) if rel else (f[ok] - e[ok])
        diff_s = (np.log(s[ok] / e[ok])) if rel else (s[ok] - e[ok])
        rows.append(
            {
                "parameter": label,
                "unit": "ln ratio" if rel else "MeV",
                "nuclei": int(ok.sum()),
                "model_mean": float(diff_f.mean()),
                "model_rms": float(np.sqrt(np.mean(diff_f**2))),
                "sys_mean": float(diff_s.mean()),
                "sys_rms": float(np.sqrt(np.mean(diff_s**2))),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 7. LD-model study
# --------------------------------------------------------------------------------------


def ld_study(data_config: DataConfig, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-variant per-nucleus metrics on reference-quality lanthanide points, and paired Δ."""
    from nn_nuclear_xs.models.data import build_training_table, load_points  # noqa: PLC0415
    from nn_nuclear_xs.models.talys_baseline import load_talys_xs, talys_at_points  # noqa: PLC0415

    table = build_training_table(
        load_points(data_config),
        feature_set="core",
        point_filter="reference_quality",
        allow_leaky=False,
        config=data_config,
    )
    frame = table.frame[table.frame["z"].between(*LANTHANIDES_Z)].reset_index(drop=True)
    talys_xs = load_talys_xs(data_config)
    per_variant = {}
    for variant in LD_VARIANTS:
        available = set(
            map(
                tuple,
                talys_xs.loc[talys_xs["variant"] == variant, ["z", "a"]]
                .drop_duplicates()
                .to_numpy(),
            )
        )
        sub = frame[[(z, a) in available for z, a in zip(frame["z"], frame["a"], strict=True)]]
        if sub.empty:
            continue
        pred = talys_at_points(talys_xs, sub, variant)
        below = sub["energy_mev"].to_numpy() < sub["target_s_n"].to_numpy()
        work = sub.assign(pred_mb=np.where(below, 0.0, pred))
        per_variant[variant] = per_nucleus_metrics(
            work, "pred_mb", min_significance=MIN_SIGNIFICANCE
        )
    if "global" not in per_variant:
        return pd.DataFrame(), pd.DataFrame()
    ref = per_variant["global"]
    rows, summary = [], []
    nuclei = set(ref["nucleus"])
    for table_v in per_variant.values():
        nuclei &= set(table_v["nucleus"])
    for variant, table_v in per_variant.items():
        t = table_v[table_v["nucleus"].isin(nuclei)]
        r = ref[ref["nucleus"].isin(nuclei)]
        for window in WINDOWS:
            for metric in ("ln_rms", "chi2_per_point"):
                vals = t.loc[t["window"] == window, metric]
                summary.append(
                    {
                        "variant": variant,
                        "window": window,
                        "metric": metric,
                        "mean": float(vals.mean()),
                        "median": float(vals.median()),
                        "nuclei": int(vals.notna().sum()),
                    }
                )
                if variant == "global":
                    continue
                pc = paired_comparison(t, r, metric, window, n_boot=n_boot)
                rows.append(
                    {
                        "variant": variant,
                        "window": window,
                        "metric": metric,
                        "n": pc.n_nuclei,
                        "d_mean": pc.mean_difference,
                        "d_lo": pc.ci_low,
                        "d_hi": pc.ci_high,
                        "p": pc.wilcoxon_p,
                    }
                )
    return pd.DataFrame(summary), pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------------------


FLOOR_MODELS = ("talys_global", "residual_talys_global", "bbnn_ensemble")


def noise_floor_section(
    index: RunIndex, data_config: DataConfig, n_boot: int
) -> tuple[list[str], pd.DataFrame]:
    """Section 8: the data's own disagreement, and how close the models come to it (5C, C1)."""
    from nn_nuclear_xs.models.data import load_points, prepare_points  # noqa: PLC0415

    points = prepare_points(load_points(data_config))
    pairs = nf.pair_table(points)
    oracle = nf.oracle_per_nucleus(points)
    summary = nf.floor_summary(pairs, oracle, n_boot=n_boot)
    fac = nf.facility_summary(pairs)
    lines = [
        "## 8. The data's noise floor and the room left (plan 5C, C1)",
        "",
        (
            "`evaluation/noise_floor.py`. *Pair floor*: for every pair of data sets of one "
            "nucleus, ln-RMS of one against the other on the common energy range (normalised "
            "values, scored points only); median over pairs per nucleus, then over nuclei; "
            "÷√2 = one set's error if both have independent errors of equal size. *Oracle*: "
            "each data set predicted from the nucleus's other sets (it has seen the nucleus's "
            "own data, so it is optimistic as a model but carries the other sets' noise)."
        ),
        "",
        "| window | pair nuclei | data vs data [95 % CI] | one-set floor | oracle n | oracle |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['window']} | {r['pair_nuclei']} | {_fmt(r['pair_median'])} "
        f"[{_fmt(r['pair_lo'])}, {_fmt(r['pair_hi'])}] | {_fmt(r['one_set_floor'])} | "
        f"{r['oracle_nuclei']} | {_fmt(r['oracle_median'])} |"
        for r in summary.to_dict("records")
    ]
    lines += [
        "",
        (
            "Pair floor by facility combination (median over nuclei; signed offset = "
            "ln(second / first) of the pair name, after normalisation):"
        ),
        "",
        "| facilities | window | nuclei | ln-RMS | offset |",
        "|---|---|---|---|---|",
    ]
    shown = fac[fac["nuclei"] >= 3]  # noqa: PLR2004 - at least 3 nuclei per combination
    lines += [
        f"| {r['facilities']} | {r['window']} | {r['nuclei']} | {_fmt(r['ln_rms'])} | "
        f"{_signed(r['mean_ln'])} |"
        for r in shown.to_dict("records")
    ]
    tables: dict[str, pd.DataFrame] = {}
    lcs: dict[str, pd.DataFrame] = {}
    for name in FLOOR_MODELS:
        runs = index.get(name, "nucleus_kfold")
        if runs:
            tables[name], _ = seed_averaged(runs)
            lcs[name] = nf.facility_only_per_nucleus(runs, "LCS")
    head = nf.headroom_rows(tables, oracle, n_boot=n_boot)
    lines += [
        "",
        "Models against the oracle on the same nuclei (nucleus k-fold; Δ = model - oracle):",
        "",
        "| model | window | nuclei | Δ mean [95 % CI] |",
        "|---|---|---|---|",
        *(
            f"| `{r['model']}` | {r['window']} | {r['n']} | {_signed(r['d_mean'])} "
            f"[{_signed(r['d_lo'])}, {_signed(r['d_hi'])}] |"
            for r in head.to_dict("records")
        ),
    ]
    out = [summary.assign(kind="noise_floor"), fac.assign(kind="noise_floor_facility")]
    out.append(head.assign(kind="vs_oracle"))
    if "talys_global" in lcs:
        ref = lcs.pop("talys_global")
        lcs_rows = nf.headroom_rows(lcs, ref, n_boot=n_boot)
        talys_med = {w: float(ref.loc[ref["window"] == w, "ln_rms"].median()) for w in nf.WINDOWS}
        lines += [
            "",
            (
                "Scored on laser-Compton (LCS) points only (modern, sorting-free data; "
                "Δ = model - TALYS `global`, nucleus k-fold):"
            ),
            "",
            "| model | window | nuclei | median (model / TALYS) | Δ mean [95 % CI] |",
            "|---|---|---|---|---|",
            *(
                f"| `{r['model']}` | {r['window']} | {r['n']} | {_fmt(r['median_model'])} / "
                f"{_fmt(talys_med[r['window']])} | {_signed(r['d_mean'])} "
                f"[{_signed(r['d_lo'])}, {_signed(r['d_hi'])}] |"
                for r in lcs_rows.to_dict("records")
            ),
        ]
        out.append(lcs_rows.assign(kind="lcs_only_vs_talys"))
    lines.append("")
    return lines, pd.concat(out, ignore_index=True)


def write_phase5_report(  # noqa: C901, PLR0912, PLR0915 - one linear report
    runs_root: Path = Path("runs"),
    out: Path = Path("reports/model_comparison.md"),
    *,
    n_boot: int = 10_000,
    data_config: DataConfig | None = None,
) -> Path:
    """Write the Markdown report and its CSV tables; return the path."""
    data_config = data_config or DataConfig()
    index = RunIndex.scan(runs_root)
    lines = [
        "# Phase 5: physics-anchored models and the final comparison",
        "",
        (
            "Generated by `uv run nnxs phase5-report` (`evaluation/phase5_report.py`). "
            "ln-RMS per nucleus on points with sigma > 2 dsigma, seed-averaged; paired "
            "differences are "
            "model - reference over common held-out nuclei (negative = model better), with "
            "95 % bootstrap intervals over nuclei and Wilcoxon p. Full metric tables (χ²/N, "
            "bias, seed spread): `reports/model_comparison_tables.md` "
            "(`uv run nnxs report configs/reports/model_comparison.toml`)."
        ),
        "",
    ]
    csv: list[pd.DataFrame] = []

    pen_lines, pen_table, _ = penalty_selection(index, n_boot)
    lines += pen_lines
    if not pen_table.empty:
        csv.append(pen_table.assign(kind="penalty_selection"))
    sel_lines, sel_table, chosen = base_selection(index, n_boot)
    lines += sel_lines
    if not sel_table.empty:
        csv.append(sel_table.assign(kind="base_selection"))
    nest_lines, nest_table = nested_selection(index, min(n_boot, 2000))
    lines += nest_lines
    if not nest_table.empty:
        csv.append(nest_table)

    lines += ["## 2. The gate: Phase 5 models against TALYS `global` (held-out nuclei)", ""]
    gate_tables = []
    for scheme in SCHEMES:
        table = paired_rows(index, PHASE5_MODELS, TALYS_REFERENCE, scheme, n_boot)
        if table.empty:
            continue
        gate_tables.append(table)
        lines += [f"### {scheme}", "", *paired_markdown(table)]
    if gate_tables:
        all_gate = pd.concat(gate_tables, ignore_index=True)
        csv.append(all_gate.assign(kind="vs_talys"))
        verdict = gate(all_gate, chosen)
        primary = gate(all_gate, CANDIDATES[0].name)
        lines += [
            (
                "**Gate (plan 5): the residual model must beat TALYS `global` in W1 or W3 "
                "(interval below 0).**"
            ),
            "",
            *(
                f"- `{chosen}` (chosen), {s}: {'PASS' if ok else 'FAIL'}"
                for s, ok in verdict.items()
            ),
            *(
                f"- `{CANDIDATES[0].name}` (TALYS base), {s}: {'PASS' if ok else 'FAIL'}"
                for s, ok in primary.items()
                if chosen != CANDIDATES[0].name
            ),
            "",
        ]

    lines += ["## 3. Against the Phase 3/4 models", ""]
    for reference in ("bbnn_ensemble", "gbt_core"):
        for scheme in SCHEMES:
            table = paired_rows(index, PHASE5_MODELS[:5], reference, scheme, n_boot)
            if table.empty:
                continue
            csv.append(table.assign(kind=f"vs_{reference}"))
            lines += [f"### Reference `{reference}`, {scheme}", "", *paired_markdown(table)]

    lines += ["## 4. Calibration on held-out nuclei (nucleus level)", ""]
    cal = calibration_rows(index, (*PHASE5_MODELS[:5], "bbnn_ensemble"))
    if cal.empty:
        lines += ["No runs.", ""]
    else:
        csv.append(cal.assign(kind="calibration"))
        lines += [
            (
                "Recalibration fitted per outer fold on that fold's out-of-bag predictions "
                "(Phase 4 decision 1). Gate bands: 0.63-0.73 and 0.92-0.98."
            ),
            "",
            (
                "| model | scheme | seeds | NLL | raw 68 / 95 | temperature 68 / 95 | "
                "quantile 68 / 95 |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in cal.iterrows():
            lines.append(
                f"| `{r['model']}` | {r['scheme']} | {r['seeds']} | {_fmt(r['nll'], 2)} | "
                f"{_fmt(r['raw_68'])} / {_fmt(r['raw_95'])} | {_fmt(r['temp_68'])} / "
                f"{_fmt(r['temp_95'])} | {_fmt(r['quant_68'])} / {_fmt(r['quant_95'])} |"
            )
        lines.append("")

    lines += ["## 5. Size of the correction g = ln(μ / base) (nucleus k-fold, held-out)", ""]
    corr = correction_rows(index)
    if corr.empty:
        lines += ["No runs.", ""]
    else:
        csv.append(corr.assign(kind="correction"))
        lines += [
            (
                "| residual model | window | median RMS g | median mean g | "
                "median base ln-RMS vs data |"
            ),
            "|---|---|---|---|---|",
        ]
        for _, r in corr.iterrows():
            lines.append(
                f"| `{r['model']}` | {r['window']} | {_fmt(r['median_rms_g'])} | "
                f"{_signed(r['median_mean_g'])} | {_fmt(r['median_base_ln_rms'])} |"
            )
        lines.append("")

    lines += ["## 6. Parametric model: GDR parameters against RIPL experimental fits", ""]
    gdr = gdr_validation(index, data_config)
    if gdr.empty:
        lines += ["No runs.", ""]
    else:
        csv.append(gdr.assign(kind="gdr_validation"))
        lines += [
            (
                "Held-out nuclei (nucleus k-fold, seed-averaged) with a RIPL experimental SMLO "
                "fit, only where the fit and the systematics agree on one or two components "
                "(otherwise component 1 compares 1.2 with ~0.4 TRK). Validation only: the fits "
                "are never an input. Differences: model - experiment (MeV for E, ln ratio for "
                "Gamma and sigma); the systematics columns show where the model started."
            ),
            "",
            (
                "| parameter | unit | nuclei | model mean | model RMS | systematics mean | "
                "systematics RMS |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in gdr.iterrows():
            lines.append(
                f"| {r['parameter']} | {r['unit']} | {r['nuclei']} | {_signed(r['model_mean'])} | "
                f"{_fmt(r['model_rms'])} | {_signed(r['sys_mean'])} | {_fmt(r['sys_rms'])} |"
            )
        lines.append("")

    lines += ["## 7. Which level-density model? (direct TALYS study, plan 5.3)", ""]
    summary, paired = ld_study(data_config, n_boot)
    if summary.empty:
        lines += ["TALYS LD variants not parsed.", ""]
    else:
        csv += [summary.assign(kind="ld_summary"), paired.assign(kind="ld_paired")]
        n_nuc = int(
            summary.loc[
                (summary["variant"] == "global")
                & (summary["window"] == "all")
                & (summary["metric"] == "ln_rms"),
                "nuclei",
            ].iloc[0]
        )
        lines += [
            (
                f"Reference-quality lanthanide points (LCS, ARAD, tagged; normalised), "
                f"{n_nuc} nuclei common to all variants; all variants use the same "
                "data-independent PSF (`psfglobal y`), so sigma_abs is the same to < 0.3 % (D20) "
                "and only the gamma/n/2n sharing changes. Mean per-nucleus ln-RMS; Δ = variant - "
                "`global` (ldmodel 1) with 95 % bootstrap interval."
            ),
            "",
            "| variant | " + " | ".join(WINDOWS) + " |",
            "|---|" + "---|" * len(WINDOWS),
        ]
        for variant in LD_VARIANTS:
            cells = []
            for window in WINDOWS:
                s = summary[
                    (summary["variant"] == variant)
                    & (summary["window"] == window)
                    & (summary["metric"] == "ln_rms")
                ]
                if s.empty:
                    cells.append("n/a")
                    continue
                text = _fmt(float(s["mean"].iloc[0]))
                p = paired[
                    (paired["variant"] == variant)
                    & (paired["window"] == window)
                    & (paired["metric"] == "ln_rms")
                ]
                if not p.empty:
                    r = p.iloc[0]
                    mark = " ✓" if r["d_hi"] < 0 else (" ✗" if r["d_lo"] > 0 else "")
                    lo, hi = _signed(r["d_lo"]), _signed(r["d_hi"])
                    text += f"<br>Δ {_signed(r['d_mean'])} [{lo}, {hi}]{mark}"
                cells.append(text)
            lines.append(f"| `{variant}` | " + " | ".join(cells) + " |")
        spread = (
            summary[summary["metric"] == "ln_rms"]
            .groupby("window")["mean"]
            .agg(lambda v: float(v.max() - v.min()))
        )
        lines += [
            "",
            "✓ significantly better than `global`, ✗ significantly worse.",
            "",
            "Spread between LD models (max - min of the mean ln-RMS) per window: "
            + ", ".join(f"{w} {_fmt(float(spread.get(w, np.nan)))}" for w in WINDOWS),
            "",
        ]

    floor_lines, floor_table = noise_floor_section(index, data_config, min(n_boot, 2000))
    lines += floor_lines
    csv.append(floor_table)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    if csv:
        pd.concat(csv, ignore_index=True).to_csv(out.with_suffix(".csv"), index=False)
    log.info("Phase 5 report written to {}", out)
    return out
