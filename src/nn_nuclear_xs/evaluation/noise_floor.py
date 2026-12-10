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

"""How well can *any* model do? The noise floor set by the data themselves (plan 5C, C1).

Two measurements of the same nucleus disagree with each other; no model can agree with both
better than they agree with each other. Two estimates, both per energy window:

* **Pair floor.** For every pair of data sets of one nucleus, the ln-RMS of one set against
  the other (linear interpolation on their common energy range). If the two sets have
  independent errors of equal size, the error of *one* set is that value / sqrt(2).
* **Oracle.** Every data set is predicted from the *other* data sets of the same nucleus
  (geometric mean of those that cover the energy) and scored like a model: one ln-RMS per
  (nucleus, window). The oracle has seen the nucleus's own data, which no honest model may
  use, so it is an optimistic reference; it has the same layout as a model's per-nucleus
  metrics, so a model can be compared with it nucleus by nucleus (``headroom`` below).

Points are scored only where sigma > 2 dsigma, as in ``metrics.per_nucleus_metrics``.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nn_nuclear_xs.evaluation.metrics import (
    MIN_SIGNIFICANCE_DEFAULT,
    bootstrap_ci,
    paired_comparison,
    per_nucleus_metrics,
)

WINDOWS = ("W1_threshold", "W2_flank", "W3_peak", "W4_above_s2n")
SQRT2 = float(np.sqrt(2.0))


@dataclass(frozen=True)
class FloorSettings:
    """Selection rules of the noise-floor estimate."""

    min_set_points: int = 5  # points a data set needs to take part
    min_overlap_points: int = 3  # scored points per pair (and per window)
    min_significance: float = MIN_SIGNIFICANCE_DEFAULT  # sigma > k * dsigma to be scored
    value_column: str = "sigma_norm_mb"


def facility_class(points: pd.DataFrame) -> pd.Series:
    """LCS, Livermore, Saclay, bremsstrahlung or other, per point (from EXFOR metadata)."""
    group = points["norm_group"].astype(str)
    source = points["source_class"].astype(str)
    out = pd.Series("other", index=points.index)
    out[source == "BREMS"] = "bremsstrahlung"
    out[group.str.startswith("(1USALRL)")] = "Livermore"
    out[group.str.startswith("(2FR SAC)")] = "Saclay"
    out[source == "LCS"] = "LCS"
    return out


def _scored(frame: pd.DataFrame, settings: FloorSettings) -> np.ndarray:
    """Mask of points that are scored (positive and significant)."""
    y = frame[settings.value_column].to_numpy(dtype=np.float64)
    dy = frame["dy"].to_numpy(dtype=np.float64)
    return (y > 0) & (y > settings.min_significance * dy)


def _sets(nucleus: pd.DataFrame, settings: FloorSettings) -> dict[str, pd.DataFrame]:
    """Return the data sets of one nucleus that are large enough, sorted by energy."""
    return {
        str(d): g.sort_values("energy_mev")
        for d, g in nucleus.groupby("dataset_id")
        if len(g) >= settings.min_set_points
    }


def _interp_inside(target_e: np.ndarray, source: pd.DataFrame, column: str) -> np.ndarray:
    """``source`` interpolated at ``target_e``; NaN outside its energy range or where <= 0."""
    e = source["energy_mev"].to_numpy(dtype=np.float64)
    v = source[column].to_numpy(dtype=np.float64)
    out = np.interp(target_e, e, v)
    out[(target_e < e.min()) | (target_e > e.max()) | (out <= 0)] = np.nan
    return out


def pair_table(points: pd.DataFrame, settings: FloorSettings | None = None) -> pd.DataFrame:
    """One row per (pair of data sets, window): ln-RMS of set B against set A.

    ``mean_ln`` is the mean ln ratio oriented by facility name: ln(second / first) of the
    alphabetically sorted pair in ``facilities`` (e.g. "LCS-Livermore": ln(Livermore / LCS)).

    ``points`` needs ``nucleus``, ``dataset_id``, ``energy_mev``, ``window``, ``dy``,
    ``norm_group``, ``source_class`` and the value column (see ``prepare_points``).
    """
    s = settings or FloorSettings()
    work = points.assign(facility=facility_class(points))
    rows = []
    for nucleus, g in work.groupby("nucleus"):
        sets = _sets(g, s)
        names = sorted(sets)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                set_a, set_b = sets[a], sets[b]
                ref = _interp_inside(set_b["energy_mev"].to_numpy(), set_a, s.value_column)
                ok = np.isfinite(ref) & _scored(set_b, s)
                if ok.sum() < s.min_overlap_points:
                    continue
                d = np.log(set_b[s.value_column].to_numpy()[ok] / ref[ok])
                win = set_b["window"].to_numpy()[ok]
                fac = (set_a["facility"].iloc[0], set_b["facility"].iloc[0])
                pair = "-".join(sorted(fac))
                sign = 1.0 if tuple(sorted(fac)) == fac else -1.0  # ln(second / first)
                for w in WINDOWS:
                    dw = d[win == w]
                    if dw.size >= s.min_overlap_points:
                        rows.append(
                            {
                                "nucleus": nucleus,
                                "window": w,
                                "set_a": a,
                                "set_b": b,
                                "facilities": pair,
                                "n_points": int(dw.size),
                                "ln_rms": float(np.sqrt(np.mean(dw**2))),
                                "mean_ln": sign * float(np.mean(dw)),
                            }
                        )
    return pd.DataFrame(rows)


def oracle_per_nucleus(
    points: pd.DataFrame, settings: FloorSettings | None = None
) -> pd.DataFrame:
    """Leave-one-data-set-out prediction from the nucleus's other sets, scored per window.

    Returns ``nucleus``, ``window``, ``n_points``, ``ln_rms`` (same layout as a model's
    per-nucleus metrics), for nuclei with at least two usable data sets.
    """
    s = settings or FloorSettings()
    rows = []
    for nucleus, g in points.groupby("nucleus"):
        sets = _sets(g, s)
        if len(sets) < 2:  # noqa: PLR2004 - a leave-one-out needs two sets
            continue
        ln_parts: list[np.ndarray] = []
        win_parts: list[np.ndarray] = []
        for name, target in sets.items():
            e = target["energy_mev"].to_numpy(dtype=np.float64)
            others = [_interp_inside(e, o, s.value_column) for n, o in sets.items() if n != name]
            with np.errstate(invalid="ignore"):
                logs = np.log(np.vstack(others))
            covered = np.isfinite(logs).any(axis=0)  # energies some other set covers
            if not covered.any():
                continue
            pred = np.full(e.shape, np.nan)
            pred[covered] = np.exp(np.nanmean(logs[:, covered], axis=0))
            ok = np.isfinite(pred) & _scored(target, s)
            ln_parts.append(np.log(target[s.value_column].to_numpy()[ok] / pred[ok]))
            win_parts.append(target["window"].to_numpy()[ok])
        if not ln_parts:
            continue
        ln = np.concatenate(ln_parts)
        win = np.concatenate(win_parts)
        for w in (*WINDOWS, "all"):
            dw = ln if w == "all" else ln[win == w]
            if dw.size >= s.min_overlap_points:
                rows.append(
                    {
                        "nucleus": nucleus,
                        "window": w,
                        "n_points": int(dw.size),
                        "ln_rms": float(np.sqrt(np.mean(dw**2))),
                    }
                )
    return pd.DataFrame(rows)


def floor_summary(
    pairs: pd.DataFrame, oracle: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Summarise both floors per window.

    Pair floor: median over nuclei of the per-nucleus median pair ln-RMS, with a bootstrap
    interval over nuclei, and that value / sqrt 2. Oracle: median ln-RMS over nuclei.
    """
    rows = []
    for w in WINDOWS:
        per = pairs[pairs["window"] == w].groupby("nucleus")["ln_rms"].median()
        med, lo, hi = bootstrap_ci(per.to_numpy(), statistic="median", n_boot=n_boot, seed=seed)
        orc = oracle.loc[oracle["window"] == w, "ln_rms"]
        o_med, o_lo, o_hi = bootstrap_ci(
            orc.to_numpy(), statistic="median", n_boot=n_boot, seed=seed
        )
        rows.append(
            {
                "window": w,
                "pair_nuclei": int(per.size),
                "pair_median": med,
                "pair_lo": lo,
                "pair_hi": hi,
                "one_set_floor": med / SQRT2,
                "oracle_nuclei": int(orc.size),
                "oracle_median": o_med,
                "oracle_lo": o_lo,
                "oracle_hi": o_hi,
            }
        )
    return pd.DataFrame(rows)


def facility_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Pair floor and signed offset per facility combination and window (median over nuclei)."""
    if pairs.empty:
        return pd.DataFrame()
    per = (
        pairs.groupby(["facilities", "window", "nucleus"])[["ln_rms", "mean_ln"]]
        .median()
        .reset_index()
    )
    return (
        per.groupby(["facilities", "window"])
        .agg(
            nuclei=("nucleus", "size"), ln_rms=("ln_rms", "median"), mean_ln=("mean_ln", "median")
        )
        .reset_index()
    )


def facility_only_per_nucleus(run_dirs: dict[int, Path], facility: str = "LCS") -> pd.DataFrame:
    """Return a run's per-(nucleus, window) ln-RMS on one facility class, seed-averaged."""
    per = []
    for path in run_dirs.values():
        p = pd.read_parquet(path / "predictions.parquet")
        per.append(per_nucleus_metrics(p[facility_class(p) == facility], "pred_mb"))
    return pd.concat(per).groupby(["nucleus", "window"], as_index=False)[["ln_rms"]].mean()


def headroom_rows(
    tables: dict[str, pd.DataFrame], reference: pd.DataFrame, *, n_boot: int = 2000
) -> pd.DataFrame:
    """Paired ln-RMS (model - reference) per window for each model table."""
    rows = []
    for name, table in tables.items():
        for w in WINDOWS:
            pc = paired_comparison(table, reference, "ln_rms", w, n_boot=n_boot)
            rows.append(
                {
                    "model": name,
                    "window": w,
                    "n": pc.n_nuclei,
                    "median_model": float(table.loc[table["window"] == w, "ln_rms"].median()),
                    "d_mean": pc.mean_difference,
                    "d_lo": pc.ci_low,
                    "d_hi": pc.ci_high,
                }
            )
    return pd.DataFrame(rows)
