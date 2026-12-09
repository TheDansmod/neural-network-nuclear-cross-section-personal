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

"""Compare data-independent photoabsorption sources with the (gamma,n) data.

Usage: ``uv run python -m nn_nuclear_xs.exploration.gdr_source_comparison``

Between S_n + 1 MeV and S_2n - 0.5 MeV neutron emission dominates the decay of the
excited nucleus and (gamma,2n) is closed, so sigma(gamma,n) ~= sigma_abs. There, each
candidate sigma_abs(E) is compared with the (source-normalised) data:

* SMLO systematics with the RIPL "deflib" deformation,
* SMLO systematics with the FRDM2012 deformation,
* microscopic D1M+QRPA strength (RIPL-4),
* and, as a leaky reference only, SMLO with the *experimental* GDR fits (fitted to these
  very data; not available for unmeasured nuclei).

Per nucleus: median and RMS of ln(model / data); summary over nuclei. Results are written
to ``data/processed/reports/gdr_source_comparison.csv``.
"""

from typing import cast

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.app_config import cfg
from nn_nuclear_xs.config.data import LANTHANIDES_Z
from nn_nuclear_xs.physics.gdr import GdrComponent, GdrParameters, photoabsorption_cross_section
from nn_nuclear_xs.sources import ripl

# window where sigma(gamma,n) ~= sigma_abs (MeV relative to the thresholds)
WINDOW_ABOVE_SN = 1.0
WINDOW_BELOW_S2N = 0.5
MIN_POINTS = 3

MODELS = {
    "smlo_sys_deflib": "sigma_abs_smlo_deflib",
    "smlo_sys_frdm": "sigma_abs_smlo_frdm",
    "d1m_qrpa": "sigma_abs_d1m",
    "smlo_exp_fit (leaky)": "sigma_abs_exp_fit",
}


def _experimental_sigma(points: pd.DataFrame) -> pd.Series:
    """sigma_abs from the experimental GDR fits (NaN where a nucleus has no fit)."""
    exp = ripl.load_gdr_experimental(cfg.data).set_index(["z", "a"])
    out = pd.Series(np.nan, index=points.index)
    for key, idx in points.groupby(["z", "a"]).groups.items():
        z, a = cast("tuple[int, int]", key)
        if (z, a) not in exp.index:
            continue
        row = exp.loc[(z, a)]
        comps = [GdrComponent(row["Er1"], row["Wr1"], row["Sr1"])]
        if np.isfinite(row.get("Er2", np.nan)) and row.get("Sr2", 0) > 0:
            comps.append(GdrComponent(row["Er2"], row["Wr2"], row["Sr2"]))
        params = GdrParameters(int(z), int(a), tuple(comps))
        out.loc[idx] = photoabsorption_cross_section(
            points.loc[idx, "energy_mev"].to_numpy(), params
        )
    return out


def compare() -> pd.DataFrame:
    """Per-nucleus log-ratio statistics of every photoabsorption model."""
    pts = pd.read_parquet(cfg.data.paths.processed / "bbnn_points.parquet")
    window = (
        (pts["e_minus_sn"] >= WINDOW_ABOVE_SN)
        & (pts["e_minus_s2n"] <= -WINDOW_BELOW_S2N)
        & (pts["sigma_norm_mb"] > 0)
    )
    log.info(
        "Comparison window S_n + {} MeV <= E <= S_2n - {} MeV: {} of {} points",
        WINDOW_ABOVE_SN,
        WINDOW_BELOW_S2N,
        int(window.sum()),
        len(window),
    )
    pts = pts[window].copy()
    pts["sigma_abs_exp_fit"] = _experimental_sigma(pts)
    rows = []
    for key, grp in pts.groupby(["z", "a"]):
        z, a = cast("tuple[int, int]", key)
        for name, col in MODELS.items():
            log_ratio = (
                np.log(grp[col] / grp["sigma_norm_mb"]).replace([np.inf, -np.inf], np.nan).dropna()
            )
            if len(log_ratio) < MIN_POINTS:
                continue
            rows.append(
                {
                    "z": z,
                    "a": a,
                    "lanthanide": LANTHANIDES_Z[0] <= z <= LANTHANIDES_Z[1],
                    "model": name,
                    "n_points": len(log_ratio),
                    "median_log_ratio": float(np.median(log_ratio)),
                    "rms_log_ratio": float(np.sqrt(np.mean(log_ratio**2))),
                }
            )
            log.trace("{}-{} {}: rms log ratio {:.3f}", z, a, name, rows[-1]["rms_log_ratio"])
    log.info("Compared {} (nucleus, model) pairs", len(rows))
    return pd.DataFrame(rows)


def summarise(per_nucleus: pd.DataFrame) -> pd.DataFrame:
    """Median over nuclei of the per-nucleus statistics."""

    def agg(df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby("model").agg(
            n_nuclei=("a", "size"),
            median_rms_log=("rms_log_ratio", "median"),
            mean_rms_log=("rms_log_ratio", "mean"),
            median_bias_log=("median_log_ratio", "median"),
            frac_within_20pct=("rms_log_ratio", lambda s: float((s < np.log(1.2)).mean())),
        )

    common = (
        per_nucleus.groupby(["z", "a"])["model"].transform("nunique")
        == per_nucleus["model"].nunique()
    )
    both = per_nucleus[common]
    return pd.concat(
        {
            "all (nuclei with every model)": agg(both),
            "lanthanides": agg(both[both["lanthanide"]]),
            "all (each model's own coverage)": agg(per_nucleus),
        }
    )


if __name__ == "__main__":
    from nn_nuclear_xs.config.logs import log_config_from_env
    from nn_nuclear_xs.utils.logger_setup import setup_logging

    setup_logging(log_config_from_env(cfg.log_config))
    pd.set_option("display.width", 200)
    result = compare()
    out = cfg.data.paths.reports / "gdr_source_comparison.csv"
    result.to_csv(out, index=False)
    # the summary table is the program's output, not a log message: print it as is
    # (a log handler would wrap its wide rows)
    print(summarise(result).round(3).to_string())
    log.info("Per-nucleus results written to {}", out)
