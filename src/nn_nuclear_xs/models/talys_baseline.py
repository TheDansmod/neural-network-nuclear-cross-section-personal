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

"""TALYS baselines evaluated on the data energies (plan 3.2, baselines 1-4).

Input: ``data/processed/talys/talys_xs.parquet`` (``nnxs talys-parse``), one row per
(variant, Z, A, energy) with ``xs_gn_mb`` (sigma(gamma,n), TALYS ``xs100000.tot``) and
``xs_abs_mb`` (photoabsorption, ``nonelastic.tot``; manual section 10.6).

* :class:`TalysBaseline`: sigma(gamma,n) of one TALYS variant, interpolated onto the
  EXFOR energies. ``default`` is LEAKY for measured nuclei (``psfglobal n`` uses tuned
  PSF tables and experimental GDR fits; plan A.2-5, D4) and is shown only as the
  thesis-style comparison. ``global`` and ``global_ldN`` use the data-independent
  ``psfglobal y`` tables.
* :class:`AnalyticBaseline`: sigma_abs(SMLO systematics, deflib) x P_n, with P_n = 1
  below S_2n and the TALYS ``global`` neutron branching clip(sigma(gamma,n)/sigma_abs,
  0, 1) above it (A.2-10: the ratio can exceed 1 by up to ~1 % near the peak, TALYS
  bookkeeping, hence the clip). sigma = 0 below S_n.

Interpolation is log-linear in sigma (linear in ln sigma between grid nodes), which is
exact for locally exponential shapes such as the GDR flanks; where a node is 0 (e.g. the
first node at or below threshold) it falls back to linear interpolation. The TALYS grid
has 0.05 MeV steps from S_n to S_n + 2 MeV and 0.25 MeV elsewhere (plan 1.1).
"""

import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.models.data import TrainingTable
from nn_nuclear_xs.sources.talys import VARIANTS, VARIANTS_BY_NAME

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
TALYS_XS_FILE = Path("talys") / "talys_xs.parquet"
# variants that read the experimental GDR fits / tuned PSF tables (psfglobal n; plan A.2-5),
# derived from the variant definitions so that a new psfglobal-n variant is refused too
# (independent review, issue 3)
LEAKY_VARIANTS = frozenset(v.name for v in VARIANTS if not v.psf_data_independent)


def is_leaky(variant: str) -> bool:
    """Return True for a psfglobal-n variant, and for any name not among the defined ones."""
    known = VARIANTS_BY_NAME.get(variant)
    return known is None or not known.psf_data_independent


def interpolate_log_linear(
    nodes_e: npt.ArrayLike, nodes_xs: npt.ArrayLike, energy: npt.ArrayLike
) -> FloatArray:
    """Sigma at ``energy`` from grid nodes: linear in ln(sigma), linear where a node is <= 0.

    Exact at the nodes. Energies outside the grid raise (no extrapolation).
    """
    e = np.asarray(nodes_e, dtype=np.float64)
    s = np.asarray(nodes_xs, dtype=np.float64)
    x = np.asarray(energy, dtype=np.float64)
    if np.any(np.diff(e) <= 0):
        msg = "interpolation nodes must be strictly increasing in energy"
        raise ValueError(msg)
    if x.size and (x.min() < e[0] - 1e-9 or x.max() > e[-1] + 1e-9):
        msg = f"energies {x.min():.3f}-{x.max():.3f} MeV outside the grid {e[0]:.3f}-{e[-1]:.3f}"
        raise ValueError(msg)
    i = np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)
    e0, e1, s0, s1 = e[i], e[i + 1], s[i], s[i + 1]
    t = (x - e0) / (e1 - e0)
    positive = (s0 > 0) & (s1 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_lin = np.exp(
            np.log(np.where(positive, s0, 1.0)) * (1 - t) + np.log(np.where(positive, s1, 1.0)) * t
        )
    return np.where(positive, log_lin, s0 * (1 - t) + s1 * t)


def load_talys_xs(config: DataConfig | None = None, path: Path | None = None) -> pd.DataFrame:
    """Read the parsed TALYS cross sections (raises with the command to run if absent)."""
    file = path or (config or DataConfig()).paths.processed / TALYS_XS_FILE
    if not file.is_file():
        msg = f"{file} not found; run `nnxs talys-parse` first"
        raise FileNotFoundError(msg)
    return pd.read_parquet(file)


def talys_at_points(
    talys_xs: pd.DataFrame, points: pd.DataFrame, variant: str, column: str = "xs_gn_mb"
) -> FloatArray:
    """TALYS ``column`` of ``variant`` interpolated to each point's (Z, A, energy).

    Raises if a nucleus of ``points`` has no run of ``variant`` (the ``ldN`` and
    ``global_ldN`` variants exist for the 55 lanthanide targets only).
    """
    runs = talys_xs[talys_xs["variant"] == variant]
    if runs.empty:
        msg = f"no TALYS runs of variant {variant!r} in the parsed table"
        raise KeyError(msg)
    grouped = dict(iter(runs.groupby(["z", "a"])))
    out = np.full(len(points), np.nan)
    z = points["z"].to_numpy().astype(int)
    a = points["a"].to_numpy().astype(int)
    energy = points["energy_mev"].to_numpy(dtype=np.float64)
    missing = []
    for key in sorted(set(zip(z.tolist(), a.tolist(), strict=True))):
        mask = (z == key[0]) & (a == key[1])
        grp = grouped.get(key)
        if grp is None:
            missing.append(f"{key[0]}-{key[1]}")
            continue
        grp = grp.sort_values("energy_mev")
        out[mask] = interpolate_log_linear(grp["energy_mev"], grp[column], energy[mask])
    if missing:
        msg = f"TALYS variant {variant!r} has no run for nuclei {missing}"
        raise KeyError(msg)
    return out


class TalysBaseline:
    """sigma(gamma,n) of one TALYS variant at the data energies (no fitted parameters)."""

    def __init__(self, variant: str, talys_xs: pd.DataFrame) -> None:
        """Remember the variant and the parsed TALYS table."""
        self.variant = variant
        self.talys_xs = talys_xs
        if is_leaky(variant):
            log.warning(
                "TALYS variant {!r} uses psfglobal n (tuned PSF / experimental GDR fits): "
                "LEAKY for measured nuclei, comparison only (plan A.2-5)",
                variant,
            )

    def fit(self, table: TrainingTable, rows: IntArray) -> None:  # noqa: ARG002 - protocol
        """Nothing to fit."""
        log.debug(
            "TALYS {}: no parameters to fit ({} training rows ignored)", self.variant, len(rows)
        )

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """TALYS sigma(gamma,n), 0 below S_n."""
        frame = table.frame.iloc[rows]
        pred = talys_at_points(self.talys_xs, frame, self.variant)
        below = frame["energy_mev"].to_numpy() < frame["target_s_n"].to_numpy()
        return pd.DataFrame({"pred_mb": np.where(below, 0.0, pred)})

    def save(self, directory: Path) -> None:
        """Record which variant this was."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.json").write_text(
            json.dumps({"talys_variant": self.variant, "leaky": is_leaky(self.variant)}) + "\n"
        )


def neutron_branching(talys_xs: pd.DataFrame, points: pd.DataFrame, variant: str) -> FloatArray:
    """P_n = clip(sigma(gamma,n) / sigma_abs, 0, 1) from TALYS ``variant`` at the points.

    Both channels are interpolated first; where sigma_abs is 0 the branching is 0.
    """
    gn = talys_at_points(talys_xs, points, variant, "xs_gn_mb")
    absorbed = talys_at_points(talys_xs, points, variant, "xs_abs_mb")
    ratio = np.divide(gn, absorbed, out=np.zeros_like(gn), where=absorbed > 0)
    excess = ratio > 1.0
    if excess.any():
        log.debug(
            "P_n > 1 at {} points (max {:.4f}; TALYS bookkeeping, plan D8): clipped",
            int(excess.sum()),
            float(ratio.max()),
        )
    return np.clip(ratio, 0.0, 1.0)


class AnalyticBaseline:
    """sigma_abs(SMLO-sys) x P_n: P_n = 1 below S_2n, TALYS branching above (plan 3.2-1)."""

    def __init__(self, talys_xs: pd.DataFrame, variant: str = "global") -> None:
        """``variant`` provides the branching above S_2n; it must not be leaky."""
        if is_leaky(variant):
            msg = f"the analytic baseline must use a data-independent variant, not {variant!r}"
            raise ValueError(msg)
        self.talys_xs = talys_xs
        self.variant = variant

    def fit(self, table: TrainingTable, rows: IntArray) -> None:  # noqa: ARG002 - protocol
        """Nothing to fit."""
        log.debug("Analytic baseline: no parameters to fit ({} rows ignored)", len(rows))

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """sigma_abs x P_n; exactly the SMLO-sys sigma_abs between S_n and S_2n."""
        frame = table.frame.iloc[rows]
        energy = frame["energy_mev"].to_numpy()
        sigma_abs = frame["sigma_abs_smlo_deflib"].to_numpy(dtype=np.float64)
        above = energy >= frame["target_s_2n"].to_numpy()
        p_n = np.ones(len(frame))
        if above.any():
            p_n[above] = neutron_branching(self.talys_xs, frame[above], self.variant)
        below = energy < frame["target_s_n"].to_numpy()
        return pd.DataFrame({"pred_mb": np.where(below, 0.0, sigma_abs * p_n)})

    def save(self, directory: Path) -> None:
        """Record the construction."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.json").write_text(
            json.dumps({"analytic": "sigma_abs_smlo_deflib * P_n", "p_n_variant": self.variant})
            + "\n"
        )
