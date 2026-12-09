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

"""Synthetic photoneutron data with known uncertainties, for the Phase 4 checks (T4.1-T4.3).

Each nucleus (mass A) has a GDR-like true cross section f(E; A) (Lorentzian at the
Berman-Fultz centroid, 300 mb). Each of its data sets d has a normalisation c_d with
log c_d ~ N(0, tau^2), and each point

    y = c_d (f + e_model) + e_stat,  e_model ~ N(0, s_true^2),  e_stat ~ N(0, dy_stat^2),

with s_true = ``model_rel_sd`` f + 1 mb and dy_stat = ``stat_rel`` f + 0.5 mb. The table has
the columns the UQ models read (``dataset_id``, ``norm_status``, ``norm_dataset_rel_unc``,
``d_sigma_mb``, ``norm_factor``, ``dy``) and the toy feature columns below.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nn_nuclear_xs.models.data import FeatureSet, TrainingTable

FEATURES = ("energy_mev", "e_minus_sn", "target_a", "target_s_n")


def gdr_mb(energy: np.ndarray, a: float) -> np.ndarray:
    """300 mb Lorentzian (width 4.5 MeV) at the Berman-Fultz centroid of mass A."""
    e0 = 31.2 * a ** (-1 / 3) + 20.6 * a ** (-1 / 6)
    width = 4.5
    return 300.0 * energy**2 * width**2 / ((energy**2 - e0**2) ** 2 + energy**2 * width**2)


@dataclass(frozen=True)
class SyntheticSpec:
    """Sizes and noise levels of a synthetic table."""

    masses: tuple[float, ...] = tuple(float(a) for a in range(110, 200, 2))
    datasets_per_nucleus: int = 3
    points_per_dataset: int = 15
    tau: float = 0.15  # spread of the true log c_d
    prior_tau: float | None = None  # tau_d the model is told (default: tau)
    model_rel_sd: float = 0.08
    stat_rel: float = 0.03
    seed: int = 0


def synthetic_table(spec: SyntheticSpec) -> tuple[TrainingTable, pd.Series]:
    """Return the table and the true c_d per data set."""
    rng = np.random.default_rng(spec.seed)
    prior_tau = spec.tau if spec.prior_tau is None else spec.prior_tau
    frames, true_c = [], {}
    for a in spec.masses:
        s_n = 8.0 - 0.02 * (a - 140)
        nucleus = f"60-{a:g}"
        for d in range(spec.datasets_per_nucleus):
            dataset = f"{nucleus}/d{d}"
            c = float(np.exp(rng.normal(0.0, spec.tau)))
            true_c[dataset] = c
            energy = np.sort(rng.uniform(s_n + 0.2, 22.0, spec.points_per_dataset))
            f = gdr_mb(energy, a)
            s_true = spec.model_rel_sd * f + 1.0
            dy_stat = spec.stat_rel * f + 0.5
            y = c * (f + rng.normal(0.0, s_true)) + rng.normal(0.0, dy_stat)
            frames.append(
                pd.DataFrame(
                    {
                        "nucleus": nucleus,
                        "dataset_id": dataset,
                        "z": 60,
                        "a": a,
                        "energy_mev": energy,
                        "target_s_n": s_n,
                        "e_minus_sn": energy - s_n,
                        "target_a": a,
                        "sigma_true_mb": f,
                        "sd_true_mb": s_true,
                        "sigma_norm_mb": y,
                        "d_sigma_mb": dy_stat,
                        "norm_factor": 1.0,
                        "norm_status": "group-factor",
                        "norm_dataset_rel_unc": prior_tau,
                        "dy": np.hypot(dy_stat, spec.tau * np.abs(y)),
                    }
                )
            )
    frame = pd.concat(frames, ignore_index=True)
    table = TrainingTable(frame, FeatureSet("synthetic", FEATURES), "all")
    return table, pd.Series(true_c, name="c_true")
