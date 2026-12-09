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

"""Point-wise feature table for the black-box (BB-NN) model.

Each row is one (target, E_gamma) point. Nuclide properties enter twice, prefixed
``target_`` (nucleus A, which absorbs the photon) and ``residual_`` (A-1, left after
neutron emission). Energy-dependent physics quantities are added:

* E - S_n, E - S_2n, E - S_p of the target (open channels);
* sigma_abs(E) of the target from SMLO systematics (deflib and FRDM deformations) and from
  the microscopic D1M+QRPA strength (all independent of the target's photonuclear data);
* log10 rho_A(E) (gamma-decay competition), log10 rho_{A-1}(E - S_n) and
  log10 N_{A-1}(E - S_n) (open neutron phase space) from microscopic level densities.

The same function builds features for points without data (prediction grids).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.features.nuclides import NUCLIDE_FEATURE_GROUPS, FeatureGroup
from nn_nuclear_xs.physics.gdr import (
    GdrComponent,
    GdrParameters,
    LorentzianModel,
    photoabsorption_cross_section,
    psf_to_cross_section,
)
from nn_nuclear_xs.physics.level_density import LevelDensityTable
from nn_nuclear_xs.physics.nuclide import Nuclide

PointFeatureGroups = dict[str, FeatureGroup]

POINT_FEATURE_GROUPS: PointFeatureGroups = {
    "energy": FeatureGroup(
        columns=("energy_mev", "e_minus_sn", "e_minus_s2n", "e_minus_sp"),
        source="kinematics",
        data_independent=True,
        complete_coverage=True,
    ),
    "sigma_abs_sys": FeatureGroup(
        columns=("sigma_abs_smlo_deflib", "sigma_abs_smlo_frdm"),
        source="SMLO systematics",
        data_independent=True,
        complete_coverage=True,
    ),
    "sigma_abs_micro": FeatureGroup(
        columns=("sigma_abs_d1m",),
        source="D1M+QRPA (RIPL-4)",
        data_independent=True,
        complete_coverage=True,
    ),
    "ld_energy_micro": FeatureGroup(
        columns=("target_log10_rho_e", "residual_log10_rho_u", "residual_log10_n_u"),
        source="BSkG3 + combinatorial (RIPL-4)",
        data_independent=True,
        complete_coverage=True,
    ),
}


def _gdr_from_row(row: pd.Series, prefix: str) -> GdrParameters | None:
    """Rebuild GDR parameters from a nuclide-table row (``None`` if any value is missing).

    A second component of zero strength (spherical nucleus) is left out.
    """
    cols = [f"{prefix}_{k}" for k in ("e1", "w1", "s1", "e2", "w2", "s2")]
    vals = row[cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(vals)):
        return None
    comps = [GdrComponent(vals[0], vals[1], vals[2])]
    if vals[5] > 0:
        comps.append(GdrComponent(vals[3], vals[4], vals[5]))
    return GdrParameters(int(row["z"]), int(row["a"]), tuple(comps))


@dataclass(frozen=True)
class EnergyDependentSources:
    """Tabulated inputs needed for the energy-dependent features."""

    d1m: Mapping[Nuclide, tuple[np.ndarray, np.ndarray]]
    ld_tables: Mapping[Nuclide, LevelDensityTable]


def add_point_features(
    points: pd.DataFrame, nuclides: pd.DataFrame, sources: EnergyDependentSources
) -> pd.DataFrame:
    """Join target/residual properties and compute energy-dependent features.

    ``points`` needs columns ``z``, ``a`` (target) and ``energy_mev``.
    """
    nuc = nuclides.set_index(["z", "a"])
    feature_cols = [c for c in nuclides.columns if c not in {"z", "a"}]
    log.info(
        "Adding target/residual properties and energy-dependent features to {} points",
        len(points),
    )
    df = points.copy()
    df["residual_a"] = df["a"] - 1
    target = nuc.loc[pd.MultiIndex.from_arrays([df["z"], df["a"]]), feature_cols]
    residual = nuc.reindex(pd.MultiIndex.from_arrays([df["z"], df["residual_a"]]))[feature_cols]
    df = pd.concat(
        [
            df.reset_index(drop=True),
            target.add_prefix("target_").reset_index(drop=True),
            residual.add_prefix("residual_").reset_index(drop=True),
        ],
        axis=1,
    )
    df["target_z"], df["target_a"] = df["z"], df["a"]
    e = df["energy_mev"]
    df["e_minus_sn"] = e - df["target_s_n"]
    df["e_minus_s2n"] = e - df["target_s_2n"]
    df["e_minus_sp"] = e - df["target_s_p"]

    for col in (
        "sigma_abs_smlo_deflib",
        "sigma_abs_smlo_frdm",
        "sigma_abs_d1m",
        "target_log10_rho_e",
        "residual_log10_rho_u",
        "residual_log10_n_u",
    ):
        df[col] = np.nan
    for key, idx in df.groupby(["z", "a"]).groups.items():
        z, a = cast("tuple[int, int]", key)
        energies = df.loc[idx, "energy_mev"].to_numpy(dtype=float)
        row = nuclides.loc[(nuclides["z"] == z) & (nuclides["a"] == a)].iloc[0]
        for prefix, col in (("gdr", "sigma_abs_smlo_deflib"), ("gdrf", "sigma_abs_smlo_frdm")):
            params = _gdr_from_row(row, prefix)
            if params is not None:
                df.loc[idx, col] = photoabsorption_cross_section(
                    energies, params, LorentzianModel.SMLO
                )
        table = sources.d1m.get(Nuclide(int(z), int(a)))
        if table is None:
            log.warning("{}: no D1M+QRPA strength; sigma_abs_d1m left empty", Nuclide(z, a).label)
        else:
            grid, f_e1 = table
            df.loc[idx, "sigma_abs_d1m"] = psf_to_cross_section(
                energies, np.interp(energies, grid, f_e1)
            )
        ld_target = sources.ld_tables.get(Nuclide(int(z), int(a)))
        ld_residual = sources.ld_tables.get(Nuclide(int(z), int(a) - 1))
        u_res = np.clip(energies - float(row["s_n"]), 0.0, None)
        if ld_target is None or ld_residual is None:
            log.warning(
                "{}: missing level-density table for the {}",
                Nuclide(z, a).label,
                "target" if ld_target is None else "residual",
            )
        log.trace("{}: features for {} points", Nuclide(z, a).label, len(idx))
        if ld_target is not None:
            df.loc[idx, "target_log10_rho_e"] = ld_target.log10_rho(energies)
        if ld_residual is not None:
            df.loc[idx, "residual_log10_rho_u"] = ld_residual.log10_rho(u_res)
            df.loc[idx, "residual_log10_n_u"] = ld_residual.log10_n_cumulative(u_res)
    log.debug("Point features computed for {} targets", df.groupby(["z", "a"]).ngroups)
    return df


def feature_columns(*, include_fitted_ld: bool = False) -> list[str]:
    """Model input columns of the BB-NN table (data-independent by default).

    The D0-fitted RIPL level-density parameters are excluded unless requested: they are
    missing for many nuclei, in particular for unmeasured residual nuclei.
    """
    nuclide_groups = [
        name
        for name, group in NUCLIDE_FEATURE_GROUPS.items()
        if name != "identity" and (group.complete_coverage or include_fitted_ld)
    ]
    cols = ["target_z", "target_n", "target_a", "target_z_odd", "target_n_odd"]
    for role in ("target", "residual"):
        for name in nuclide_groups:
            cols += [f"{role}_{c}" for c in NUCLIDE_FEATURE_GROUPS[name].columns]
    for group in POINT_FEATURE_GROUPS.values():
        cols += list(group.columns)
    return list(dict.fromkeys(cols))
