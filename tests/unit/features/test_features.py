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

"""Nuclide and point feature tables: target/residual roles and physics features."""

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.features.bbnn import EnergyDependentSources, add_point_features, feature_columns
from nn_nuclear_xs.features.nuclides import NuclideSources, build_nuclide_table
from nn_nuclear_xs.physics.gdr import (
    gdr_systematics,
    photoabsorption_cross_section,
    psf_to_cross_section,
)
from nn_nuclear_xs.physics.level_density import LevelDensityTable
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.physics.thresholds import separation_energies

MASSES = {
    Nuclide(62, 150): -77.057,
    Nuclide(62, 149): -77.136,
    Nuclide(62, 148): -79.336,
    Nuclide(62, 147): -79.266,
    Nuclide(62, 146): -80.996,
    Nuclide(61, 149): -76.064,
    Nuclide(61, 148): -76.866,
    Nuclide(61, 147): -79.042,
}


def _ld(scale: float) -> LevelDensityTable:
    u = np.array([0.25, 1.0, 2.0, 5.0, 10.0, 20.0])
    return LevelDensityTable(u=u, rho=scale * np.exp(u), n_cumulative=scale * np.exp(u))


@pytest.fixture
def sources() -> NuclideSources:
    """Small, self-consistent inputs for Sm-149/148/147."""
    za = [(62, 149), (62, 148), (62, 147)]
    frame = pd.DataFrame(za, columns=["z", "a"])
    return NuclideSources(
        masses=MASSES,
        frdm=frame.assign(beta2=[0.18, 0.0, 0.0], beta4=0.05, Emic=1.2),
        deflib=frame.assign(beta2_deflib=[0.192, 0.0, 0.0]),
        abundances=frame.assign(abundance=[13.8, 11.2, 15.0]),
        ld_tables={
            Nuclide(62, 149): _ld(2.0),
            Nuclide(62, 148): _ld(1.0),
            Nuclide(62, 147): _ld(3.0),
        },
        # only Sm-148 has (D0-fitted) RIPL level-density parameters
        egsm=pd.DataFrame(
            {"z": [62], "a": [148], "a_value": [12.0], "a_sys": [11.5], "Esh": [1.5]}
        ),
        bsfg=pd.DataFrame(
            {"z": [62], "a": [148], "ainf": [16.0], "dW": [2.0], "pairing": [1.0], "Do": [5.1]}
        ),
        ct=pd.DataFrame({"z": [62], "a": [148], "T": [0.6], "E0": [-0.5], "Ematch": [6.0]}),
    )


def test_nuclide_table(sources: NuclideSources) -> None:
    """Thresholds, both GDR components and availability of fitted LD parameters."""
    table = build_nuclide_table(
        [Nuclide(62, 149), Nuclide(62, 148), Nuclide(62, 147)], sources
    ).set_index("a")
    assert table.loc[149, "s_n"] == pytest.approx(
        separation_energies(MASSES, Nuclide(62, 149)).s_n
    )
    deformed = gdr_systematics(62, 149, 0.192)
    assert table.loc[149, "gdr_e2"] == pytest.approx(deformed.components[1].energy)
    assert table.loc[149, "gdr_s1"] + table.loc[149, "gdr_s2"] == pytest.approx(1.2)
    # spherical: a zero-strength second component instead of missing values
    assert table.loc[148, "gdr_s2"] == 0.0
    assert table.loc[148, "gdr_e2"] == table.loc[148, "gdr_e1"]
    assert table.loc[148, "egsm_a"] == 12.0
    assert table.loc[148, "log10_d0_ev"] == pytest.approx(np.log10(5.1))
    assert np.isnan(table.loc[149, "egsm_a"])  # not available -> NaN, never invented


def test_point_features_use_target_and_residual(sources: NuclideSources) -> None:
    """Residual properties come from A-1; energy-dependent features are physical."""
    nuclides = build_nuclide_table([Nuclide(62, 149), Nuclide(62, 148), Nuclide(62, 147)], sources)
    points = pd.DataFrame({"z": [62, 62], "a": [149, 149], "energy_mev": [6.0, 12.0]})
    grid = np.linspace(0.1, 30.0, 300)
    d1m = {Nuclide(62, 149): (grid, np.full_like(grid, 1e-6))}
    out = add_point_features(
        points, nuclides, EnergyDependentSources(d1m=d1m, ld_tables=sources.ld_tables)
    )

    s_n_149 = separation_energies(MASSES, Nuclide(62, 149)).s_n
    s_n_148 = separation_energies(MASSES, Nuclide(62, 148)).s_n
    assert s_n_149 is not None
    assert s_n_148 is not None
    assert out["target_s_n"].tolist() == pytest.approx([s_n_149] * 2)
    assert out["residual_s_n"].tolist() == pytest.approx([s_n_148] * 2)
    assert out["e_minus_sn"].tolist() == pytest.approx([6.0 - s_n_149, 12.0 - s_n_149])
    expected = photoabsorption_cross_section(
        np.array([6.0, 12.0]), gdr_systematics(62, 149, 0.192)
    )
    np.testing.assert_allclose(out["sigma_abs_smlo_deflib"], expected)
    np.testing.assert_allclose(
        out["sigma_abs_d1m"], psf_to_cross_section(np.array([6.0, 12.0]), 1e-6)
    )
    # residual Sm-148 excitation U = E - S_n(149): more open levels at higher energy
    assert out["residual_log10_n_u"].iloc[1] > out["residual_log10_n_u"].iloc[0]
    assert out["target_log10_rho_e"].iloc[1] == pytest.approx(_ld(2.0).log10_rho(12.0))
    assert out["residual_egsm_a"].tolist() == [12.0, 12.0]


def test_feature_columns_exclude_fitted_ld_by_default() -> None:
    """D0-fitted parameters (incomplete coverage) are opt-in; fit bookkeeping never appears."""
    default = feature_columns()
    with_fitted = feature_columns(include_fitted_ld=True)
    assert "residual_egsm_a" not in default
    assert "residual_egsm_a" in with_fitted
    assert {"target_s_n", "residual_s_n", "residual_gdr_e2", "sigma_abs_d1m"} <= set(default)
    assert not any(c.endswith(("nlow", "ntop", "ulow", "utop")) for c in with_fitted)
    assert len(default) == len(set(default))
