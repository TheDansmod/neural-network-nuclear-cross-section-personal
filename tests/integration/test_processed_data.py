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

"""Invariants of the real, built data (run ``nnxs all`` first; skipped otherwise)."""

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.config.app_config import cfg
from nn_nuclear_xs.features.bbnn import feature_columns
from nn_nuclear_xs.physics.gdr import gdr_systematics
from nn_nuclear_xs.sources import ripl

PROCESSED = cfg.data.paths.processed
pytestmark = pytest.mark.data


def _load(name: str) -> pd.DataFrame:
    path = PROCESSED / name
    if not path.is_file():
        pytest.skip(f"{path} not built")
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def points() -> pd.DataFrame:
    """Kept (gamma,n) points."""
    return _load("gamma_n_points.parquet")


@pytest.fixture(scope="module")
def bbnn() -> pd.DataFrame:
    """BB-NN point table."""
    return _load("bbnn_points.parquet")


def test_no_point_below_threshold(points: pd.DataFrame) -> None:
    """(gamma,n) is zero below S_n by definition."""
    assert (points["energy_mev"] >= points["s_n"]).all()


def test_only_total_absolute_energy_resolved_cross_sections(points: pd.DataFrame) -> None:
    """No partial (isomer/level/branch), ratio, flux-averaged, evaluated or natural-target data."""
    codes = points["reaction_code"]
    assert not codes.str.contains(r"-[MG]\b|,PAR|/").any()
    # no flux averages: only plain or unfolded-bremsstrahlung (BRS) data versus photon energy
    assert points["sf8"].isin(["", "BRS"]).all()
    assert (points["energy_heading"] != "EN-MAX").all()
    assert (points["sf9"] != "EVAL").all()
    assert (points["a"] > 0).all()
    assert points["quantity"].isin(["gn", "gn+gnp", "xn", "sn"]).all()


def test_neutron_yield_points_below_two_neutron_threshold(points: pd.DataFrame) -> None:
    """sigma(g,xn) equals sigma(g,n) only where (g,2n) is closed."""
    yields = points[points["quantity"].isin(["xn", "sn"])]
    assert (yields["energy_mev"] < yields["s_2n"] - cfg.data.selection.xn_s2n_margin_mev).all()


def test_no_significantly_negative_cross_sections(points: pd.DataFrame) -> None:
    """Negative values are allowed only within two standard deviations of zero."""
    unc = points["d_sigma_mb"].fillna(0.1 * points["sigma_mb"].abs())
    assert (points["sigma_mb"] + 2 * unc >= 0).all()


def test_normalisation_factors_are_moderate(points: pd.DataFrame) -> None:
    """Source normalisation corrects tens of percent, never orders of magnitude."""
    assert points["norm_factor"].between(0.7, 1.4).all()
    assert (points.loc[points["source_class"] == "LCS", "norm_factor"] == 1.0).all()


def test_bbnn_features_finite_and_roles_consistent(bbnn: pd.DataFrame) -> None:
    """Every data-independent feature exists; residual = target with one neutron fewer."""
    cols = feature_columns()
    assert bbnn[cols].notna().all().all()
    assert (bbnn["residual_a"] == bbnn["target_a"] - 1).all()
    np.testing.assert_allclose(bbnn["e_minus_sn"], bbnn["energy_mev"] - bbnn["target_s_n"])
    # S_2n(A) = S_n(A) + S_n(A-1)
    np.testing.assert_allclose(
        bbnn["target_s_2n"], bbnn["target_s_n"] + bbnn["residual_s_n"], atol=1e-9
    )


def test_gdr_strength_sum_rule(bbnn: pd.DataFrame) -> None:
    """Both GDR components are present and sum to the systematic 1.2 TRK."""
    np.testing.assert_allclose(bbnn["target_gdr_s1"] + bbnn["target_gdr_s2"], 1.2)


def test_thresholds_agree_with_ripl_neutron_binding() -> None:
    """S_n from AME2020 agrees with the independent RIPL-4 EGSM B_n column.

    RIPL lists B_n "for convenience" from older mass tables, so a few nuclei differ
    (e.g. Ru-103: RIPL 6.332 MeV vs AME2020 6.232 MeV); the bulk must agree to keV level.
    """
    nuclides = pd.read_parquet(cfg.data.paths.interim / "nuclides.parquet")
    egsm = ripl.load_egsm_ripl4(cfg.data)
    merged = nuclides.merge(egsm[["z", "a", "Bn"]], on=["z", "a"])
    diff = (merged["s_n"] - merged["Bn"]).abs()
    assert len(diff) > 50
    assert diff.median() < 0.002
    assert (diff < 0.005).mean() > 0.90
    outliers = merged.loc[diff > 0.030, ["z", "a"]].apply(tuple, axis=1).tolist()
    assert outliers == [(44, 103)]


def test_systematics_reproduce_every_ripl_systematics_row() -> None:
    """All ~8800 RIPL systematics rows (In = 0) follow from (Z, A, deflib beta)."""
    table = ripl.load_gdr_exp_systematics(cfg.data)
    deflib = ripl.load_deflib_deformations(cfg.data)
    sys_rows = table[table["In"] == 0].merge(deflib, on=["z", "a"])
    assert len(sys_rows) > 8000
    worst = 0.0
    for row in sys_rows.itertuples(index=False):
        comps = gdr_systematics(row.z, row.a, row.beta2_deflib).components
        worst = max(worst, abs(comps[0].energy - row.E1), abs(comps[0].width - row.W1))
        if len(comps) > 1:
            worst = max(worst, abs(comps[1].energy - row.E2), abs(comps[1].width - row.W2))
    assert worst < 1.5e-3  # the table has three decimals
