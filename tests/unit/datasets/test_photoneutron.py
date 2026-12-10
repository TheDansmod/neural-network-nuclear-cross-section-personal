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

"""Selection rules, physical-consistency checks and source normalisation."""

from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.datasets.photoneutron import DropReason, build_gamma_n_dataset, source_class

THRESHOLDS = pd.DataFrame(
    {"z": [62, 62], "a": [148, 150], "s_n": [8.14, 7.99], "s_2n": [14.0, 13.9]}
)


def make(
    dataset_id: str,
    energies: npt.ArrayLike,
    sigmas: npt.ArrayLike,
    *,
    quantity: str = "gn",
    a: int = 148,
    inc_source: str = "(ARAD)",
    institute: str = "(1USALRL)",
    sf8: str = "",
    sf9: str = "",
    energy_heading: str = "EN",
    title: str = "measurement",
    rel_unc: float = 0.02,
) -> pd.DataFrame:
    """Raw points as produced by the EXFOR reader."""
    e = np.asarray(energies, dtype=float)
    sig = np.asarray(sigmas, dtype=float)
    n = len(e)
    return pd.DataFrame(
        {
            "dataset_id": dataset_id,
            "entry": dataset_id.split("-", maxsplit=1)[0],
            "quantity": quantity,
            "z": 62,
            "a": a,
            "reaction_code": "",
            "sf8": sf8,
            "sf9": sf9,
            "data_unit": "MB",
            "energy_heading": energy_heading,
            "inc_source": inc_source,
            "institute": institute,
            "year": 2000,
            "first_author": "X",
            "title": title,
            "row": np.arange(n),
            "energy_mev": e,
            "d_energy_mev": np.nan,
            "sigma_mb": sig,
            "d_sigma_mb": rel_unc * np.abs(sig),
            "unc_kind": "data-err",
        }
    )


def build(*frames: pd.DataFrame) -> pd.DataFrame:
    """All points with their drop reasons."""
    return build_gamma_n_dataset(
        pd.concat(frames, ignore_index=True), THRESHOLDS, DataConfig()
    ).all_points


def reasons(points: pd.DataFrame, dataset_id: str) -> list[str]:
    """Drop reasons of one data set."""
    return points.loc[points["dataset_id"] == dataset_id, "drop_reason"].tolist()


def test_points_below_threshold_are_dropped() -> None:
    """sigma(gamma,n) cannot exist below S_n."""
    out = build(make("A-001-0", [7.0, 9.0, 10.0], [5.0, 20.0, 40.0]))
    assert reasons(out, "A-001-0") == [DropReason.BELOW_SN, "", ""]


def test_neutron_yield_only_well_below_s2n() -> None:
    """(g,xn) data count as (g,n) only below S_2n minus the margin (14.0 - 1.0)."""
    out = build(make("A-002-0", [9.0, 12.5, 13.5, 15.0], [20, 100, 150, 300], quantity="xn"))
    assert reasons(out, "A-002-0") == ["", "", DropReason.XN_ABOVE_S2N, DropReason.XN_ABOVE_S2N]


def test_flux_averaged_and_evaluated_data_are_dropped() -> None:
    """Flux averages (BRA, or end-point energies) and evaluations are not sigma(E) data."""
    out = build(
        make("A-003-0", [10.0], [50.0], sf8="BRA"),
        make("A-004-0", [10.0], [50.0], sf9="EVAL"),
        make("A-005-0", [10.0], [50.0], sf8="BRS", energy_heading="EN-MAX"),
    )
    assert "SF8=BRA" in reasons(out, "A-003-0")[0]
    assert reasons(out, "A-004-0") == [DropReason.EVALUATED]
    assert reasons(out, "A-005-0") == [DropReason.ENDPOINT]


def test_derived_data_described_as_evaluation_are_dropped() -> None:
    """DERIV data from an entry titled as an evaluation are model-dependent."""
    out = build(
        make("A-007-0", [10.0], [50.0], sf9="DERIV", title="Evaluation of cross sections"),
        make("A-008-0", [10.0], [50.0], sf9="DERIV"),
    )
    assert reasons(out, "A-007-0") == [DropReason.EVALUATED]
    assert reasons(out, "A-008-0") == [""]


def test_data_set_with_many_impossible_points_is_dropped() -> None:
    """With 1 of 5 points significantly negative, the whole data set is unreliable."""
    out = build(
        make("K-001-0", [9.0, 10.0, 11.0, 12.0, 13.0], [20.0, -60.0, 40.0, 60.0, 80.0]).assign(
            d_sigma_mb=2.0
        )
    )
    assert (
        reasons(out, "K-001-0")
        == [DropReason.UNRELIABLE, DropReason.NEGATIVE] + [DropReason.UNRELIABLE] * 3
    )


def test_unfolded_bremsstrahlung_cross_sections_are_kept() -> None:
    """SF8=BRS data given versus photon energy are unfolded sigma(E) measurements."""
    out = build(make("A-006-0", [10.0, 11.0], [50.0, 70.0], sf8="BRS", inc_source="(BRST)"))
    assert reasons(out, "A-006-0") == ["", ""]


def test_transitional_multiplicity_violations() -> None:
    """F1 = s(1n)/s(xn) > 1 and F2 = s(2n)/s(xn) > 1/2 are physically impossible."""
    out = build(
        make("B-002-0", [12.0, 13.0], [200.0, 50.0]),  # (g,1n)
        make("B-003-0", [12.0, 13.0], [100.0, 100.0], quantity="xn"),  # (g,xn)
        make("B-004-0", [13.0], [60.0], quantity="g2n"),  # (g,2n): 2*60 > 100
    )
    assert reasons(out, "B-002-0") == [DropReason.F1_VIOLATION, DropReason.F2_VIOLATION]


def test_consistent_multiplicities_are_kept() -> None:
    """F1 <= 1 and F2 <= 1/2 within uncertainties: nothing is dropped."""
    out = build(
        make("C-002-0", [12.0], [80.0]),
        make("C-003-0", [12.0], [100.0], quantity="xn"),
        make("C-004-0", [12.0], [10.0], quantity="g2n"),
    )
    assert reasons(out, "C-002-0") == [""]


def test_significantly_negative_cross_sections_are_dropped() -> None:
    """-50 +- 10 mb is impossible; -1 +- 2 mb is consistent with zero and only flagged."""
    energies = np.arange(15.0, 27.0)  # 12 points: one impossible point stays below 10%
    sigmas = np.r_[-50.0, -1.0, np.full(10, 50.0)]
    errors = np.r_[10.0, 2.0, np.full(10, 5.0)]
    out = build(make("G-001-0", energies, sigmas).assign(d_sigma_mb=errors))
    assert reasons(out, "G-001-0") == [DropReason.NEGATIVE] + [""] * 11
    flags = out.loc[out["dataset_id"] == "G-001-0", "flag_nonpositive"].tolist()
    assert flags[:3] == [True, True, False]


def test_dataset_exceeding_trk_sum_rule_is_dropped() -> None:
    """A data set integrating to more than 1.5 x 60NZ/A mb MeV is impossible."""
    energies = np.linspace(9.0, 29.0, 21)
    out = build(make("D-001-0", energies, np.full(21, 1500.0)))
    assert set(reasons(out, "D-001-0")) == {DropReason.TRK_VIOLATION}


def test_exact_duplicates_dropped_repeated_measurements_kept() -> None:
    """Exact copies are removed; repeated measurements at one energy are independent data."""
    out = build(make("E-001-0", [10.0, 10.0, 10.0], [50.0, 50.0, 55.0]))
    assert reasons(out, "E-001-0") == ["", DropReason.DUPLICATE, ""]


def test_subthreshold_signal_is_flagged() -> None:
    """Significant cross sections well below S_n reveal an energy-scale problem."""
    out = build(make("F-001-0", [7.0, 10.0], [30.0, 50.0]))
    assert out.loc[out["dataset_id"] == "F-001-0", "flag_subthreshold_signal"].all()


def test_one_experiment_counts_once_for_normalisation() -> None:
    """Two data sets of a single experiment are not enough to fix a group factor."""
    e = np.linspace(9.0, 13.0, 9)
    curve = 10.0 * (e - 8.0) ** 2
    frames = [
        make("L-001-0", e, curve, inc_source="(LCS)", institute="(2JPNKON)"),
        make("L-002-0", e, curve, a=150, inc_source="(LCS)", institute="(2JPNKON)"),
        make("S-001-0", e, 0.8 * curve),
        make("S-002-0", e, 0.8 * curve, a=150),
    ]
    result = build_gamma_n_dataset(pd.concat(frames, ignore_index=True), THRESHOLDS, DataConfig())
    group = result.normalisation.group_factors.set_index("norm_group").loc["(1USALRL)|ARAD"]
    assert (group["n_experiments"], group["n_datasets"], group["usable"]) == (1, 2, False)


def test_dataset_normalisation_width_is_spread_and_standard_error() -> None:
    """Prior width of one data set: between-experiment spread (+) SE of the median (plan 4.1).

    Three experiments 25 %, 20 % and 15 % low: the factor's own uncertainty
    (norm_factor_rel_unc) is only the standard error, ~sqrt(3) smaller than the scatter of
    a single data set around the group factor.
    """
    e = np.linspace(9.0, 13.0, 9)
    curve = 10.0 * (e - 8.0) ** 2
    frames = [
        make("L-001-0", e, curve, inc_source="(LCS)", institute="(2JPNKON)"),
        make("L-002-0", e, curve, a=150, inc_source="(LCS)", institute="(2JPNKON)"),
        make("V1-001-0", e, 0.75 * curve),
        make("V2-001-0", e, 0.80 * curve, a=150),
        make("V3-001-0", e, 0.85 * curve),
    ]
    result = build_gamma_n_dataset(pd.concat(frames, ignore_index=True), THRESHOLDS, DataConfig())
    log_r = np.log([0.75, 0.80, 0.85])
    spread = 1.4826 * np.median(np.abs(log_r - np.median(log_r)))
    se = 1.253 * spread / np.sqrt(3)
    pts = result.points.set_index("dataset_id")
    np.testing.assert_allclose(pts.loc["V1-001-0", "norm_factor_rel_unc"], se, rtol=1e-12)
    np.testing.assert_allclose(
        pts.loc["V1-001-0", "norm_dataset_rel_unc"], np.hypot(spread, se), rtol=1e-12
    )
    assert pts.loc["L-001-0", "norm_dataset_rel_unc"].isna().all()  # reference: no factor


def test_same_measurement_in_several_quantities_counted_once() -> None:
    """Below S_2n an experiment's (g,1n), (g,sn) and (g,xn) tables repeat the same data."""
    out = build(
        make("H-002-0", [10.0, 11.0], [50.0, 80.0], quantity="gn+gnp"),
        make("H-003-0", [10.0, 11.0, 12.0], [50.0, 80.0, 120.0], quantity="xn"),
        make("H-004-0", [10.0, 12.0], [50.0, 120.0], quantity="sn"),
    )
    assert reasons(out, "H-002-0") == ["", ""]
    assert reasons(out, "H-003-0") == [
        DropReason.REDUNDANT,
        DropReason.REDUNDANT,
        DropReason.REDUNDANT,
    ]
    assert reasons(out, "H-004-0") == [DropReason.REDUNDANT, ""]


def test_source_classes() -> None:
    """INC-SOURCE codes map to coarse measurement techniques."""
    assert source_class("(LCS)") == "LCS"
    assert source_class("(QMPH,ARAD)") == "ARAD"
    assert source_class("(BRST)") == "BREMS"
    assert source_class("(MPH=(26-FE-0(N,G)))") == "CAPTURE-GAMMA"
    assert source_class("") == "OTHER"


def test_group_normalisation_to_lcs_reference() -> None:
    """A facility 20% below the LCS reference in two experiments gets the factor 1/0.8."""
    e = np.linspace(9.0, 13.0, 9)
    curve = 10.0 * (e - 8.0) ** 2
    frames = [
        make("L-001-0", e, curve, inc_source="(LCS)", institute="(2JPNKON)"),
        make("L-002-0", e, curve, a=150, inc_source="(LCS)", institute="(2JPNKON)"),
        make("V1-001-0", e, 0.8 * curve),
        make("V2-001-0", e, 0.8 * curve, a=150),
        make("W-001-0", e, 1.1 * curve, institute="(4RUSMOS)", inc_source="(BRST)"),
    ]
    result = build_gamma_n_dataset(pd.concat(frames, ignore_index=True), THRESHOLDS, DataConfig())
    factors = result.normalisation.group_factors.set_index("norm_group")
    assert factors.loc["(1USALRL)|ARAD", "factor"] == pytest.approx(1.25)
    assert not factors.loc["(4RUSMOS)|BREMS", "usable"]  # one data set is not enough
    pts = result.points.set_index("dataset_id")
    assert pts.loc["V1-001-0", "norm_status"].unique().tolist() == ["group-factor"]
    np.testing.assert_allclose(pts.loc["V1-001-0", "sigma_norm_mb"], curve)
    assert pts.loc["L-001-0", "norm_status"].unique().tolist() == ["reference"]
    assert pts.loc["W-001-0", "norm_status"].unique().tolist() == ["unnormalised"]


def test_n_plus_np_sum_follows_its_setting() -> None:
    """(G,N)+(G,N+P) is kept by default and dropped when accept_n_plus_np_sum is False."""
    data = make("A-090-0", [10.0, 12.0], [40.0, 120.0], quantity="gn+gnp")
    assert reasons(build(data), "A-090-0") == ["", ""]
    config = DataConfig()
    config = replace(config, selection=replace(config.selection, accept_n_plus_np_sum=False))
    out = build_gamma_n_dataset(data, THRESHOLDS, config).all_points
    assert reasons(out, "A-090-0") == [DropReason.N_PLUS_NP_DISABLED] * 2


def test_non_absolute_units_reason_names_the_unit() -> None:
    """Data in relative units are dropped with the unit in the reason."""
    data = make("A-091-0", [10.0], [40.0]).assign(data_unit="ARB-UNITS")
    assert reasons(build(data), "A-091-0") == [DropReason.UNITS.format("ARB-UNITS")]
