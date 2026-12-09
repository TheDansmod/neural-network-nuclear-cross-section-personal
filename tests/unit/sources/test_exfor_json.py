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

"""EXFOR JSON reading: reaction classification, units, uncertainties, pointers."""

from typing import Any

import pandas as pd
import pytest

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.sources.exfor_json import Quantity, classify_reaction, iter_entry_points


def leaf(
    target: str,
    process: str,
    sf4: str,
    sf5: str | None = None,
    sf8: str | None = None,
    sf9: str | None = None,
    sf6: str = "SIG",
) -> dict[str, Any]:
    """An exfor_json reaction leaf."""
    return {
        "target": target,
        "process": process,
        "sf4": sf4,
        "sf5": sf5,
        "sf6": sf6,
        "sf7": None,
        "sf8": sf8,
        "sf9": sf9,
        "x4_code": f"({target}({process}){sf4})",
    }


def reaction(*children: dict[str, Any], operator: str | None = None) -> dict[str, Any]:
    """An exfor_json reaction record."""
    return {"x4_code": "x", "children": list(children), "operator": operator}


@pytest.mark.parametrize(
    ("record", "quantity", "reason_part"),
    [
        (reaction(leaf("62-SM-148", "G,N", "62-SM-147")), Quantity.GN, ""),
        (
            reaction(
                leaf("62-SM-148", "G,N", "62-SM-147"),
                leaf("62-SM-148", "G,N+P", "61-PM-146"),
                operator="Add",
            ),
            Quantity.GN_NP,
            "",
        ),
        (
            reaction(
                leaf("62-SM-148", "G,2N", "62-SM-146"),
                leaf("62-SM-148", "G,2N+P", "61-PM-145"),
                operator="Add",
            ),
            Quantity.G2N,
            "",
        ),
        (reaction(leaf("62-SM-148", "G,X", "0-NN-1")), Quantity.XN, ""),
        (reaction(leaf("62-SM-148", "G,X", "0-NN-1", sf5="UNW")), Quantity.SN, ""),
        # partial cross sections must never be taken as total (gamma,n)
        (reaction(leaf("60-ND-142", "G,N", "60-ND-141-M")), None, "isomer"),
        (reaction(leaf("63-EU-153", "G,N", "63-EU-152", sf5="PAR")), None, "partial"),
        (reaction(leaf("62-SM-0", "G,N", "62-SM-0")), None, "natural"),
        (reaction(leaf("62-SM-148", "G,N", "62-SM-147", sf6="INT")), None, "not SIG"),
        (reaction(leaf("62-SM-148", "G,N+P", "61-PM-146")), None, "(G,N+P) alone"),
        (
            reaction(
                leaf("62-SM-148", "G,N", "62-SM-147"),
                leaf("62-SM-148", "G,N", "62-SM-147"),
                operator="Divide",
            ),
            None,
            "Divide",
        ),
    ],
)
def test_classify_reaction(
    record: dict[str, object], quantity: Quantity | None, reason_part: str
) -> None:
    """Accepted quantities and the reason for every rejection."""
    result = classify_reaction(record)
    assert result.quantity == quantity
    assert reason_part in result.reason


def test_modifiers_are_kept_for_later_selection() -> None:
    """Flux-averaged (BRS) and evaluated data are classified but carry SF8/SF9."""
    result = classify_reaction(
        reaction(leaf("62-SM-148", "G,N", "62-SM-147", sf8="BRS", sf9="EVAL"))
    )
    assert result.quantity == Quantity.GN
    assert (result.sf8, result.sf9) == ("BRS", "EVAL")


def _entry() -> dict[str, Any]:
    return {
        "entry": "X0001",
        "bib_record": {
            "title": "test",
            "authors": [{"name": "A.Author"}],
            "institutes": [{"x4_code": "(2FR SAC)"}],
            "references": [{"publication_year": "1974"}],
        },
        "experimental_conditions": {
            "001": {"0": {"inc-source": [{"x4_code": "(ARAD)"}]}},
            "003": {"0": {"inc-source": [{"x4_code": "(LCS)"}]}},
        },
        "reactions": {
            "002": {
                "1": reaction(leaf("62-SM-148", "G,N", "62-SM-147")),
                "2": reaction(leaf("62-SM-148", "G,2N", "62-SM-146")),
            },
            "003": {"0": reaction(leaf("62-SM-149", "G,N", "62-SM-148"))},
            "004": {"0": reaction(leaf("62-SM-150", "G,N", "62-SM-149"))},
        },
        "data_tables": {
            "002": {
                "common": {"heads": ["ERR-SYS"], "units": ["PER-CENT"], "data": [[10.0]]},
                "data": {
                    "heads": ["EN", "DATA      1", "ERR-S     1", "DATA      2"],
                    "units": ["MEV", "B", "B", "MB"],
                    "data": [[10.0, 12.0], [0.1, 0.2], [0.01, 0.02], [5.0, 6.0]],
                },
            },
            "003": {
                "common": None,
                "data": {
                    "heads": ["EN", "DATA", "ERR-T", "EN-RSL-FW"],
                    "units": ["KEV", "MB", "PER-CENT", "KEV"],
                    "data": [[6000.0, 7000.0], [10.0, None], [5.0, 5.0], [200.0, 200.0]],
                },
            },
            "004": {
                "common": None,
                "data": {
                    "heads": ["EN-MIN", "EN-MAX", "DATA", "DATA-ERR"],
                    "units": ["MEV", "MEV", "MB", "MB"],
                    "data": [[9.0], [11.0], [50.0], [2.0]],
                },
            },
        },
    }


@pytest.fixture
def points() -> pd.DataFrame:
    """All points of the synthetic entry."""
    return pd.DataFrame(iter_entry_points(_entry(), DataConfig()))


def test_pointer_columns_and_units(points: pd.DataFrame) -> None:
    """DATA 1 / DATA 2 go to their own reactions; barns are converted to mb."""
    gn = points[points["dataset_id"] == "X0001-002-1"]
    g2n = points[points["dataset_id"] == "X0001-002-2"]
    assert gn["quantity"].unique().tolist() == ["gn"]
    assert gn["sigma_mb"].tolist() == pytest.approx([100.0, 200.0])
    assert g2n["sigma_mb"].tolist() == pytest.approx([5.0, 6.0])


def test_partial_errors_combined_in_quadrature(points: pd.DataFrame) -> None:
    """Statistical (data) and systematic (COMMON, %) errors are combined."""
    gn = points[points["dataset_id"] == "X0001-002-1"].iloc[0]
    assert gn["d_sigma_mb"] == pytest.approx((10.0**2 + 10.0**2) ** 0.5)
    assert gn["unc_kind"] == "partial-sum"


def test_kev_energies_percent_total_error_and_resolution(points: pd.DataFrame) -> None:
    """KeV -> MeV, ERR-T in percent, full-width resolution halved, metadata attached."""
    pts = points[points["dataset_id"] == "X0001-003-0"]
    first = pts.iloc[0]
    assert first["energy_mev"] == pytest.approx(6.0)
    assert first["d_energy_mev"] == pytest.approx(0.1)
    assert first["d_sigma_mb"] == pytest.approx(0.5)
    assert first["unc_kind"] == "err-t"
    assert first["energy_heading"] == "EN"
    assert first["inc_source"] == "(LCS)"  # subentry-level condition overrides entry level
    assert first["institute"] == "(2FR SAC)"
    assert first["year"] == 1974
    assert pd.isna(pts.iloc[1]["sigma_mb"])  # missing value kept as missing, not zero


def test_energy_bins_use_midpoint(points: pd.DataFrame) -> None:
    """EN-MIN/EN-MAX bins give the bin centre and half-width."""
    row = points[points["dataset_id"] == "X0001-004-0"].iloc[0]
    assert (row["energy_mev"], row["d_energy_mev"]) == pytest.approx((10.0, 1.0))
    assert row["energy_heading"] == "EN-BIN"
    assert row["inc_source"] == "(ARAD)"  # falls back to the entry-level condition


def test_out_of_scope_targets_are_skipped() -> None:
    """Targets outside the configured Z range are not extracted."""
    from dataclasses import replace

    config = replace(DataConfig(), scope=replace(DataConfig().scope, z_min=70))
    assert list(iter_entry_points(_entry(), config)) == []
