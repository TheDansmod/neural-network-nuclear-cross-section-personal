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

"""Tests of the data noise floor (plan 5C, C1): known disagreements are recovered exactly."""

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.evaluation import noise_floor as nf

E = np.linspace(8.0, 20.0, 25)


def _set(nucleus: str, dataset: str, scale: float, group: str, source: str) -> pd.DataFrame:
    """One data set: a Lorentzian times ``scale``, 1 % uncertainty, all in W3."""
    y = scale * 300.0 / (1 + ((E**2 - 14.0**2) / (14.0 * 4.0)) ** 2)
    return pd.DataFrame(
        {
            "nucleus": nucleus,
            "dataset_id": dataset,
            "energy_mev": E,
            "window": "W3_peak",
            "sigma_norm_mb": y,
            "dy": 0.01 * y,
            "norm_group": group,
            "source_class": source,
        }
    )


@pytest.fixture
def points() -> pd.DataFrame:
    """Nucleus A: LCS and Livermore sets 10 % apart in ln; nucleus B: three sets."""
    return pd.concat(
        [
            _set("A", "a1", 1.0, "(1USATAM)|LCS", "LCS"),
            _set("A", "a2", np.exp(-0.1), "(1USALRL)|ARAD", "ARAD"),
            _set("B", "b1", 1.0, "(2FR SAC)|ARAD", "ARAD"),
            _set("B", "b2", np.exp(0.2), "(4RUSMOS)|BREMS", "BREMS"),
            _set("B", "b3", np.exp(-0.2), "(4RUSMOS)|BREMS", "BREMS"),
            _set("C", "c1", 1.0, "(1USATAM)|LCS", "LCS"),  # single set: no pair, no oracle
        ],
        ignore_index=True,
    )


def test_facility_class(points: pd.DataFrame) -> None:
    """LCS, Livermore, Saclay and bremsstrahlung are told apart from the EXFOR metadata."""
    by_set = points.assign(f=nf.facility_class(points)).groupby("dataset_id")["f"].first()
    assert by_set["a1"] == "LCS"
    assert by_set["a2"] == "Livermore"
    assert by_set["b1"] == "Saclay"
    assert by_set["b2"] == "bremsstrahlung"


def test_pair_table_recovers_known_offsets(points: pd.DataFrame) -> None:
    """A constant ln offset d gives ln-RMS |d|, signed by facility name order."""
    pairs = nf.pair_table(points)
    a = pairs[pairs["nucleus"] == "A"].iloc[0]
    assert a["ln_rms"] == pytest.approx(0.1, abs=1e-9)
    assert a["facilities"] == "LCS-Livermore"
    assert a["mean_ln"] == pytest.approx(-0.1, abs=1e-9)  # ln(Livermore / LCS)
    b = pairs[pairs["nucleus"] == "B"].set_index(["set_a", "set_b"])["ln_rms"]
    assert b[("b1", "b2")] == pytest.approx(0.2, abs=1e-9)
    assert b[("b2", "b3")] == pytest.approx(0.4, abs=1e-9)
    assert "C" not in set(pairs["nucleus"])


def test_oracle_leave_one_set_out(points: pd.DataFrame) -> None:
    """Each set is predicted by the geometric mean of the others."""
    oracle = nf.oracle_per_nucleus(points).set_index(["nucleus", "window"])["ln_rms"]
    assert oracle[("A", "W3_peak")] == pytest.approx(0.1, abs=1e-9)
    # B: b1 vs mean(+0.2, -0.2) = 0 -> 0; b2 vs mean(0, -0.2) -> 0.3; b3 -> 0.3
    assert oracle[("B", "W3_peak")] == pytest.approx(np.sqrt((0 + 0.09 + 0.09) / 3), abs=1e-9)
    assert ("C", "W3_peak") not in oracle.index


def test_floor_summary_halves_variance(points: pd.DataFrame) -> None:
    """The one-set floor is the pair median / sqrt 2."""
    summary = nf.floor_summary(nf.pair_table(points), nf.oracle_per_nucleus(points), n_boot=200)
    w3 = summary.set_index("window").loc["W3_peak"]
    assert w3["pair_nuclei"] == 2
    assert w3["one_set_floor"] == pytest.approx(w3["pair_median"] / np.sqrt(2))


def test_insignificant_points_are_not_scored(points: pd.DataFrame) -> None:
    """Points with sigma <= 2 dsigma are dropped, as in the model metrics."""
    noisy = points.assign(dy=points["sigma_norm_mb"])  # 100 % uncertainty everywhere
    assert nf.pair_table(noisy).empty
    assert nf.oracle_per_nucleus(noisy).empty
