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

"""TALYS and analytic baselines (plan 3.2 baselines 1-4; T5.2 interpolation)."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from nn_nuclear_xs.models.data import FeatureSet, TrainingTable
from nn_nuclear_xs.models.talys_baseline import (
    AnalyticBaseline,
    TalysBaseline,
    interpolate_log_linear,
    neutron_branching,
    talys_at_points,
)


def test_interpolation_is_exact_at_nodes_and_log_linear_between() -> None:
    """Nodes are reproduced; between positive nodes ln(sigma) is linear in E."""
    e = np.array([4.0, 5.0, 6.0])
    s = np.array([10.0, 100.0, 50.0])
    assert np.allclose(interpolate_log_linear(e, s, e), s)
    assert interpolate_log_linear(e, s, [4.5])[0] == pytest.approx(np.sqrt(10.0 * 100.0))


def test_interpolation_falls_back_to_linear_at_zero() -> None:
    """A zero node (at or below threshold) gives linear interpolation, never NaN."""
    out = interpolate_log_linear([4.0, 5.0, 6.0], [0.0, 10.0, 20.0], [4.0, 4.25, 5.5])
    # 4.25 MeV: linear (node 0 is 0); 5.5 MeV: both nodes positive, log-linear
    assert np.allclose(out, [0.0, 2.5, np.sqrt(10.0 * 20.0)])


def test_interpolation_refuses_extrapolation_and_bad_nodes() -> None:
    """No extrapolation outside the grid; nodes must increase."""
    with pytest.raises(ValueError, match="outside the grid"):
        interpolate_log_linear([4.0, 5.0], [1.0, 2.0], [5.5])
    with pytest.raises(ValueError, match="strictly increasing"):
        interpolate_log_linear([4.0, 4.0], [1.0, 2.0], [4.0])


@settings(max_examples=50, deadline=None)
@given(
    st.lists(st.floats(0.1, 500.0), min_size=2, max_size=12),
    st.floats(0.0, 1.0),
)
def test_interpolation_is_bounded_by_neighbouring_nodes(values: list[float], t: float) -> None:
    """Monotone between monotone nodes: the value lies between its two neighbours."""
    e = np.arange(len(values), dtype=float) + 4.0
    s = np.array(values)
    x = e[0] + t * (e[-1] - e[0])
    i = min(int(np.floor(x - e[0])), len(e) - 2)
    out = interpolate_log_linear(e, s, [x])[0]
    lo, hi = sorted((s[i], s[i + 1]))
    assert lo * (1 - 1e-9) <= out <= hi * (1 + 1e-9)


def talys_table() -> pd.DataFrame:
    """Two variants for one nucleus (60-144), S_n = 7.8, S_2n = 14.5 MeV."""
    e = np.arange(4.0, 30.01, 0.25)
    absorbed = 300.0 * np.exp(-0.5 * ((e - 15.0) / 2.5) ** 2) + 1.0
    p_n = np.where(e < 7.8, 0.0, np.where(e < 14.5, 0.98, np.clip(1.0 - (e - 14.5) / 6, 0.2, 1)))
    rows = []
    for variant, scale in (("global", 1.0), ("default", 1.1)):
        rows.append(
            pd.DataFrame(
                {
                    "variant": variant,
                    "z": 60,
                    "a": 144,
                    "energy_mev": e,
                    "xs_gn_mb": scale * absorbed * p_n,
                    "xs_abs_mb": absorbed,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def point_table(energies: list[float]) -> TrainingTable:
    """Data points of 60-144 at the given energies, with an SMLO-like sigma_abs column."""
    e = np.array(energies)
    frame = pd.DataFrame(
        {
            "z": 60,
            "a": 144,
            "nucleus": "60-144",
            "energy_mev": e,
            "target_s_n": 7.8,
            "target_s_2n": 14.5,
            "sigma_abs_smlo_deflib": 200.0,
            "sigma_norm_mb": 100.0,
            "dy": 5.0,
        }
    )
    return TrainingTable(frame, FeatureSet("none", ()), "all")


def test_talys_baseline_interpolates_its_variant() -> None:
    """The chosen variant at the data energies; 0 below S_n; leaky variant flagged."""
    talys = talys_table()
    table = point_table([7.0, 10.0, 15.0, 20.125])
    rows = np.arange(4)
    pred = TalysBaseline("global", talys).predict(table, rows)["pred_mb"].to_numpy()
    expected = talys_at_points(talys, table.frame, "global")
    assert pred[0] == 0.0
    assert np.allclose(pred[1:], expected[1:])
    leaky = TalysBaseline("default", talys).predict(table, rows)["pred_mb"].to_numpy()
    assert np.allclose(leaky[1:], 1.1 * pred[1:])


def test_missing_variant_or_nucleus_raises() -> None:
    """A nucleus without a run of the variant is an error, not a silent NaN."""
    talys = talys_table()
    table = point_table([10.0])
    with pytest.raises(KeyError, match="no TALYS runs"):
        talys_at_points(talys, table.frame, "global_ld2")
    other = table.frame.assign(a=146, nucleus="60-146")
    with pytest.raises(KeyError, match="no run for nuclei"):
        talys_at_points(talys, other, "global")


def test_neutron_branching_is_clipped_to_unit_interval() -> None:
    """P_n in [0, 1] even where TALYS's sigma(gamma,n) slightly exceeds sigma_abs (D8)."""
    talys = talys_table()
    bump = talys["variant"] == "global"
    talys.loc[bump, "xs_gn_mb"] = talys.loc[bump, "xs_abs_mb"] * 1.01
    p_n = neutron_branching(talys, point_table([10.0, 16.0]).frame, "global")
    assert np.allclose(p_n, 1.0)


def test_analytic_baseline() -> None:
    """sigma_abs below S_2n exactly, sigma_abs x TALYS P_n above, 0 below S_n."""
    talys = talys_table()
    table = point_table([7.0, 10.0, 14.0, 17.0, 25.0])
    pred = AnalyticBaseline(talys).predict(table, np.arange(5))["pred_mb"].to_numpy()
    assert pred[0] == 0.0
    assert np.allclose(pred[1:3], 200.0)
    expected_p_n = np.clip(1.0 - (np.array([17.0, 25.0]) - 14.5) / 6, 0.2, 1)
    assert np.allclose(pred[3:], 200.0 * expected_p_n, rtol=1e-3)
    with pytest.raises(ValueError, match="data-independent"):
        AnalyticBaseline(talys, "default")
