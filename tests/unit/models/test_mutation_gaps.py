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

"""Tests added after the Phase 6 mutation spot check (mutmut), to kill surviving mutants.

Each test pins a boundary or a branch that the earlier tests left free.
"""

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.evaluation.metrics import (
    MIN_PAIRS_FOR_WILCOXON,
    bootstrap_ci,
    paired_comparison,
    point_residuals,
)
from nn_nuclear_xs.physics.constants import SPHERICAL_BETA2_MAX
from nn_nuclear_xs.physics.gdr import gdr_systematics
from nn_nuclear_xs.physics.level_density import LevelDensityTable


def test_bootstrap_interval_is_the_central_percentile_interval() -> None:
    """The interval is the 2.5/97.5 % percentiles of resamples drawn with this seed."""
    v = np.array([0.1, 0.4, 0.2, 0.9, 0.3, 0.7, 0.5])
    est, lo, hi = bootstrap_ci(v, n_boot=500, seed=3)
    rng = np.random.default_rng(3)
    samples = v[rng.integers(0, v.size, size=(500, v.size))].mean(axis=1)
    assert est == pytest.approx(v.mean())
    assert lo == pytest.approx(np.quantile(samples, 0.025))
    assert hi == pytest.approx(np.quantile(samples, 0.975))


def test_bootstrap_median_branch() -> None:
    """statistic='median' gives the median, not the mean, of a skewed sample."""
    v = np.array([0.0, 0.0, 0.0, 1.0, 10.0])
    est, _, _ = bootstrap_ci(v, statistic="median", n_boot=200)
    assert est == 0.0


def test_point_residuals_boundaries() -> None:
    """Exactly 2 sigma is not significant; zero predictions and data below 1 mb behave."""
    pred = np.array([1.0, 0.0, 0.5, 0.5])
    y = np.array([2.0, 5.0, 0.5, 0.5])
    dy = np.array([1.0, 0.1, 0.01, 0.01])  # y = 2 dy exactly for the first point
    _, ln_ratio = point_residuals(pred, y, dy, 2.0)
    assert np.isnan(ln_ratio[0])  # not strictly above 2 dy
    assert np.isnan(ln_ratio[1])  # zero prediction: undefined log ratio
    assert ln_ratio[2] == pytest.approx(0.0)  # 0.5 mb is a valid, significant value
    pred2 = np.array([0.5])
    _, ln2 = point_residuals(pred2, np.array([0.25]), np.array([0.01]), 2.0)
    assert ln2[0] == pytest.approx(np.log(2.0))


def _per_nucleus(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"nucleus": [f"n{i}" for i in range(len(values))], "window": "all", "ln_rms": values}
    )


def test_wilcoxon_needs_the_minimum_number_of_nonzero_pairs() -> None:
    """With exactly MIN_PAIRS_FOR_WILCOXON non-zero differences a p-value is given."""
    n = MIN_PAIRS_FOR_WILCOXON
    a = _per_nucleus([0.3 + 0.01 * i for i in range(n)])
    b = _per_nucleus([0.2] * n)
    assert np.isfinite(paired_comparison(a, b, "ln_rms", n_boot=50).wilcoxon_p)
    a_short = _per_nucleus([0.3 + 0.01 * i for i in range(n - 1)] + [0.2])
    assert np.isnan(paired_comparison(a_short, b, "ln_rms", n_boot=50).wilcoxon_p)


def test_differences_of_exactly_one_count_as_nonzero() -> None:
    """Only zero differences are dropped before the Wilcoxon test."""
    n = MIN_PAIRS_FOR_WILCOXON
    a = _per_nucleus([1.2] * n)
    b = _per_nucleus([0.2] * n)  # every difference is exactly 1
    pc = paired_comparison(a, b, "ln_rms", n_boot=50)
    assert pc.n_nuclei == n
    assert np.isfinite(pc.wilcoxon_p)


def test_spherical_boundary_is_strict() -> None:
    """|beta2| equal to the threshold already gives two components."""
    assert len(gdr_systematics(62, 150, SPHERICAL_BETA2_MAX).components) == 2
    assert len(gdr_systematics(62, 150, 0.5 * SPHERICAL_BETA2_MAX).components) == 1


def test_cumulative_levels_floor_and_first_grid_point() -> None:
    """N < 1 is floored at the ground state (log10 = 0); at u[0] the table value is used."""
    table = LevelDensityTable(
        u=np.array([0.5, 1.0, 2.0]),
        rho=np.array([1.0, 2.0, 4.0]),
        n_cumulative=np.array([0.5, 3.0, 10.0]),
    )
    assert table.log10_n_cumulative(0.5) == pytest.approx(0.0)
    assert table.log10_n_cumulative(1.0) == pytest.approx(np.log10(3.0))
    assert table.log10_n_cumulative(0.1) == pytest.approx(0.0)
