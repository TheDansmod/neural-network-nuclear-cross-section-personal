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

"""The Phase 4 calibration report's recalibration, budget and decision arithmetic."""

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.evaluation import uq_report as u

VARIANCE_PARTS = ["var_model", "var_epistemic", "var_norm", "var_noise"]


def _frame(n_nuclei: int, per: int, scale: float, seed: int) -> pd.DataFrame:
    """Held-out rows whose z are N(0, scale^2) (sd_meas = 1), all in fold f0."""
    rng = np.random.default_rng(seed)
    n = n_nuclei * per
    return pd.DataFrame(
        {
            "nucleus": np.repeat([f"n{i}" for i in range(n_nuclei)], per),
            "window": "W3_peak",
            "z": rng.normal(0, scale, n),
            "sd_meas": 1.0,
            "fold": "f0",
        }
    )


def test_temperature_fitted_on_calibration_rows_restores_nominal_coverage() -> None:
    """With z ~ N(0, 2^2), a T fitted on exchangeable rows makes coverage nominal."""
    calibration = _frame(200, 30, 2.0, seed=1)
    held = _frame(200, 30, 2.0, seed=2)
    recal = {"f0": u.fit_recalibration(calibration)}
    assert recal["f0"].temperature == pytest.approx(2.0, rel=0.03)
    cov = u.recalibrated_coverage(u.apply_recalibration(held, recal)).set_index("level")
    assert cov.loc[0.68, "temperature"] == pytest.approx(0.68, abs=0.02)
    assert cov.loc[0.95, "temperature"] == pytest.approx(0.95, abs=0.01)
    # the conformal guarantee is per nucleus: >= 1 - alpha of nuclei have >= level covered
    assert cov.loc[0.95, "conformal_nuclei_covered"] >= 0.95 - 0.03


def test_conformal_column_is_the_interval_mu_plus_minus_q_sd() -> None:
    """|z_conf| <= half_width(level)  <=>  |z| <= q."""
    held = _frame(5, 4, 1.0, seed=3)
    recal = {"f0": u.Recalibration(1.0, {0.68: 0.7, 0.95: 1.5})}
    out = u.apply_recalibration(held, recal)
    for level, q in ((0.68, 0.7), (0.95, 1.5)):
        inside = out[f"z_conf_{round(100 * level)}"].abs() <= u.half_width(level)
        np.testing.assert_array_equal(inside.to_numpy(), (held["z"].abs() <= q).to_numpy())


def test_paired_decision_prefers_the_better_calibrated_method() -> None:
    """Residuals z ~ N(0, 1) beat z ~ N(0, 3^2) on NLL and on coverage error (same nuclei)."""
    good = u.coverage_table(_frame(60, 40, 1.0, seed=4))
    bad = u.coverage_table(_frame(60, 40, 3.0, seed=5))
    d = u.paired_decision(bad, good, n_boot=2000)
    assert d["n_nuclei"] == 60
    assert d["d_nll_hi"] < 0
    assert d["d_cov_err_hi"] < 0


def test_uncertainty_budget_shares_sum_to_one() -> None:
    """Every window's variance shares add up to 1."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "nucleus": np.repeat(["a", "b"], 10),
            "window": np.tile(["W1_threshold", "W3_peak"], 10),
            **{c: rng.uniform(0.1, 2, 20) for c in VARIANCE_PARTS},
        }
    )
    budget = u.uncertainty_budget(frame)
    np.testing.assert_allclose(budget[VARIANCE_PARTS].sum(axis=1), 1.0)
