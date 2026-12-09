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

"""Energy windows, metrics, bootstrap, paired comparison, uncertainty, feature sets.

Plan tests T2.3 (hand-computed metrics, window boundaries), T2.4 (bootstrap behaviour) and
T2.5 (windows depend only on data-independent inputs).
"""

import inspect

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.evaluation.metrics import (
    bootstrap_ci,
    paired_comparison,
    per_nucleus_metrics,
    summarise,
)
from nn_nuclear_xs.evaluation.windows import Window, assign_windows
from nn_nuclear_xs.models.data import (
    FEATURE_SETS,
    LEAKY_COLUMN,
    POINT_FILTERS,
    total_uncertainty,
)

# Sm-148-like target: S_n 8.14, S_2n 14.0; spherical GDR at 15 MeV, width 4.8 MeV
GDR = {"gdr_e1": 15.0, "gdr_w1": 4.8, "gdr_e2": 15.0, "gdr_w2": 4.8, "gdr_s2": 0.0}


def _windows(energies: list[float], **gdr: float) -> list[str]:
    return list(assign_windows(energies, s_n=8.14, s_2n=14.0, **{**GDR, **gdr}))


def test_window_boundaries() -> None:
    """T2.3: W1 ends exactly at S_n + 3 (exclusive); W4 starts exactly at S_2n."""
    w = _windows([8.14, 11.13999, 11.14, 12.6, 12.59, 13.99, 14.0, 25.0])
    assert w == [
        Window.THRESHOLD,  # at S_n
        Window.THRESHOLD,  # just below S_n + 3
        Window.FLANK,  # S_n + 3 exactly: no longer threshold; below the peak window
        Window.PEAK,  # E_1 - Gamma_1/2 = 12.6 exactly
        Window.FLANK,
        Window.PEAK,
        Window.ABOVE_S2N,  # S_2n exactly
        Window.ABOVE_S2N,  # precedence: above S_2n wins over everything
    ]


def test_deformed_peak_window_spans_both_components() -> None:
    """With S_2 > 0 the peak window runs from E_1 - G_1/2 to E_2 + G_2/2."""
    w = assign_windows(
        [12.0, 13.5],
        s_n=6.0,
        s_2n=30.0,
        gdr_e1=12.5,
        gdr_w1=3.0,
        gdr_e2=15.5,
        gdr_w2=5.0,
        gdr_s2=0.8,
    )
    assert list(w) == [Window.PEAK, Window.PEAK]
    spherical = assign_windows(
        [17.0], s_n=6.0, s_2n=30.0, gdr_e1=12.5, gdr_w1=3.0, gdr_e2=15.5, gdr_w2=5.0, gdr_s2=0.0
    )
    assert list(spherical) == [Window.FLANK]


def test_windows_use_only_data_independent_inputs() -> None:
    """T2.5: no argument of assign_windows is a measured quantity."""
    params = set(inspect.signature(assign_windows).parameters)
    assert params == {"energy", "s_n", "s_2n", "gdr_e1", "gdr_w1", "gdr_e2", "gdr_w2", "gdr_s2"}
    assert not any(p.startswith(("sigma", "d_sigma", "y", "dy", "pred")) for p in params)


def _toy(
    pred: list[float], y: list[float], dy: list[float], nucleus: str = "60-144"
) -> pd.DataFrame:
    return pd.DataFrame(
        {"nucleus": nucleus, "window": "W3_peak", "pred_mb": pred, "sigma_norm_mb": y, "dy": dy}
    )


def test_per_nucleus_metrics_by_hand() -> None:
    """T2.3: chi^2/N, ln-RMS and ln-bias against hand calculation."""
    frame = _toy([110.0, 50.0, 30.0], [100.0, 50.0, 8.0], [10.0, 5.0, 5.0])
    out = per_nucleus_metrics(frame).set_index("window")
    for window in ("W3_peak", "all"):
        row = out.loc[window]
        # chi = (1, 0, 4.4): mean of squares
        assert row["chi2_per_point"] == pytest.approx((1 + 0 + 4.4**2) / 3)
        # the third point (8 mb < 2 x 5 mb) is excluded from the log ratios
        assert row["n_ratio_points"] == 2
        assert row["ln_rms"] == pytest.approx(np.log(1.1) / np.sqrt(2))
        assert row["ln_bias"] == pytest.approx(np.log(1.1) / 2)


def test_coverage_and_width() -> None:
    """Coverage = fraction of measurements inside [lo, hi]; width = mean(hi - lo)."""
    frame = _toy([100.0, 100.0], [100.0, 200.0], [10.0, 10.0]).assign(
        lo=[90.0, 90.0], hi=[110.0, 130.0]
    )
    out = per_nucleus_metrics(frame, interval_columns=("lo", "hi")).set_index("window")
    assert out.loc["all", "coverage"] == pytest.approx(0.5)
    assert out.loc["all", "mean_width"] == pytest.approx(30.0)


def test_bootstrap_known_answers() -> None:
    """T2.4: a constant gives a zero-width interval; the mean of N(0,1) gets ~ +-1.96/sqrt(n)."""
    assert bootstrap_ci([3.0] * 10) == (3.0, 3.0, 3.0)
    values = np.random.default_rng(0).normal(size=400)
    est, lo, hi = bootstrap_ci(values, n_boot=5000, seed=1)
    assert lo < est < hi
    assert hi - lo == pytest.approx(2 * 1.96 / np.sqrt(400), rel=0.15)
    assert np.isnan(bootstrap_ci([np.nan])[0])


def _models(n: int = 30) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(2)
    frames = []
    for i in range(n):
        y = rng.uniform(50, 300, size=8)
        frames.append(_toy(list(y), list(y), [5.0] * 8, nucleus=f"60-{100 + i}"))
    exact = pd.concat(frames, ignore_index=True)
    same = exact.copy()
    shifted = exact.assign(pred_mb=exact["pred_mb"] * 1.1)
    return per_nucleus_metrics(exact), per_nucleus_metrics(same), per_nucleus_metrics(shifted)


def test_paired_comparison_identical_models() -> None:
    """T2.4: identical models: zero difference, interval contains 0, not significant."""
    a, b, _ = _models()
    result = paired_comparison(a, b, "ln_bias", n_boot=2000)
    assert result.mean_difference == 0.0
    assert result.ci_low <= 0.0 <= result.ci_high
    assert not result.significant
    assert np.isnan(result.wilcoxon_p)  # no non-zero difference


def test_paired_comparison_detects_a_10_percent_shift() -> None:
    """T2.4: a model 10 % high has ln-bias = ln 1.1 and loses significantly."""
    exact, _, shifted = _models()
    summary = summarise(shifted, n_boot=2000).set_index(["window", "metric"])
    assert summary.loc[("all", "ln_bias"), "median"] == pytest.approx(np.log(1.1))
    result = paired_comparison(exact, shifted, "ln_bias", n_boot=2000)
    assert result.mean_difference == pytest.approx(-np.log(1.1))
    assert result.significant
    assert result.wilcoxon_p < 0.001


def test_total_uncertainty_does_not_double_count_normalisation() -> None:
    """d_sigma_norm already holds the factor uncertainty; only the documented additions."""
    points = pd.DataFrame(
        {
            "sigma_norm_mb": [100.0, 100.0, 100.0, 100.0],
            "d_sigma_norm_mb": [6.0, 6.0, np.nan, 6.0],
            "norm_status": ["group-factor", "unnormalised", "reference", "reference"],
        }
    )
    dy = total_uncertainty(points).to_numpy()
    assert dy[0] == pytest.approx(6.0)  # not hypot(6, f*100) again
    assert dy[1] == pytest.approx(np.hypot(6.0, 10.0))  # 10 % for unnormalised data sets
    assert dy[2] == pytest.approx(10.0)  # missing: 10 % of sigma
    assert dy[3] == pytest.approx(6.0)


def test_feature_sets() -> None:
    """Core has no microscopic or leaky column; the others add exactly theirs."""
    core = set(FEATURE_SETS["core"].columns)
    assert "sigma_abs_d1m" not in core
    assert LEAKY_COLUMN not in core
    assert set(FEATURE_SETS["core+micro"].columns) - core == {"sigma_abs_d1m"}
    assert set(FEATURE_SETS["leaky_expgdr"].columns) - core == {LEAKY_COLUMN}
    assert FEATURE_SETS["leaky_expgdr"].leaky
    assert not any(s.leaky for name, s in FEATURE_SETS.items() if name != "leaky_expgdr")
    # no target, uncertainty or bookkeeping column is a feature
    for fset in FEATURE_SETS.values():
        assert not {"sigma_mb", "sigma_norm_mb", "d_sigma_mb", "dy", "dataset_id"} & set(
            fset.columns
        )


def test_point_filters() -> None:
    """Each filter keeps what its name says."""
    p = pd.DataFrame(
        {
            "flag_subthreshold_signal": [False, True, False, False],
            "flag_nonpositive": [False, False, True, False],
            "source_class": ["LCS", "BREMS", "ARAD", "BREMS"],
            "norm_status": ["reference", "group-factor", "unnormalised", "group-factor"],
        }
    )
    assert POINT_FILTERS["all"](p).tolist() == [True] * 4
    assert POINT_FILTERS["no_flagged"](p).tolist() == [True, False, False, True]
    assert POINT_FILTERS["no_brems"](p).tolist() == [True, False, True, False]
    assert POINT_FILTERS["reference_quality"](p).tolist() == [True, False, False, False]
