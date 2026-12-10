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

"""The isotopic-smoothness check follows the physics trend along a chain (plan 5C, C7)."""

import numpy as np
import pandas as pd

from nn_nuclear_xs.models.predict import _isotopic_smoothness


def _chain(reference: list[float] | None) -> pd.DataFrame:
    """Er-like chain: integrals fall with A; A = 166 measured, the others not."""
    a = [162, 164, 166, 168, 170]
    integral = [2150.0, 2100.0, 1950.0, 1770.0, 1480.0]
    return pd.DataFrame(
        {
            "z": 68,
            "a": a,
            "label": [f"Er-{x}" for x in a],
            "has_data": [x == 166 for x in a],
            "integral_mb_mev": integral,
            "integral_std_mb_mev": 30.0,
            "reference_integral_mb_mev": reference or np.nan,
        }
    )


def test_trend_predicted_by_talys_is_not_flagged() -> None:
    """Prediction = TALYS x 1.2 along the chain: smooth in the ratio, so nothing fails."""
    talys = [x / 1.2 for x in (2150.0, 2100.0, 1950.0, 1770.0, 1480.0)]
    out = _isotopic_smoothness(_chain(talys)).set_index("a")
    assert out["ok_smooth"].all()
    assert out.loc[170, "smooth_quantity"] == "integral / TALYS"


def test_raw_integral_fallback_flags_extrapolated_trend() -> None:
    """Without a reference the old behaviour remains: a single neighbour, any trend fails."""
    out = _isotopic_smoothness(_chain(None)).set_index("a")
    assert not out.loc[170, "ok_smooth"]
    assert out.loc[170, "smooth_quantity"] == "integral"


def test_ratio_jump_is_still_flagged() -> None:
    """A real step against the physics trend (ratio 1.2 -> 1.6) is still caught."""
    talys = [x / 1.2 for x in (2150.0, 2100.0, 1950.0, 1770.0, 1480.0)]
    frame = _chain(talys)
    frame.loc[frame["a"] == 170, "integral_mb_mev"] = 1480.0 * 1.6 / 1.2
    assert not _isotopic_smoothness(frame).set_index("a").loc[170, "ok_smooth"]
