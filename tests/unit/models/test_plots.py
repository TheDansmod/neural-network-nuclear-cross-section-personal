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

"""Standard plots: energies on the x-axis, thresholds marked, files written."""

from pathlib import Path

import numpy as np
import pandas as pd

from nn_nuclear_xs.evaluation.plots import (
    plot_cross_section,
    plot_reliability,
    plot_residual_heatmap,
    save,
)


def _points() -> pd.DataFrame:
    e = np.array([9.0, 12.0, 8.5, 15.0])  # deliberately unsorted
    return pd.DataFrame(
        {
            "energy_mev": e,
            "sigma_norm_mb": [20.0, 150.0, 10.0, 250.0],
            "dy": [2.0, 8.0, 1.0, 10.0],
            "source_class": ["LCS", "ARAD", "LCS", "BREMS"],
            "s_n": 8.14,
            "s_2n": 14.0,
            "pred_mb": [22.0, 140.0, 12.0, 260.0],
        }
    )


def test_cross_section_plot_uses_energy_axis(tmp_path: Path) -> None:
    """The model line's x data are the sorted energies, never 0..n-1 (thesis Fig. 7 bug)."""
    fig = plot_cross_section(_points(), "Sm-148")
    ax = fig.axes[0]
    (model,) = [line for line in ax.get_lines() if line.get_label() == "model"]
    assert np.allclose(model.get_xdata(), [8.5, 9.0, 12.0, 15.0])
    assert np.allclose(model.get_ydata(), [12.0, 22.0, 140.0, 260.0])
    assert "MeV" in ax.get_xlabel()
    vertical = [
        float(np.asarray(line.get_xdata())[0])
        for line in ax.get_lines()
        if line.get_linestyle() == ":"
    ]
    assert np.allclose(sorted(vertical), [8.14, 14.0])  # S_n and S_2n marked
    assert save(fig, tmp_path / "p.png").stat().st_size > 0


def test_heatmap_and_reliability(tmp_path: Path) -> None:
    """Both figures render and save."""
    per_nucleus = pd.DataFrame(
        {
            "nucleus": ["a", "a", "b"],
            "window": ["W1_threshold", "W3_peak", "W3_peak"],
            "ln_bias": [0.1, -0.2, 0.05],
        }
    )
    save(plot_residual_heatmap(per_nucleus), tmp_path / "h.png")
    save(plot_reliability([0.5, 0.9], [0.45, 0.88]), tmp_path / "r.png")
    assert (tmp_path / "h.png").is_file()
    assert (tmp_path / "r.png").is_file()
