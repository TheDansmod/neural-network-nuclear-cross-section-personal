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

"""Toy point tables for the modelling tests (no built data needed)."""

import numpy as np
import pandas as pd
import pytest


def toy_frame(n_nuclei: int = 20, points_per_nucleus: int = 5, seed: int = 0) -> pd.DataFrame:
    """A table shaped like a prepared training table.

    Nuclei alternate between lanthanides (Z = 57-71) and others (Z = 40-56); experiments
    ("entry") each measure two neighbouring nuclei, so experiment-out folds are non-trivial.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_nuclei):
        z = 57 + (i % 15) if i % 2 == 0 else 40 + (i % 17)
        a = 2 * z + 20 + i
        rows.extend(
            {
                "z": z,
                "a": a,
                "nucleus": f"{z}-{a}",
                "element": z,
                "is_lanthanide": 57 <= z <= 71,
                "entry": f"E{i // 2:04d}",
                "energy_mev": 8.0 + j,
                "sigma_norm_mb": float(rng.uniform(10, 300)),
                "dy": 5.0,
                "window": "W3_peak",
                "x1": float(rng.normal()),
                "x2": float(rng.normal(5, 2)),
            }
            for j in range(points_per_nucleus)
        )
    return pd.DataFrame(rows)


@pytest.fixture
def frame() -> pd.DataFrame:
    """Twenty toy nuclei with five points each."""
    return toy_frame()
