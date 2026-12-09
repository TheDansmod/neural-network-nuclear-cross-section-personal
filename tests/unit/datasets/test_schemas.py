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

"""The output schemas reject physically invalid tables."""

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.datasets.schemas import bbnn_table_schema, gamma_n_points_schema


def _valid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset_id": ["A-001-0", "A-001-0"],
            "z": [62, 62],
            "a": [148, 148],
            "quantity": ["gn", "xn"],
            "energy_mev": [9.0, 10.0],
            "s_n": [8.14, 8.14],
            "s_2n": [14.0, 14.0],
            "sigma_mb": [30.0, 50.0],
            "d_sigma_mb": [1.0, np.nan],
            "norm_factor": [1.0, 1.1],
            "drop_reason": ["", ""],
            "source_class": ["LCS", "ARAD"],
        }
    )


def test_valid_table_passes() -> None:
    """A consistent table validates."""
    gamma_n_points_schema(DataConfig()).validate(_valid())


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("energy_mev", 7.0),  # below S_n
        ("quantity", "g2n"),  # auxiliary quantity
        ("drop_reason", "x"),  # a dropped point leaking into the output
        ("norm_factor", 0.0),
    ],
)
def test_invalid_rows_rejected(column: str, value: object) -> None:
    """Each physical invariant is enforced."""
    bad = _valid()
    bad.loc[0, column] = value
    with pytest.raises(pandera.errors.SchemaError):
        gamma_n_points_schema(DataConfig()).validate(bad)


def test_yield_data_above_s2n_rejected() -> None:
    """Neutron-yield data are not (gamma,n) above S_2n."""
    bad = _valid()
    bad.loc[1, "energy_mev"] = 14.5
    with pytest.raises(pandera.errors.SchemaError):
        gamma_n_points_schema(DataConfig()).validate(bad)


def test_bbnn_schema_requires_finite_features() -> None:
    """A missing feature value is an error, not something to impute silently."""
    table = pd.DataFrame({"f": [1.0, np.nan], "e_minus_sn": [0.5, 1.0]})
    with pytest.raises(pandera.errors.SchemaError):
        bbnn_table_schema(["f"]).validate(table)
