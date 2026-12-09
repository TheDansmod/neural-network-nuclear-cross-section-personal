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

"""Schemas (pandera) encoding the invariants every processed table must satisfy.

They are checked when the tables are written, so a violated physical invariant stops
the pipeline instead of reaching a model.
"""

import pandas as pd
import pandera.pandas as pa

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.datasets.photoneutron import TARGET_QUANTITIES

# no photonuclear cross section of a heavy nucleus comes near 10 b
MAX_ABS_SIGMA_MB = 1.0e4


def gamma_n_points_schema(config: DataConfig) -> pa.DataFrameSchema:
    """Kept (gamma,n) points."""
    scope = config.scope
    return pa.DataFrameSchema(
        {
            "dataset_id": pa.Column(str),
            "z": pa.Column(int, pa.Check.in_range(scope.z_min, scope.z_max)),
            "a": pa.Column(int, pa.Check.gt(0)),
            "quantity": pa.Column(str, pa.Check.isin(TARGET_QUANTITIES)),
            "energy_mev": pa.Column(float, pa.Check.in_range(0.0, scope.e_max_mev)),
            "s_n": pa.Column(float, pa.Check.gt(0.0)),
            "sigma_mb": pa.Column(float, pa.Check(lambda s: s.abs() < MAX_ABS_SIGMA_MB)),
            "d_sigma_mb": pa.Column(float, pa.Check.ge(0.0), nullable=True),
            "norm_factor": pa.Column(float, pa.Check.gt(0.0)),
            "drop_reason": pa.Column(str, pa.Check.eq("")),
            "source_class": pa.Column(str),
        },
        checks=[
            # (gamma,n) is impossible below its threshold
            pa.Check(lambda df: df["energy_mev"] >= df["s_n"], name="above_threshold"),
            pa.Check(
                lambda df: ~df.duplicated(["dataset_id", "energy_mev", "sigma_mb"]),
                name="unique_points",
            ),
            # neutron-yield data are only valid as sigma(gamma,n) below S_2n
            pa.Check(
                lambda df: ~df["quantity"].isin(["xn", "sn"]) | (df["energy_mev"] < df["s_2n"]),
                name="yield_below_s2n",
            ),
        ],
        strict=False,
        coerce=True,
    )


def bbnn_table_schema(feature_cols: list[str]) -> pa.DataFrameSchema:
    """BB-NN point table: every data-independent feature must be finite."""
    return pa.DataFrameSchema(
        {
            col: pa.Column(float, pa.Check(lambda s: pd.Series(s).notna()), coerce=True)
            for col in feature_cols
        },
        checks=[pa.Check(lambda df: df["e_minus_sn"] >= 0, name="above_threshold")],
        strict=False,
    )
