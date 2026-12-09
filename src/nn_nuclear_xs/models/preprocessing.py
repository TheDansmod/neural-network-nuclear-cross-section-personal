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

"""Feature scaling fitted on the training rows of a fold only.

Fitting a scaler on all rows would let the test nuclei's feature distribution shape the
training inputs (a mild leak). :class:`FeatureScaler` is always fitted on
``fold.train`` and then applied to train and test alike.

Optional ``log1p`` columns: the photoabsorption features span 2.4-640 mb over the data
points (checked 2026-12-08: from just above threshold to the GDR peak), so they are
compressed before standardisation. Level densities are already log10 in the table.

Constant columns: scikit-learn's ``StandardScaler`` (1.9.1) sets their scale to 1, so they
become 0 rather than NaN (checked in the tests).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger as log
from sklearn.preprocessing import StandardScaler

# features that are cross sections in mb (positive, heavy-tailed): log1p before scaling
LOG1P_DEFAULT: tuple[str, ...] = ("sigma_abs_smlo_deflib", "sigma_abs_smlo_frdm", "sigma_abs_d1m")


@dataclass
class FeatureScaler:
    """log1p on selected columns, then standardisation (mean 0, standard deviation 1)."""

    columns: tuple[str, ...]
    log1p_columns: tuple[str, ...] = LOG1P_DEFAULT
    _scaler: StandardScaler = field(default_factory=StandardScaler, init=False, repr=False)
    _fitted: bool = field(default=False, init=False, repr=False)

    def _transform_logs(self, x: pd.DataFrame) -> npt.NDArray[np.float64]:
        values = x.loc[:, list(self.columns)].to_numpy(dtype=np.float64, copy=True)
        for i, column in enumerate(self.columns):
            if column in self.log1p_columns:
                if np.any(values[:, i] < 0):
                    msg = f"log1p column {column} has negative values"
                    raise ValueError(msg)
                values[:, i] = np.log1p(values[:, i])
        return values

    def fit(self, x_train: pd.DataFrame) -> "FeatureScaler":
        """Learn means and scales from the training rows only."""
        self._scaler.fit(self._transform_logs(x_train))
        self._fitted = True
        constant = [c for c, s in zip(self.columns, self.scale_, strict=True) if s == 1.0]
        log.debug(
            "Scaler fitted on {} rows, {} features ({} log1p; {} with unit scale, e.g. constant)",
            len(x_train),
            len(self.columns),
            sum(c in self.log1p_columns for c in self.columns),
            len(constant),
        )
        return self

    def transform(self, x: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Apply the fitted transformation (raises if not fitted)."""
        if not self._fitted:
            msg = "FeatureScaler.transform called before fit"
            raise RuntimeError(msg)
        return np.asarray(self._scaler.transform(self._transform_logs(x)), dtype=np.float64)

    @property
    def mean_(self) -> npt.NDArray[np.float64]:
        """Fitted means (after log1p)."""
        return np.asarray(self._scaler.mean_, dtype=np.float64)

    @property
    def scale_(self) -> npt.NDArray[np.float64]:
        """Fitted scales (after log1p)."""
        return np.asarray(self._scaler.scale_, dtype=np.float64)


def fit_fold_scaler(
    x: pd.DataFrame, train_rows: npt.NDArray[np.int64], columns: Sequence[str]
) -> FeatureScaler:
    """Fit a :class:`FeatureScaler` on ``x.iloc[train_rows]`` only."""
    return FeatureScaler(columns=tuple(columns)).fit(x.iloc[train_rows])
