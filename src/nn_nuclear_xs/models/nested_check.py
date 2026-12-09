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

"""True nested CV for the Phase 4 recalibration: the check of the out-of-bag shortcut.

Plan 4.3, decision 1 (2026-12-09): the variance temperature and the conformal scale are
fitted on the ensemble's *out-of-bag* predictions instead of on inner folds. This model
(kind ``bbnn_ensemble_nested``) does the plan's original procedure once, so the shortcut can
be compared with it (``reports/uq_calibration.md``):

* the outer fold is fitted exactly as ``bbnn_ensemble`` does (same seeds, so its outer
  predictions and OOB file equal those of the ``bbnn_ensemble`` run with the same seed);
* in addition, ``inner_k`` nucleus folds of the outer training nuclei are made
  (``models.splits.inner_folds``); for each, the targets are renormalised **without the
  outer and the inner test nuclei** (as ``_fold_table`` does for an outer fold, plan D15),
  a full ensemble is fitted on the inner training nuclei and the inner test nuclei are
  predicted. These inner predictions (``inner_predictions.parquet``) are what a nested
  recalibration is fitted on.

Cost: (1 + inner_k) ensembles per outer fold.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.models.data import TrainingTable, total_uncertainty
from nn_nuclear_xs.models.normalisation_check import fold_normalised_points
from nn_nuclear_xs.models.splits import Fold, inner_folds
from nn_nuclear_xs.models.uq import DeepEnsemble, UQParams

IntArray = npt.NDArray[np.int64]


def inner_table(table: TrainingTable, inner: Fold) -> TrainingTable:
    """Return the table renormalised without every nucleus outside the inner training set."""
    nuclei = table.frame["nucleus"].to_numpy()
    held = sorted(set(nuclei) - set(nuclei[inner.train]))
    fold = Fold(name=inner.name, train=inner.train, test=inner.test, test_nuclei=tuple(held))
    frame = fold_normalised_points(table.frame, fold, DataConfig())
    frame["dy"] = total_uncertainty(frame)
    return TrainingTable(frame, table.feature_set, table.point_filter)


class NestedEnsembleCheck:
    """A deep ensemble on the outer fold plus full ensembles on its inner folds."""

    def __init__(self, params: UQParams, columns: tuple[str, ...], inner_k: int = 4) -> None:
        """Remember the ensemble settings and the number of inner folds."""
        self.params, self.columns, self.inner_k = params, columns, inner_k
        self.outer = DeepEnsemble(params, columns)
        self.inner_predictions: pd.DataFrame | None = None

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Fit the outer ensemble, then one ensemble per inner fold (predicting its test)."""
        self.outer.fit(table, rows)
        outer = Fold(name="outer", train=rows, test=np.array([], dtype=np.int64), test_nuclei=())
        parts = []
        for i, inner in enumerate(
            inner_folds(table.frame, outer, k=self.inner_k, seed=self.params.seed)
        ):
            sub = inner_table(table, inner)
            ensemble = DeepEnsemble(self.params, self.columns)
            ensemble.fit(sub, inner.train)
            pred = ensemble.predict(sub, inner.test)
            held = sub.frame.iloc[inner.test].reset_index(drop=True)
            parts.append(pd.concat([held, pred], axis=1).assign(inner_fold=i))
            log.info("Nested check: inner fold {} predicted {} points", i, len(inner.test))
        self.inner_predictions = pd.concat(parts, ignore_index=True)

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Outer-fold predictions of the outer ensemble."""
        return self.outer.predict(table, rows)

    def save(self, directory: Path) -> None:
        """Save the outer ensemble (with its OOB file) and ``inner_predictions.parquet``."""
        self.outer.save(directory)
        if self.inner_predictions is not None:
            self.inner_predictions.to_parquet(directory / "inner_predictions.parquet")
