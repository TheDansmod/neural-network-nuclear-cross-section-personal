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

"""Gradient-boosted trees on the same features: the strong non-network baseline (plan 3.2).

If the BB-NN cannot beat this, a network is not needed for the point-wise problem.

* target: ln(sigma + 1 mb) (sigma clipped at 0), nucleus-balanced sample weights, so the
  fit is comparable to the BB-NN's balanced loss;
* the number of boosting iterations is chosen on *validation nuclei* (20 % of the
  training nuclei) with ``staged_predict``. scikit-learn's own early stopping would
  validate on random points, i.e. on nuclei it is also training on;
* prediction exp(.) - 1, clipped at 0, and exactly 0 below S_n.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger as log
from sklearn.ensemble import HistGradientBoostingRegressor

from nn_nuclear_xs.models.data import TrainingTable
from nn_nuclear_xs.models.nn import nucleus_weights, split_validation_nuclei

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class GBTParams:
    """Settings of the boosted trees."""

    max_iter: int = 1000
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    seed: int = 0

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "GBTParams":
        """Build from ``[model.params]`` (unknown keys are an error)."""
        unknown = sorted(set(params) - set(cls.__dataclass_fields__) - {"drop_groups"})
        if unknown:
            msg = f"unknown GBT parameter(s): {unknown}"
            raise ValueError(msg)
        return cls(**{k: v for k, v in params.items() if k in cls.__dataclass_fields__})


class GBTModel:
    """Histogram gradient boosting (implements training.Model)."""

    def __init__(self, params: GBTParams, columns: tuple[str, ...]) -> None:
        """Remember the settings and the feature columns."""
        self.params = params
        self.columns = columns
        self.model: HistGradientBoostingRegressor | None = None
        self.n_iter = 0

    def _regressor(self, max_iter: int) -> HistGradientBoostingRegressor:
        p = self.params
        return HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=p.learning_rate,
            max_leaf_nodes=p.max_leaf_nodes,
            min_samples_leaf=p.min_samples_leaf,
            l2_regularization=p.l2_regularization,
            early_stopping=False,
            random_state=p.seed,
        )

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Pick the iteration count on validation nuclei, then refit on all ``rows``."""
        frame = table.frame
        fit_rows, val_rows = split_validation_nuclei(frame["nucleus"], rows, self.params.seed)

        def xyw(
            r: IntArray,
        ) -> tuple[pd.DataFrame, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            sub = frame.iloc[r]
            y = np.log(np.clip(sub["sigma_norm_mb"].to_numpy(), 0.0, None) + 1.0)
            return sub.loc[:, list(self.columns)], y, nucleus_weights(sub["nucleus"])

        x_fit, y_fit, w_fit = xyw(fit_rows)
        x_val, y_val, w_val = xyw(val_rows)
        probe = self._regressor(self.params.max_iter).fit(x_fit, y_fit, sample_weight=w_fit)
        losses = [
            float(np.sum(w_val * (pred - y_val) ** 2) / np.sum(w_val))
            for pred in probe.staged_predict(x_val)
        ]
        self.n_iter = int(np.argmin(losses)) + 1
        x_all, y_all, w_all = xyw(rows)
        self.model = self._regressor(self.n_iter).fit(x_all, y_all, sample_weight=w_all)
        log.debug(
            "GBT: {} iterations chosen on {} validation nuclei (loss {:.4g})",
            self.n_iter,
            frame["nucleus"].iloc[val_rows].nunique(),
            min(losses),
        )

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """exp(prediction) - 1 mb, clipped at 0 and set to 0 below S_n."""
        if self.model is None:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        frame = table.frame.iloc[rows]
        pred = np.clip(np.expm1(self.model.predict(frame.loc[:, list(self.columns)])), 0.0, None)
        below = frame["energy_mev"].to_numpy() < frame["target_s_n"].to_numpy()
        return pd.DataFrame({"pred_mb": np.where(below, 0.0, pred)})

    def save(self, directory: Path) -> None:
        """Write the settings and the chosen iteration count."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.json").write_text(
            json.dumps({"params": asdict(self.params), "n_iter": self.n_iter}) + "\n"
        )
