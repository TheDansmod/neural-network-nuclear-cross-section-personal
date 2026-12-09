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

"""The true nested-CV check of the out-of-bag recalibration shortcut (plan 4.3)."""

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from nn_nuclear_xs.models import nested_check
from nn_nuclear_xs.models.data import FEATURE_SETS, TrainingTable
from nn_nuclear_xs.models.nested_check import NestedEnsembleCheck
from nn_nuclear_xs.models.splits import Fold
from nn_nuclear_xs.models.synthetic import FEATURES, SyntheticSpec, synthetic_table
from nn_nuclear_xs.models.uq import DeepEnsemble, UQParams

SMALL = UQParams(hidden=[16], dropout=0.0, max_epochs=150, patience=50, n_members=3, seed=2)


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """One thread per test."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(previous)


def test_inner_renormalisation_excludes_outer_and_inner_test_nuclei(monkeypatch) -> None:  # noqa: ANN001
    """The factors of an inner fold must not see the outer test nuclei either (plan D15)."""
    seen: list[tuple[str, ...]] = []

    def fake(points: pd.DataFrame, fold: Fold, config: object) -> pd.DataFrame:  # noqa: ARG001
        seen.append(fold.test_nuclei)
        return points.copy()

    monkeypatch.setattr(nested_check, "fold_normalised_points", fake)
    monkeypatch.setattr(nested_check, "total_uncertainty", lambda f: f["dy"])
    frame = pd.DataFrame({"nucleus": list("aabbccdd"), "dy": 1.0})
    table = TrainingTable(frame, FEATURE_SETS["core"], "all")
    inner = Fold("i", train=np.array([0, 1]), test=np.array([2, 3]), test_nuclei=("b",))
    nested_check.inner_table(table, inner)  # outer train = a, b; outer test = c, d
    assert set(seen[0]) == {"b", "c", "d"}


def test_nested_check_predicts_every_training_nucleus_once(monkeypatch) -> None:  # noqa: ANN001
    """Inner folds partition the outer training nuclei; outer predictions = the ensemble's."""
    monkeypatch.setattr(nested_check, "inner_table", lambda table, inner: table)  # noqa: ARG005
    table, _ = synthetic_table(SyntheticSpec(masses=tuple(float(a) for a in range(120, 170, 4))))
    nuclei = table.frame["nucleus"].to_numpy()
    rows = np.flatnonzero(~np.isin(nuclei, ["60-120", "60-124"])).astype(np.int64)
    test = np.flatnonzero(np.isin(nuclei, ["60-120", "60-124"])).astype(np.int64)
    check = NestedEnsembleCheck(SMALL, FEATURES, inner_k=3)
    check.fit(table, rows)
    inner = check.inner_predictions
    assert inner is not None
    assert sorted(inner["nucleus"].unique()) == sorted(set(nuclei[rows]))
    assert inner.groupby("nucleus")["inner_fold"].nunique().eq(1).all()
    plain = DeepEnsemble(replace(SMALL), FEATURES)
    plain.fit(table, rows)
    pd.testing.assert_frame_equal(check.predict(table, test), plain.predict(table, test))
