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

"""Cross-validation splits and fold-aware scaling (plan T2.1, T2.2)."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from nn_nuclear_xs.models.preprocessing import FeatureScaler, fit_fold_scaler
from nn_nuclear_xs.models.splits import (
    Fold,
    check_fold,
    element_out,
    experiment_out,
    inner_folds,
    make_folds,
    nucleus_kfold,
    thesis_split,
)

from .conftest import toy_frame


def _nuclei(frame: pd.DataFrame, rows: np.ndarray) -> set[str]:
    return set(frame["nucleus"].to_numpy()[rows])


def test_nucleus_kfold_partitions_nuclei(frame: pd.DataFrame) -> None:
    """T2.1: no nucleus on both sides; each nucleus tested exactly once; rows partitioned."""
    folds = nucleus_kfold(frame, k=5, seed=1)
    tested = [n for fold in folds for n in fold.test_nuclei]
    assert sorted(tested) == sorted(frame["nucleus"].unique())
    for fold in folds:
        assert not _nuclei(frame, fold.train) & _nuclei(frame, fold.test)
        assert len(fold.train) + len(fold.test) == len(frame)


def test_nucleus_kfold_balances_nuclei_and_lanthanides(frame: pd.DataFrame) -> None:
    """Fold sizes differ by at most one nucleus; lanthanides are spread evenly."""
    folds = nucleus_kfold(frame, k=5, seed=3)
    sizes = [len(f.test_nuclei) for f in folds]
    assert max(sizes) - min(sizes) <= 1
    lanthanide = set(frame.loc[frame["is_lanthanide"], "nucleus"])
    per_fold = [len(set(f.test_nuclei) & lanthanide) for f in folds]
    assert max(per_fold) - min(per_fold) <= 1


def test_splits_are_deterministic(frame: pd.DataFrame) -> None:
    """T2.1: the same seed gives the same folds; another seed (almost surely) not."""
    a = nucleus_kfold(frame, k=5, seed=7)
    b = nucleus_kfold(frame, k=5, seed=7)
    c = nucleus_kfold(frame, k=5, seed=8)
    assert [f.test_nuclei for f in a] == [f.test_nuclei for f in b]
    assert [f.test_nuclei for f in a] != [f.test_nuclei for f in c]


def test_element_out_holds_out_every_isotope(frame: pd.DataFrame) -> None:
    """T2.1: no isotope of the held-out element is in training."""
    folds = element_out(frame)
    assert len(folds) == frame.loc[frame["is_lanthanide"], "z"].nunique()
    for fold in folds:
        z = frame["z"].to_numpy()
        held = set(z[fold.test])
        assert len(held) == 1
        assert not held & set(z[fold.train])


def test_experiment_out_holds_out_all_nuclei_of_the_experiment(frame: pd.DataFrame) -> None:
    """Every nucleus measured by the experiment is on the test side, with all its points."""
    folds = experiment_out(frame)
    assert folds
    for fold in folds:
        entry = fold.name.removeprefix("experiment_out_")
        measured = set(frame.loc[frame["entry"] == entry, "nucleus"])
        assert set(fold.test_nuclei) == measured
        assert not _nuclei(frame, fold.train) & measured


def test_thesis_split_requires_sm149() -> None:
    """The thesis split holds out Sm-149 only, and fails clearly without it."""
    frame = toy_frame()
    with pytest.raises(ValueError, match="Sm-149"):
        thesis_split(frame)
    sm = frame.iloc[:5].assign(z=62, a=149, nucleus="62-149")
    (fold,) = thesis_split(pd.concat([sm, frame.iloc[5:]], ignore_index=True))
    assert fold.test_nuclei == ("62-149",)


def test_inner_folds_stay_inside_outer_train(frame: pd.DataFrame) -> None:
    """T2.1: inner folds use outer-training rows only, and split them by nucleus."""
    for outer in nucleus_kfold(frame, k=5, seed=0):
        inner = inner_folds(frame, outer, k=4, seed=0)
        assert len(inner) == 4
        covered = np.concatenate([f.test for f in inner])
        assert set(covered) == set(outer.train)
        for fold in inner:
            assert set(fold.train) <= set(outer.train)
            assert set(fold.test) <= set(outer.train)
            assert not _nuclei(frame, fold.train) & _nuclei(frame, fold.test)
            assert not set(fold.test_nuclei) & set(outer.test_nuclei)


def test_check_fold_detects_leaks(frame: pd.DataFrame) -> None:
    """A fold with a nucleus on both sides is rejected."""
    good = nucleus_kfold(frame, k=5)[0]
    leaky = Fold("bad", np.append(good.train, good.test[0]), good.test, good.test_nuclei)
    with pytest.raises(AssertionError, match="nuclei in train and test"):
        check_fold(frame, leaky)


def test_make_folds_rejects_unknown_scheme(frame: pd.DataFrame) -> None:
    """A typo in a config's split scheme fails."""
    with pytest.raises(KeyError, match="unknown split scheme"):
        make_folds(frame, "random_points")


# ---- T2.2: scaler fitted on the training fold only -----------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    n_nuclei=st.integers(min_value=6, max_value=30),
    points=st.integers(min_value=1, max_value=6),
    k=st.integers(min_value=2, max_value=5),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_scaler_sees_training_rows_only(n_nuclei: int, points: int, k: int, seed: int) -> None:
    """For random group layouts the fold scaler depends on the training rows only.

    It equals a scaler fitted on the train rows alone, and changing the test rows'
    features does not change it.
    """
    frame = toy_frame(n_nuclei, points, seed)
    for fold in nucleus_kfold(frame, k=k, seed=seed):
        scaler = fit_fold_scaler(frame, fold.train, ["x1", "x2"])
        alone = FeatureScaler(columns=("x1", "x2")).fit(frame.iloc[fold.train])
        assert np.allclose(scaler.mean_, alone.mean_)
        assert np.allclose(scaler.scale_, alone.scale_)
        poisoned = frame.copy()
        poisoned.loc[poisoned.index[fold.test], ["x1", "x2"]] = 1e6
        again = fit_fold_scaler(poisoned, fold.train, ["x1", "x2"])
        assert np.allclose(again.mean_, scaler.mean_)


def test_scaler_log1p_and_constant_columns() -> None:
    """log1p before standardising; a constant column becomes 0 (scale 1), not NaN."""
    x = pd.DataFrame({"sigma_abs_smlo_deflib": [0.0, np.e - 1, np.e**2 - 1], "c": [3.0] * 3})
    scaler = FeatureScaler(columns=("sigma_abs_smlo_deflib", "c")).fit(x)
    assert np.allclose(scaler.mean_, [1.0, 3.0])
    out = scaler.transform(x)
    assert np.allclose(out[:, 1], 0.0)
    assert np.allclose(out[:, 0], [-np.sqrt(1.5), 0.0, np.sqrt(1.5)])


def test_scaler_refuses_misuse() -> None:
    """Transform before fit, and negative values in a log1p column, both raise."""
    x = pd.DataFrame({"sigma_abs_smlo_deflib": [1.0, -2.0]})
    with pytest.raises(RuntimeError, match="before fit"):
        FeatureScaler(columns=("sigma_abs_smlo_deflib",)).transform(x)
    with pytest.raises(ValueError, match="negative"):
        FeatureScaler(columns=("sigma_abs_smlo_deflib",)).fit(x)
