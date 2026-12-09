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

"""Cross-validation splits in which whole nuclei (or elements, or experiments) are held out.

The points of one nucleus are strongly correlated (same physics, often the same
experiment), so a point-level split would test interpolation within a nucleus already
seen. Every split here holds out **whole nuclei**:

* :func:`nucleus_kfold`: k folds of nuclei, lanthanides spread evenly over the folds;
* :func:`element_out`: all isotopes of one element (the honest test for unmeasured
  isotopes: the model has seen no isotope of that element);
* :func:`experiment_out`: all nuclei measured by one multi-isotope experiment (so the
  model cannot learn that experiment's systematics from sister isotopes);
* :func:`thesis_split`: Sm-149 held out, as in the thesis (comparison only);
* :func:`inner_folds`: nucleus folds *inside* an outer training set, for hyper-parameter
  optimisation and early stopping (never touching the outer test nuclei).

Why not scikit-learn's ``GroupKFold`` for the outer folds: it balances the number of
*points* per fold (1.9.1 docs), and points per nucleus range from 9 to 1,400, so the
number of nuclei per fold would vary a lot. Nuclei are therefore dealt out per stratum
(lanthanide or not) after a seeded shuffle.

All functions return :class:`Fold` objects holding integer row positions.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger as log
from sklearn.model_selection import GroupKFold

from nn_nuclear_xs.config.data import LANTHANIDES_Z
from nn_nuclear_xs.physics.nuclide import ELEMENTS

IntArray = npt.NDArray[np.int64]
THESIS_TEST_NUCLEUS = "62-149"  # Sm-149
MIN_TARGETS_PER_EXPERIMENT = 2


@dataclass(frozen=True)
class Fold:
    """One train/test split of the rows of a training table."""

    name: str
    train: IntArray
    test: IntArray
    test_nuclei: tuple[str, ...]


def _fold(frame: pd.DataFrame, name: str, test_nuclei: Iterable[str]) -> Fold:
    held = sorted(set(test_nuclei))
    is_test = frame["nucleus"].isin(held).to_numpy()
    return Fold(
        name=name,
        train=np.flatnonzero(~is_test).astype(np.int64),
        test=np.flatnonzero(is_test).astype(np.int64),
        test_nuclei=tuple(held),
    )


def nucleus_kfold(frame: pd.DataFrame, k: int = 5, seed: int = 0) -> list[Fold]:
    """Split whole nuclei into k folds; each stratum (lanthanide / other) is dealt out evenly.

    Nuclei of each stratum are shuffled with ``seed`` and assigned round-robin, the
    second stratum continuing where the first stopped, so fold sizes differ by at most
    one nucleus overall.
    """
    rng = np.random.default_rng(seed)
    first = frame.drop_duplicates("nucleus")
    lanthanide = dict(zip(first["nucleus"], first["is_lanthanide"].astype(bool), strict=True))
    assignment: dict[str, int] = {}
    position = 0
    for stratum in (True, False):
        nuclei = np.array(sorted(n for n, flag in lanthanide.items() if flag is stratum))
        rng.shuffle(nuclei)
        for nucleus in nuclei:
            assignment[str(nucleus)] = position % k
            position += 1
    folds = [
        _fold(frame, f"nucleus_k{k}_fold{i}", [n for n, f in assignment.items() if f == i])
        for i in range(k)
    ]
    _log_folds(frame, folds)
    return folds


def element_out(frame: pd.DataFrame, elements: Iterable[int] | None = None) -> list[Fold]:
    """One fold per element: all isotopes of that Z held out.

    ``elements`` defaults to every lanthanide with data.
    """
    zs = sorted(
        set(elements)
        if elements is not None
        else frame.loc[frame["z"].between(*LANTHANIDES_Z), "z"].unique().tolist()
    )
    folds = [
        _fold(frame, f"element_out_{ELEMENTS[z]}", frame.loc[frame["z"] == z, "nucleus"].unique())
        for z in zs
    ]
    _log_folds(frame, folds)
    return folds


def experiment_out(
    frame: pd.DataFrame, min_targets: int = MIN_TARGETS_PER_EXPERIMENT
) -> list[Fold]:
    """One fold per experiment (EXFOR entry) that measured at least ``min_targets`` nuclei.

    The test set is every point of those nuclei (from any experiment), so no nucleus of
    the experiment is in training. Folds of different experiments may overlap.
    """
    targets = frame.groupby("entry")["nucleus"].unique()
    multi = targets[targets.map(len) >= min_targets]
    folds = [_fold(frame, f"experiment_out_{entry}", nuclei) for entry, nuclei in multi.items()]
    _log_folds(frame, folds)
    return folds


def thesis_split(frame: pd.DataFrame) -> list[Fold]:
    """Hold out Sm-149 as in the thesis (a single fold; for comparison only)."""
    if THESIS_TEST_NUCLEUS not in set(frame["nucleus"]):
        msg = "Sm-149 is not in the table"
        raise ValueError(msg)
    return [_fold(frame, "thesis_Sm149", [THESIS_TEST_NUCLEUS])]


def inner_folds(frame: pd.DataFrame, outer: Fold, k: int = 4, seed: int = 0) -> list[Fold]:
    """Nucleus folds inside ``outer.train`` (row positions refer to the full table)."""
    train_nuclei = frame["nucleus"].to_numpy()[outer.train]
    splitter = GroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []
    for i, (tr, te) in enumerate(splitter.split(outer.train, groups=train_nuclei)):
        folds.append(
            Fold(
                name=f"{outer.name}_inner{i}",
                train=outer.train[tr],
                test=outer.train[te],
                test_nuclei=tuple(sorted(set(train_nuclei[te]))),
            )
        )
    return folds


SCHEMES = {
    "nucleus_kfold": nucleus_kfold,
    "element_out": element_out,
    "experiment_out": experiment_out,
    "thesis": thesis_split,
}


def make_folds(frame: pd.DataFrame, scheme: str, *, k: int = 5, seed: int = 0) -> list[Fold]:
    """Folds of a named scheme (``nucleus_kfold`` uses ``k`` and ``seed``)."""
    if scheme == "nucleus_kfold":
        return nucleus_kfold(frame, k=k, seed=seed)
    if scheme not in SCHEMES:
        msg = f"unknown split scheme {scheme!r}; choose one of {sorted(SCHEMES)}"
        raise KeyError(msg)
    return SCHEMES[scheme](frame)


def check_fold(frame: pd.DataFrame, fold: Fold) -> None:
    """Raise if a nucleus appears on both sides, or the sides overlap or miss rows."""
    nuclei = frame["nucleus"].to_numpy()
    overlap = set(nuclei[fold.train]) & set(nuclei[fold.test])
    if overlap:
        msg = f"{fold.name}: nuclei in train and test: {sorted(overlap)}"
        raise AssertionError(msg)
    if np.intersect1d(fold.train, fold.test).size:
        msg = f"{fold.name}: rows in train and test"
        raise AssertionError(msg)
    if set(nuclei[fold.test]) != set(fold.test_nuclei):
        msg = f"{fold.name}: test rows do not match test_nuclei"
        raise AssertionError(msg)


def _log_folds(frame: pd.DataFrame, folds: list[Fold]) -> None:
    for fold in folds:
        check_fold(frame, fold)
        log.debug(
            "{}: test {} nuclei / {} points, train {} points",
            fold.name,
            len(fold.test_nuclei),
            len(fold.test),
            len(fold.train),
        )
    log.info("{} folds; every fold checked: no nucleus on both sides", len(folds))
