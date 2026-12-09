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

"""Check whether the facility normalisation leaks information from held-out nuclei.

The target ``sigma_norm_mb`` is the measured cross section times a facility factor
(datasets/photoneutron.compute_normalisation). The factors were computed from overlaps
with laser-Compton (LCS) data on *all* nuclei, including nuclei that a CV fold later
holds out. If removing a fold's test nuclei changes a factor noticeably, the training
targets of that fold were shaped by its test data.

:func:`fold_normalisation_report` recomputes the factors without each fold's test
nuclei and compares them with the full-data factors. A group is **flagged** when (plan
2.2) its factor moves by more than 1 % or by more than 1/3 of its standard error, or when
it switches between applied and not applied. If any group is flagged, models must use
:func:`fold_normalised_points` (factors recomputed per fold) instead of the stored target.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.datasets.photoneutron import apply_normalisation, compute_normalisation
from nn_nuclear_xs.models.splits import Fold

MAX_REL_CHANGE = 0.01
MAX_CHANGE_IN_SE = 1.0 / 3.0
NORM_COLUMNS = (
    "norm_factor",
    "norm_factor_rel_unc",
    "norm_status",
    "sigma_norm_mb",
    "d_sigma_norm_mb",
)
# newer than some built tables (Phase 4): dropped before renormalising if present
OPTIONAL_NORM_COLUMNS = ("norm_dataset_rel_unc",)


def _factors(points: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Group factors from the positive cross sections of ``points`` (as in the build)."""
    usable = points[points["sigma_mb"] > 0]
    return compute_normalisation(usable, config).group_factors.set_index("norm_group")


def reproduces_build(points: pd.DataFrame, stored: pd.DataFrame, config: DataConfig) -> bool:
    """Whether recomputing on the kept points gives the stored ``normalisation_groups.csv``.

    A precondition of the leakage check: the recomputation must be the build's own.
    """
    again = _factors(points, config).sort_index()
    ref = stored.set_index("norm_group").sort_index()
    same_groups = list(again.index) == list(ref.index)
    return bool(
        same_groups
        and np.allclose(again["factor"], ref["factor"], rtol=1e-12)
        and (again["usable"].astype(bool) == ref["usable"].astype(bool)).all()
    )


def fold_normalisation_report(
    points: pd.DataFrame, folds: Iterable[Fold], config: DataConfig
) -> pd.DataFrame:
    """Factor of every group with and without each fold's test nuclei.

    ``points`` are the kept (gamma,n) points with a ``nucleus`` column (row positions of
    the folds refer to them).
    """
    full = _factors(points, config)
    rows = []
    for fold in folds:
        without = points[~points["nucleus"].isin(fold.test_nuclei)]
        reduced = _factors(without, config)
        for group, ref in full.iterrows():
            new = reduced.loc[group] if group in reduced.index else None
            factor_fold = float(new["factor"]) if new is not None else np.nan
            usable_fold = bool(new["usable"]) if new is not None else False
            rel_change = factor_fold / float(ref["factor"]) - 1 if new is not None else np.nan
            se = float(ref["factor_rel_unc"]) if np.isfinite(ref["factor_rel_unc"]) else np.nan
            in_se = abs(rel_change) / se if np.isfinite(se) and se > 0 else np.nan
            usable_full = bool(ref["usable"])
            flagged = (usable_full or usable_fold) and (
                usable_full != usable_fold
                or abs(rel_change) > MAX_REL_CHANGE
                or (np.isfinite(in_se) and in_se > MAX_CHANGE_IN_SE)
            )
            rows.append(
                {
                    "fold": fold.name,
                    "norm_group": group,
                    "factor_full": float(ref["factor"]),
                    "factor_fold": factor_fold,
                    "rel_change": rel_change,
                    "change_in_se": in_se,
                    "usable_full": usable_full,
                    "usable_fold": usable_fold,
                    "flagged": bool(flagged),
                }
            )
    report = pd.DataFrame(rows)
    applied = report[report["usable_full"] | report["usable_fold"]]
    log.info(
        "Normalisation leakage: {} folds x {} groups; among applied factors the largest "
        "change is {:.2%} ({:.2f} standard errors); {} (fold, group) pairs flagged",
        report["fold"].nunique(),
        report["norm_group"].nunique(),
        float(applied["rel_change"].abs().max()) if len(applied) else 0.0,
        float(applied["change_in_se"].max()) if len(applied) else 0.0,
        int(report["flagged"].sum()),
    )
    for row in report[report["flagged"]].to_dict("records"):
        log.warning(
            "{}: factor of {} changes {:.4f} -> {:.4f} ({:+.2%}, applied {} -> {})",
            row["fold"],
            row["norm_group"],
            row["factor_full"],
            row["factor_fold"],
            row["rel_change"],
            row["usable_full"],
            row["usable_fold"],
        )
    return report


def fold_normalised_points(points: pd.DataFrame, fold: Fold, config: DataConfig) -> pd.DataFrame:
    """All points renormalised with factors computed *without* the fold's test nuclei."""
    without = points[~points["nucleus"].isin(fold.test_nuclei)]
    norm = compute_normalisation(without[without["sigma_mb"] > 0], config)
    stale = [*NORM_COLUMNS, *(c for c in OPTIONAL_NORM_COLUMNS if c in points.columns)]
    renormalised = apply_normalisation(points.drop(columns=stale), norm, config)
    log.debug("{}: targets renormalised with fold-specific factors", fold.name)
    return renormalised
