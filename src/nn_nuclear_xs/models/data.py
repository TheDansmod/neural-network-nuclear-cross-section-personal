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

"""The training table for every model: features, target, total uncertainty, group keys.

One row per measured point of ``data/processed/bbnn_points.parquet``. A
:class:`TrainingTable` holds the selected points with:

* the **target** ``y`` = ``sigma_norm_mb`` (source-normalised cross section, mb);
* the **total uncertainty** ``dy`` (mb, see :func:`total_uncertainty`);
* the **features**, chosen by a named :data:`FEATURE_SETS` entry;
* the **group keys** used by the cross-validation splits: nucleus, element (Z), data set,
  experiment (EXFOR entry) and facility group;
* the **energy window** of each point (:mod:`nn_nuclear_xs.evaluation.windows`).

Feature sets and point filters are named so that a run record names exactly what a
model saw. The leaky experimental-GDR feature exists only for the diagnostic replica of
the thesis (plan 3.1) and is refused unless explicitly allowed.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import LANTHANIDES_Z, DataConfig
from nn_nuclear_xs.evaluation.windows import assign_windows
from nn_nuclear_xs.features.bbnn import POINT_FEATURE_GROUPS, feature_columns
from nn_nuclear_xs.physics.gdr import GdrComponent, GdrParameters, photoabsorption_cross_section
from nn_nuclear_xs.sources import ripl
from nn_nuclear_xs.utils.logging_helpers import format_count

TARGET_COLUMN = "sigma_norm_mb"
# relative uncertainty used where EXFOR gives none (as in the consistency checks)
FALLBACK_REL_UNC = 0.10
# relative normalisation uncertainty of a data set whose facility factor was not applied
# (plan section 0); typical spread of the facility ratios to the LCS reference
UNNORMALISED_REL_UNC = 0.10
LEAKY_COLUMN = "sigma_abs_exp_fit"

# --------------------------------------------------------------------------------------
# feature sets
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSet:
    """A named list of feature columns.

    Attributes:
        name: identifier used in configs and run records.
        columns: feature column names.
        leaky: uses photonuclear data of the nucleus itself (diagnostic only).
        complete: available for every point; otherwise rows with missing values are
            dropped when the table is built (and the count is logged).

    """

    name: str
    columns: tuple[str, ...]
    leaky: bool = False
    complete: bool = True


# Phase 5.1 residual model (plan 5.1): a deliberately small set, so the correction of the
# base is smooth: open-channel energies, A and Z, the deformation, the SMLO-systematics GDR
# parameters (energies, widths, peak cross sections) and the point-wise level densities
RESIDUAL_FEATURES: tuple[str, ...] = (
    "energy_mev",
    "e_minus_sn",
    "e_minus_s2n",
    "target_a",
    "target_z",
    "target_beta2_deflib",
    "target_gdr_e1",
    "target_gdr_w1",
    "target_gdr_sig1",
    "target_gdr_e2",
    "target_gdr_w2",
    "target_gdr_sig2",
    "target_log10_rho_e",
    "residual_log10_rho_u",
    "residual_log10_n_u",
)

# Phase 5.2 parametric model: nucleus-level inputs only (the energy dependence comes from
# the SMLO line shape and the TALYS neutron branching)
PARAMETRIC_FEATURES: tuple[str, ...] = (
    "target_a",
    "target_z",
    "target_z_odd",
    "target_n_odd",
    "target_s_n",
    "target_s_2n",
    "target_beta2_deflib",
    "target_beta2_frdm",
    "target_beta4_frdm",
    "target_emic_frdm",
    "target_gdr_e1",
    "target_gdr_w1",
    "target_gdr_sig1",
    "target_gdr_e2",
    "target_gdr_w2",
    "target_gdr_sig2",
    "target_ld_log10_rho_sn",
    "target_ld_log10_rho_u5",
)


def _feature_sets() -> dict[str, FeatureSet]:
    core = tuple(c for c in feature_columns() if c != "sigma_abs_d1m")
    micro = POINT_FEATURE_GROUPS["sigma_abs_micro"].columns
    fitted = tuple(c for c in feature_columns(include_fitted_ld=True) if c not in core + micro)
    sets = [
        FeatureSet("core", core),
        FeatureSet("residual", RESIDUAL_FEATURES),
        FeatureSet("parametric", PARAMETRIC_FEATURES),
        FeatureSet("core+micro", core + micro),
        FeatureSet("core+fitted_ld", core + fitted, complete=False),
        FeatureSet("leaky_expgdr", (*core, LEAKY_COLUMN), leaky=True),
    ]
    return {s.name: s for s in sets}


FEATURE_SETS: dict[str, FeatureSet] = _feature_sets()

# --------------------------------------------------------------------------------------
# point filters
# --------------------------------------------------------------------------------------

# photon sources whose absolute scale is best known: laser-Compton (absolute flux),
# positron annihilation in flight and tagged photons (both quasi-monoenergetic)
REFERENCE_QUALITY_SOURCES = ("LCS", "ARAD", "TAGGED")


def _no_flagged(p: pd.DataFrame) -> pd.Series:
    return ~p["flag_subthreshold_signal"].astype(bool) & ~p["flag_nonpositive"].astype(bool)


def sorting_free(p: pd.DataFrame) -> pd.Series:
    """Points whose (gamma,n) does not rest on neutron-multiplicity sorting (plan 5C, C2).

    Laser-Compton data (flat-efficiency detectors with direct multiplicity counting checked
    against LCS beams) and activation measurements (the residual nucleus is counted, not the
    neutrons: EXFOR method ACTIV or GSPEC). Positron-annihilation (Livermore, Saclay) and the
    other neutron-counting measurements are not.
    """
    method = p["method"].astype(str)
    return (p["source_class"] == "LCS") | method.str.contains("ACTIV|GSPEC", regex=True)


def _w4_sorting_free(p: pd.DataFrame) -> pd.Series:
    """Keep every point below S_2n, and only sorting-free points above it."""
    return (p["window"] != "W4_above_s2n") | sorting_free(p)


# the ten nuclei of the thesis's EGSM network (origin/main:Datasets/Training/
# Enhanced_Superfluid(EGSM).csv): La-139, Ce-142, Nd-143..146, Sm-148, 149, 150, 152
THESIS_NUCLEI: frozenset[tuple[int, int]] = frozenset(
    {(57, 139), (58, 142), (60, 143), (60, 144), (60, 145), (60, 146), (62, 148), (62, 149),
     (62, 150), (62, 152)}
)  # fmt: skip


def _thesis_nuclei(p: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [(int(z), int(a)) in THESIS_NUCLEI for z, a in zip(p["z"], p["a"], strict=True)],
        index=p.index,
    )


def _fitted_ld_covered(p: pd.DataFrame) -> pd.Series:
    """Points whose target and residual both have the D0-fitted LD parameters.

    The covered subset of the ``core+fitted_ld`` ablation: its reference model uses the
    ``core`` features on exactly these points.
    """
    fitted = FEATURE_SETS["core+fitted_ld"].columns
    core = set(FEATURE_SETS["core"].columns)
    extra = [c for c in fitted if c not in core]
    return p[extra].notna().all(axis=1)


POINT_FILTERS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "all": lambda p: pd.Series(data=True, index=p.index),
    "no_flagged": _no_flagged,
    "no_brems": lambda p: p["source_class"] != "BREMS",
    "reference_quality": lambda p: (
        p["source_class"].isin(REFERENCE_QUALITY_SOURCES) & (p["norm_status"] != "unnormalised")
    ),
    "thesis_nuclei": _thesis_nuclei,
    "fitted_ld_covered": _fitted_ld_covered,
    "w4_sorting_free": _w4_sorting_free,
}

# --------------------------------------------------------------------------------------
# uncertainty and the table
# --------------------------------------------------------------------------------------


def total_uncertainty(points: pd.DataFrame) -> pd.Series:
    """Total uncertainty dy (mb) of each point.

    ``d_sigma_norm_mb`` already contains the uncertainty of the facility normalisation
    factor (``hypot(d_sigma * factor, sigma_norm * factor_rel_unc)``, see
    datasets/photoneutron.apply_normalisation), so it must not be added again. Two
    additions remain:

    * where EXFOR gives no uncertainty, 10 % of |sigma|;
    * for data sets whose factor was not applied (``norm_status == "unnormalised"``),
      a 10 % normalisation uncertainty, added in quadrature.

    The normalisation part is correlated within a data set; treating it as independent
    per point (as a chi^2 does) is an approximation, handled properly by the data-set
    random effect of plan section B.
    """
    sigma = points[TARGET_COLUMN].abs()
    dy = points["d_sigma_norm_mb"].fillna(FALLBACK_REL_UNC * sigma)
    unnormalised = points["norm_status"] == "unnormalised"
    dy = dy.where(~unnormalised, np.hypot(dy, UNNORMALISED_REL_UNC * sigma))
    # a zero uncertainty would give an infinite weight
    return dy.clip(lower=1e-6)


def with_raw_targets(frame: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """Copy of ``frame`` where ``rows`` carry the *un-normalised* cross section as target.

    Ablation "facility normalisation off" (plan 3.2): the model trains on ``sigma_mb``
    (as published) instead of ``sigma_norm_mb``. Every point is then unnormalised, so
    its uncertainty gets the 10 % normalisation term of :func:`total_uncertainty`. Only
    the given (training) rows change; held-out rows keep the normalised target, so the
    evaluation is the same as for every other model.
    """
    out = frame.copy()
    raw = frame.iloc[rows]
    sigma = raw["sigma_mb"].abs()
    dy = raw["d_sigma_mb"].fillna(FALLBACK_REL_UNC * sigma)
    dy = np.hypot(dy, UNNORMALISED_REL_UNC * sigma).clip(lower=1e-6)
    column = out.columns.get_loc
    out.iloc[rows, column(TARGET_COLUMN)] = raw["sigma_mb"].to_numpy()
    out.iloc[rows, column("dy")] = dy.to_numpy()
    return out


@dataclass(frozen=True)
class TrainingTable:
    """Selected points with features, target, uncertainty and group keys.

    ``frame`` keeps every original column plus ``nucleus``, ``element``, ``window``,
    ``dy``; row order is fixed and the index is 0..n-1, so splits are integer positions.
    """

    frame: pd.DataFrame
    feature_set: FeatureSet
    point_filter: str

    @property
    def x(self) -> pd.DataFrame:
        """Feature matrix (rows = points)."""
        return self.frame.loc[:, list(self.feature_set.columns)]

    @property
    def y(self) -> pd.Series:
        """Target cross section (mb)."""
        return self.frame[TARGET_COLUMN]

    @property
    def dy(self) -> pd.Series:
        """Total uncertainty (mb)."""
        return self.frame["dy"]

    @property
    def nuclei(self) -> pd.Series:
        """Group key of each point: the target nucleus, e.g. ``"62-149"``."""
        return self.frame["nucleus"]


def nucleus_key(z: pd.Series | np.ndarray, a: pd.Series | np.ndarray) -> pd.Series:
    """``"Z-A"`` strings used as the nucleus group key."""
    return (
        pd.Series(np.asarray(z)).astype(int).astype(str)
        + "-"
        + pd.Series(np.asarray(a)).astype(int).astype(str)
    )


def add_experimental_gdr_feature(points: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Add ``sigma_abs_exp_fit``: SMLO sigma_abs from the *experimental* GDR fits.

    LEAKY: these fits were made to the photoneutron data being predicted. Only for the
    diagnostic thesis replica (plan 3.1).

    For nuclei without an experimental fit the SMLO *systematics* value is used, exactly
    the mixed situation of the thesis: its training nuclei had experimental fits while
    the held-out Sm-149 had systematics (README section 2.2-3). ``has_exp_gdr_fit`` says
    which applies.
    """
    exp = ripl.load_gdr_experimental(config).set_index(["z", "a"])
    out = points.copy()
    out[LEAKY_COLUMN] = np.nan
    for key, idx in out.groupby(["z", "a"]).groups.items():
        z, a = (int(k) for k in cast("tuple[int, int]", key))
        if (z, a) not in exp.index:
            continue
        row = exp.loc[(z, a)]
        comps = [GdrComponent(row["Er1"], row["Wr1"], row["Sr1"])]
        if np.isfinite(row.get("Er2", np.nan)) and row.get("Sr2", 0) > 0:
            comps.append(GdrComponent(row["Er2"], row["Wr2"], row["Sr2"]))
        out.loc[idx, LEAKY_COLUMN] = photoabsorption_cross_section(
            out.loc[idx, "energy_mev"].to_numpy(), GdrParameters(z, a, tuple(comps))
        )
    out["has_exp_gdr_fit"] = out[LEAKY_COLUMN].notna()
    out[LEAKY_COLUMN] = out[LEAKY_COLUMN].fillna(out["sigma_abs_smlo_deflib"])
    log.warning(
        "Added the LEAKY experimental-GDR feature (fitted to the data being predicted): "
        "{} of {} nuclei have a fit; diagnostic use only",
        out.loc[out["has_exp_gdr_fit"], ["z", "a"]].drop_duplicates().shape[0],
        out[["z", "a"]].drop_duplicates().shape[0],
    )
    return out


def prepare_points(points: pd.DataFrame) -> pd.DataFrame:
    """Add group keys, energy windows and the total uncertainty to the point table."""
    out = points.reset_index(drop=True).copy()
    out["nucleus"] = nucleus_key(out["z"], out["a"]).to_numpy()
    out["element"] = out["z"].astype(int)
    out["is_lanthanide"] = out["z"].between(*LANTHANIDES_Z)
    out["window"] = assign_windows(
        out["energy_mev"],
        s_n=out["s_n"],
        s_2n=out["s_2n"],
        gdr_e1=out["target_gdr_e1"],
        gdr_w1=out["target_gdr_w1"],
        gdr_e2=out["target_gdr_e2"],
        gdr_w2=out["target_gdr_w2"],
        gdr_s2=out["target_gdr_s2"],
    )
    out["dy"] = total_uncertainty(out)
    return out


def build_training_table(  # noqa: PLR0913 - keyword-only selection options
    points: pd.DataFrame,
    *,
    feature_set: str = "core",
    point_filter: str = "all",
    allow_leaky: bool = False,
    config: DataConfig | None = None,
    z_range: tuple[int, int] | None = None,
) -> TrainingTable:
    """Select points and features; see the module docstring.

    Args:
        points: ``bbnn_points.parquet`` (or a subset with the same columns).
        feature_set: a key of :data:`FEATURE_SETS`.
        point_filter: a key of :data:`POINT_FILTERS`.
        allow_leaky: must be True to use a leaky feature set.
        config: needed only for ``leaky_expgdr`` (to read the RIPL fits).
        z_range: keep only targets with z_min <= Z <= z_max (within the built data; see
            ``DataSelection.z_min`` in models/run_record.py for going beyond it).

    Raises:
        KeyError: unknown feature set or filter.
        ValueError: a leaky feature set without ``allow_leaky``.

    """
    fset = FEATURE_SETS[feature_set]
    keep = POINT_FILTERS[point_filter]
    if fset.leaky and not allow_leaky:
        msg = f"feature set {feature_set!r} is leaky; pass allow_leaky=True (diagnostics only)"
        raise ValueError(msg)
    frame = prepare_points(points)
    n_all = len(frame)
    frame = frame[keep(frame).to_numpy()]
    if z_range is not None:
        built = (int(frame["z"].min()), int(frame["z"].max()))
        if z_range[0] < built[0] or z_range[1] > built[1]:
            log.warning(
                "Requested Z range {} extends beyond the built data (Z = {}-{}); widen "
                "config/data.Scope and rebuild to include more nuclei",
                z_range,
                *built,
            )
        frame = frame[frame["z"].between(*z_range)]
    log.info(
        "Point filter {!r}: {} of {} points, {} nuclei",
        point_filter,
        format_count(len(frame)),
        format_count(n_all),
        frame["nucleus"].nunique(),
    )
    if fset.leaky:
        frame = add_experimental_gdr_feature(frame, config or DataConfig())
    missing = frame[list(fset.columns)].isna().any(axis=1)
    if missing.any():
        if fset.complete:
            bad = sorted(c for c in fset.columns if frame[c].isna().any())
            msg = f"feature set {feature_set!r} has missing values in {bad}"
            raise ValueError(msg)
        log.info(
            "Feature set {!r}: dropping {} points of {} nuclei without the optional features",
            feature_set,
            format_count(int(missing.sum())),
            frame.loc[missing, "nucleus"].nunique(),
        )
        frame = frame[~missing.to_numpy()]
    frame = frame.reset_index(drop=True)
    log.info(
        "Training table: {} points, {} nuclei ({} lanthanides), {} features ({})",
        format_count(len(frame)),
        frame["nucleus"].nunique(),
        frame.loc[frame["is_lanthanide"], "nucleus"].nunique(),
        len(fset.columns),
        feature_set,
    )
    log.debug("Points per window: {}", frame["window"].value_counts().to_dict())
    return TrainingTable(frame=frame, feature_set=fset, point_filter=point_filter)


def load_points(config: DataConfig) -> pd.DataFrame:
    """Read ``bbnn_points.parquet`` (built by ``nnxs build``)."""
    path = config.paths.processed / "bbnn_points.parquet"
    if not path.is_file():
        msg = f"{path} not found; run `nnxs build` first"
        raise FileNotFoundError(msg)
    return pd.read_parquet(path)


# --------------------------------------------------------------------------------------
# feature groups for ablations (plan 3.2)
# --------------------------------------------------------------------------------------


def _role_columns(groups: tuple[str, ...]) -> frozenset[str]:
    """Target and residual columns of the given NUCLIDE_FEATURE_GROUPS."""
    from nn_nuclear_xs.features.nuclides import NUCLIDE_FEATURE_GROUPS  # noqa: PLC0415

    return frozenset(
        f"{role}_{column}"
        for group in groups
        for column in NUCLIDE_FEATURE_GROUPS[group].columns
        for role in ("target", "residual")
    )


ABLATION_GROUPS: dict[str, frozenset[str]] = {
    "identity": _role_columns(("identity",)),
    "thresholds": _role_columns(("thresholds",)),
    "deformation": _role_columns(("deformation_frdm", "deformation_deflib")),
    "gdr_sys": _role_columns(("gdr_sys_deflib", "gdr_sys_frdm")),
    "ld_nucleus": _role_columns(("ld_micro",)),
    "sigma_abs": frozenset(POINT_FEATURE_GROUPS["sigma_abs_sys"].columns),
    "ld_point": frozenset(POINT_FEATURE_GROUPS["ld_energy_micro"].columns),
    "residual_role": frozenset(
        c for c in feature_columns(include_fitted_ld=True) if c.startswith("residual_")
    ),
}


def drop_feature_groups(columns: tuple[str, ...], groups: list[str]) -> tuple[str, ...]:
    """``columns`` without every column of ``groups`` (names of :data:`ABLATION_GROUPS`).

    Raises if a group is unknown or removes nothing (a silently ineffective ablation).
    """
    kept = list(columns)
    for group in groups:
        if group not in ABLATION_GROUPS:
            msg = f"unknown feature group {group!r}; choose from {sorted(ABLATION_GROUPS)}"
            raise KeyError(msg)
        removed = [c for c in kept if c in ABLATION_GROUPS[group]]
        if not removed:
            msg = f"feature group {group!r} removes no column of this feature set"
            raise ValueError(msg)
        kept = [c for c in kept if c not in ABLATION_GROUPS[group]]
        log.info("Ablation: dropped group {} ({} columns)", group, len(removed))
    return tuple(kept)
