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

"""Build the (gamma,n) cross-section data set from the parsed EXFOR points.

Pipeline (every removed point keeps a ``drop_reason``, so nothing is lost silently):

1. Selection: only absolute, energy-resolved, total (gamma,n) quantities.
2. Kinematics: no point below the reaction threshold S_n; neutron-yield data only well
   below S_2n, where they equal sigma(gamma,n).
3. Physical consistency:
   * transitional multiplicities F1 = s(g,1n)/s(g,xn) <= 1 and F2 = s(g,2n)/s(g,xn) <= 1/2
     (Varlamov et al.), tested within each experiment;
   * the energy-integrated (gamma,n) cross section of a data set must not exceed the
     Thomas-Reiche-Kuhn sum rule by more than ``trk_bound_factor``;
   * significant non-zero cross sections below S_n reveal an energy-scale problem and are
     flagged per data set.
4. Source normalisation: facility-level factors to the LCS reference scale (data-driven).
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.physics.gdr import trk_sum_rule
from nn_nuclear_xs.sources.exfor_json import Quantity
from nn_nuclear_xs.utils.logging_helpers import format_count

TARGET_QUANTITIES = (Quantity.GN.value, Quantity.GN_NP.value, Quantity.XN.value, Quantity.SN.value)
DIRECT_QUANTITIES = (Quantity.GN.value, Quantity.GN_NP.value)
# relative uncertainty assumed in the consistency tests when EXFOR gives none
_FALLBACK_REL_UNC = 0.10
_ENERGY_DECIMALS = 4


class DropReason:
    """Reasons for removing a point (string constants, stored in the data)."""

    AUXILIARY = "auxiliary quantity (g,2n): consistency checks only"
    FLUX_AVERAGED = "flux-averaged or relative (SF8={})"
    EVALUATED = "evaluated, model-dependent (SF9=EVAL, or DERIV described as evaluation)"
    UNITS = "non-absolute units ({})"
    ENDPOINT = "bremsstrahlung end-point energy only (flux-averaged, not sigma(E))"
    MISSING = "missing energy or cross section"
    NO_MASS = "no threshold (mass unknown)"
    ABOVE_EMAX = "above maximum energy"
    BELOW_SN = "below S_n threshold"
    XN_DISABLED = "neutron-yield data disabled"
    N_PLUS_NP_DISABLED = "(G,N)+(G,N+P) sum not accepted (DataSelection.accept_n_plus_np_sum)"
    XN_ABOVE_S2N = "neutron-yield data above S_2n - margin"
    DUPLICATE = "exact duplicate point (same energy and value) in data set"
    F1_VIOLATION = "physically impossible: s(g,1n) > s(g,xn)"
    F2_VIOLATION = "physically impossible: s(g,2n) > s(g,xn)/2 at this energy"
    TRK_VIOLATION = "physically impossible: data set exceeds TRK bound"
    NEGATIVE = "physically impossible: significantly negative cross section"
    REDUNDANT = "same measurement already included (another quantity of this experiment)"
    UNRELIABLE = "physically unreliable data set (too many impossible points)"


def source_class(inc_source: str) -> str:
    """Coarse class of the incident photon source from the EXFOR INC-SOURCE codes."""
    code = inc_source.upper()
    if "LCS" in code:
        return "LCS"  # laser Compton scattering, quasi-monochromatic, absolute flux
    if "ARAD" in code:
        return "ARAD"  # positron annihilation in flight (Livermore, Saclay)
    if "TAGD" in code:
        return "TAGGED"  # tagged bremsstrahlung
    if "MPH=" in code:
        return "CAPTURE-GAMMA"  # discrete (n,g) / (p,g) gamma lines
    if "BRST" in code:
        return "BREMS"  # bremsstrahlung, unfolded
    return "OTHER"


def _with_thresholds(points: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    """Attach S_n and S_2n of each point's target (NaN when a mass is unknown)."""
    cols = ["z", "a", "s_n", "s_2n"]
    out = points.merge(thresholds[cols], on=["z", "a"], how="left")
    missing = out.loc[out["s_n"].isna(), ["z", "a"]].drop_duplicates()
    if not missing.empty:
        log.warning(
            "No S_n for {} targets (mass unknown); their points will be dropped: {}",
            len(missing),
            ", ".join(f"{z}-{a}" for z, a in missing.to_numpy()),
        )
    return out


def log_reason_counts(reasons: pd.Series, *, level: str = "DEBUG", title: str = "") -> None:
    """Log how many points carry each drop reason ('' = still kept), most frequent first."""
    counts = reasons.replace("", "(kept)").value_counts()
    if title:
        log.log(level, "{} ({} points):", title, format_count(len(reasons)))
    for reason, count in counts.items():
        log.log(level, "  {:>7}  {}", format_count(int(count)), reason)


def _assign_selection_reasons(df: pd.DataFrame, config: DataConfig) -> pd.Series:
    sel, scope = config.selection, config.scope
    reason = pd.Series("", index=df.index, dtype=object)

    def mark(mask: pd.Series, text: str | pd.Series) -> None:
        todo = mask & (reason == "")
        reason.loc[todo] = text if isinstance(text, str) else text[todo]

    mark(~df["quantity"].isin(TARGET_QUANTITIES), DropReason.AUXILIARY)
    sf8 = df["sf8"].replace("", None)
    mark(~sf8.isin(sel.accepted_sf8), df["sf8"].map(DropReason.FLUX_AVERAGED.format))
    if not sel.accept_n_plus_np_sum:
        mark(df["quantity"].eq(Quantity.GN_NP.value), DropReason.N_PLUS_NP_DISABLED)
    if not sel.include_evaluated:
        # EVAL, or DERIV data that their own entry describes as an evaluation
        described = df["title"].str.contains("evaluat", case=False, na=False)
        mark(df["sf9"].eq("EVAL") | (df["sf9"].eq("DERIV") & described), DropReason.EVALUATED)
    mark(
        ~df["data_unit"].isin(sel.accepted_data_units),
        df["data_unit"].map(DropReason.UNITS.format),
    )
    mark(df["energy_heading"].eq("EN-MAX"), DropReason.ENDPOINT)
    mark(df["energy_mev"].isna() | df["sigma_mb"].isna(), DropReason.MISSING)
    mark(df["s_n"].isna(), DropReason.NO_MASS)
    mark(df["energy_mev"] > scope.e_max_mev, DropReason.ABOVE_EMAX)
    mark(df["energy_mev"] < df["s_n"], DropReason.BELOW_SN)
    yield_data = df["quantity"].isin([Quantity.XN.value, Quantity.SN.value])
    if not sel.include_xn_below_s2n:
        mark(yield_data, DropReason.XN_DISABLED)
    else:
        too_high = df["s_2n"].isna() | (df["energy_mev"] >= df["s_2n"] - sel.xn_s2n_margin_mev)
        mark(yield_data & too_high, DropReason.XN_ABOVE_S2N)
    key = df["energy_mev"].round(_ENERGY_DECIMALS)
    # repeated measurements at the same nominal energy are kept: they are independent data
    dup = df.assign(_e=key).duplicated(["dataset_id", "_e", "sigma_mb"], keep="first")
    mark(dup, DropReason.DUPLICATE)
    log_reason_counts(reason, title="Selection rules applied")
    return reason


def _unc(sigma: pd.Series, d_sigma: pd.Series) -> pd.Series:
    """Uncertainty for the consistency tests: the quoted one, else 10 % of |sigma|."""
    return d_sigma.fillna(_FALLBACK_REL_UNC * sigma.abs())


def _multiplicity_violations(df: pd.DataFrame, n_sigma: float) -> pd.Series:
    """Point-wise F1/F2 tests within each experiment (EXFOR entry) and target.

    A (gamma,1n) point violates when s(g,1n) - s(g,xn) > n_sigma * combined uncertainty
    (F1 > 1), or when, at the same energy, 2 s(g,2n) - s(g,xn) > n_sigma * unc (F2 > 1/2):
    the neutron-multiplicity sorting of that experiment is then unreliable there.
    """
    out = pd.Series("", index=df.index, dtype=object)
    work = df.assign(
        _e=df["energy_mev"].round(_ENERGY_DECIMALS), _u=_unc(df["sigma_mb"], df["d_sigma_mb"])
    )
    for _, grp in work.groupby(["entry", "z", "a"], sort=False):
        xn = grp[grp["quantity"] == Quantity.XN.value].drop_duplicates("_e").set_index("_e")
        if xn.empty:
            continue
        one_n = grp[grp["quantity"].isin(DIRECT_QUANTITIES)]
        two_n = grp[grp["quantity"] == Quantity.G2N.value].drop_duplicates("_e").set_index("_e")
        for idx, row in one_n.iterrows():
            if row["_e"] not in xn.index:
                continue
            x = xn.loc[row["_e"]]
            if row["sigma_mb"] - x["sigma_mb"] > n_sigma * np.hypot(row["_u"], x["_u"]):
                out.loc[idx] = DropReason.F1_VIOLATION
            elif row["_e"] in two_n.index:
                t = two_n.loc[row["_e"]]
                if 2 * t["sigma_mb"] - x["sigma_mb"] > n_sigma * np.hypot(2 * t["_u"], x["_u"]):
                    out.loc[idx] = DropReason.F2_VIOLATION
    violating = work.loc[out[out != ""].index]
    for (entry, z, a), grp in violating.groupby(["entry", "z", "a"]):
        log.debug(
            "Experiment {} on {}-{}: {} points violate F1 <= 1 or F2 <= 1/2",
            entry,
            z,
            a,
            len(grp),
        )
    return out


# below S_2n one experiment's (g,n), (g,1n), (g,sn) and (g,xn) tables are the same data
_QUANTITY_PRIORITY = {
    Quantity.GN.value: 0,
    Quantity.GN_NP.value: 1,
    Quantity.SN.value: 2,
    Quantity.XN.value: 3,
}


def _redundant_points(kept: pd.DataFrame) -> pd.Index:
    """Points that repeat, in another quantity, a measurement of the same experiment.

    For each EXFOR entry, target and energy only the most direct quantity is kept
    ((g,n) > (g,n)+(g,np) > (g,sn) > (g,xn)), so no measurement is counted twice.
    """
    ranked = kept.assign(
        _e=kept["energy_mev"].round(_ENERGY_DECIMALS),
        _p=kept["quantity"].map(_QUANTITY_PRIORITY),
    ).sort_values(["entry", "z", "a", "_e", "_p"], kind="stable")
    best = ranked.groupby(["entry", "z", "a", "_e"])["_p"].transform("min")
    return ranked.index[ranked["_p"] > best]


def _trk_violations(df: pd.DataFrame, factor: float) -> pd.Series:
    """Flag data sets whose integral of sigma(gamma,n) dE exceeds ``factor`` x TRK."""
    bad: list[str] = []
    for dataset_id, grp in df.groupby("dataset_id"):
        g = grp.sort_values("energy_mev")
        if len(g) < 2:  # noqa: PLR2004 - an integral needs two points
            continue
        integral = np.trapezoid(g["sigma_mb"].clip(lower=0), g["energy_mev"])
        z, a = int(g["z"].iloc[0]), int(g["a"].iloc[0])
        if integral > factor * trk_sum_rule(z, a):
            log.debug(
                "{} ({}-{}): integral {:.0f} mb MeV = {:.2f} x TRK (> {} x TRK)",
                dataset_id,
                z,
                a,
                integral,
                integral / trk_sum_rule(z, a),
                factor,
            )
            bad.append(str(dataset_id))
    return df["dataset_id"].isin(bad)


def _subthreshold_signal(df: pd.DataFrame, n_sigma: float) -> set[str]:
    """Find data sets with significant cross sections below S_n (energy-scale issue)."""
    below = df[(df["energy_mev"] < df["s_n"]) & df["sigma_mb"].notna()]
    resolution = below["d_energy_mev"].fillna(0.0)
    clearly_below = below["energy_mev"] < below["s_n"] - resolution
    significant = below["sigma_mb"] > n_sigma * _unc(below["sigma_mb"], below["d_sigma_mb"])
    flagged = set(below.loc[clearly_below & significant, "dataset_id"])
    log.debug("Data sets with significant signal below S_n: {}", sorted(flagged) or "none")
    return flagged


@dataclass(frozen=True)
class NormalisationResult:
    """Per-data-set ratios to the reference and per-group factors."""

    dataset_ratios: pd.DataFrame
    group_factors: pd.DataFrame


def _dataset_ratio(d: pd.DataFrame, r: pd.DataFrame, config: DataConfig) -> tuple[float, int]:
    """Median ratio sigma_d / sigma_ref over the overlap (interpolating the reference)."""
    r = r.sort_values("energy_mev")
    e_r, s_r = r["energy_mev"].to_numpy(), r["sigma_mb"].to_numpy()
    peak = np.nanmax(s_r) if len(s_r) else 0.0
    inside = (d["energy_mev"] >= e_r.min()) & (d["energy_mev"] <= e_r.max())
    dd = d[inside & (d["sigma_mb"] > 0)]
    if dd.empty:
        return np.nan, 0
    ref = np.interp(dd["energy_mev"], e_r, s_r)
    keep = ref > config.quality.min_reference_fraction_of_peak * peak
    if keep.sum() < config.quality.min_overlap_points:
        return np.nan, int(keep.sum())
    return float(np.exp(np.median(np.log(dd["sigma_mb"].to_numpy()[keep] / ref[keep])))), int(
        keep.sum()
    )


def _log_group_factors(factors: pd.DataFrame, config: DataConfig) -> None:
    """One INFO line per normalisation group: factor, uncertainty and whether it is applied."""
    rules = config.normalisation
    for row in factors.to_dict("records"):
        rel_unc = row["factor_rel_unc"]
        if row["usable"]:
            decision = "applied"
        elif row["n_experiments"] < max(rules.min_experiments_per_group, 2):
            decision = (
                f"not applied: fewer than {max(rules.min_experiments_per_group, 2)} experiments"
            )
        else:
            decision = f"not applied: uncertainty above {rules.max_factor_rel_unc:.0%}"
        log.info(
            "  group {}: {} experiment(s), ratio to reference {:.3f}, factor {:.3f}{} -> {}",
            row["norm_group"],
            row["n_experiments"],
            row["median_ratio"],
            row["factor"],
            f" +- {rel_unc:.1%}" if np.isfinite(rel_unc) else " (no spread: single experiment)",
            decision,
        )


def compute_normalisation(points: pd.DataFrame, config: DataConfig) -> NormalisationResult:
    """Facility-level normalisation factors to the reference source class.

    For every non-reference data set that overlaps a reference (LCS) data set on the same
    target, the median ratio to the (interpolated) reference is computed. Data sets of
    one EXFOR entry share their systematic normalisation, so they are first combined per
    entry (experiment); a group (institute x source class) then gets the factor
    1 / median over experiments, if at least ``min_experiments_per_group`` experiments
    could be compared.
    """
    ref_class = config.normalisation.reference_source_class
    rows = []
    for key, grp in points.groupby(["z", "a"]):
        z, a = cast("tuple[int, int]", key)
        refs = grp[grp["source_class"] == ref_class]
        if refs.empty:
            continue
        for dataset_id, d in grp[grp["source_class"] != ref_class].groupby("dataset_id"):
            ratios, counts = [], []
            for _, r in refs.groupby("dataset_id"):
                ratio, n = _dataset_ratio(d, r, config)
                if np.isfinite(ratio):
                    ratios.append(ratio)
                    counts.append(n)
            if ratios:
                rows.append(
                    {
                        "dataset_id": dataset_id,
                        "entry": d["entry"].iloc[0],
                        "z": z,
                        "a": a,
                        "norm_group": d["norm_group"].iloc[0],
                        "ratio_to_reference": float(np.median(ratios)),
                        "n_overlap": int(sum(counts)),
                    }
                )
    columns = ["dataset_id", "entry", "z", "a", "norm_group", "ratio_to_reference", "n_overlap"]
    ratios = pd.DataFrame(rows, columns=columns)
    log.info(
        "Normalisation: {} data sets overlap a {} reference measurement on the same target",
        len(ratios),
        ref_class,
    )
    for row in ratios.to_dict("records"):
        log.trace(
            "  {} ({}): ratio to reference {:.3f} over {} points",
            row["dataset_id"],
            row["norm_group"],
            row["ratio_to_reference"],
            row["n_overlap"],
        )
    ratios["log_ratio"] = np.log(ratios["ratio_to_reference"].astype(float))
    per_experiment = ratios.groupby(["norm_group", "entry"])["log_ratio"].median().reset_index()
    groups = []
    for group, grp in per_experiment.groupby("norm_group"):
        log_r = grp["log_ratio"].to_numpy()
        n = len(log_r)
        median = float(np.median(log_r))
        # robust spread between experiments (MAD -> sigma); standard error of the median
        spread = 1.4826 * float(np.median(np.abs(log_r - median))) if n > 1 else np.nan
        groups.append(
            {
                "norm_group": group,
                "n_experiments": n,
                "n_datasets": int((ratios["norm_group"] == group).sum()),
                "median_ratio": float(np.exp(median)),
                "factor": float(np.exp(-median)),
                "factor_rel_unc": 1.253 * spread / np.sqrt(n) if n > 1 else np.nan,
                "usable": n >= config.normalisation.min_experiments_per_group
                and n > 1
                and 1.253 * spread / np.sqrt(n) <= config.normalisation.max_factor_rel_unc,
            }
        )
    factors = pd.DataFrame(
        groups,
        columns=[
            "norm_group",
            "n_experiments",
            "n_datasets",
            "median_ratio",
            "factor",
            "factor_rel_unc",
            "usable",
        ],
    )
    ratios = ratios.drop(columns="log_ratio")
    _log_group_factors(factors, config)
    return NormalisationResult(ratios, factors)


def apply_normalisation(
    points: pd.DataFrame, norm: NormalisationResult, config: DataConfig
) -> pd.DataFrame:
    """Multiply each point by its facility factor (if usable) and propagate the uncertainty.

    Adds ``norm_factor``, ``norm_factor_rel_unc``, ``norm_status`` ("reference",
    "group-factor" or "unnormalised"), ``norm_dataset_rel_unc`` (expected relative deviation
    of one data set from the reference after the factor; NaN without a factor),
    ``sigma_norm_mb`` and ``d_sigma_norm_mb``. Used by the
    build and by the fold-wise leakage check (models/normalisation_check.py).
    """
    factors = norm.group_factors
    usable = factors.loc[factors["usable"].astype(bool)].set_index("norm_group")
    is_ref = points["source_class"] == config.normalisation.reference_source_class
    factor = points["norm_group"].map(usable["factor"]).where(~is_ref, 1.0)
    rel_unc = points["norm_group"].map(usable["factor_rel_unc"]).where(~is_ref, 0.0)
    status = np.select(
        [is_ref, factor.notna()], ["reference", "group-factor"], default="unnormalised"
    )
    factor = factor.astype(float).fillna(1.0)
    rel_unc = rel_unc.astype(float).fillna(0.0)
    # How far ONE data set of the group is expected to lie from the reference after the
    # factor is applied: the between-experiment spread (1.4826 MAD of the log ratios) and
    # the standard error of the group median in quadrature. factor_rel_unc is only the
    # latter (1.253 spread / sqrt(n)), the uncertainty of the factor itself; as the prior
    # width of a per-data-set normalisation it would be ~sqrt(n) too narrow (plan 4.1).
    # NaN where no factor was applied (reference and unnormalised data sets).
    n_exp = usable["n_experiments"].astype(float)
    spread = usable["factor_rel_unc"] * np.sqrt(n_exp) / 1.253
    dataset_unc = np.hypot(spread, usable["factor_rel_unc"])
    dataset_rel_unc = points["norm_group"].map(dataset_unc).where(~is_ref).astype(float)
    out = points.assign(
        norm_factor=factor,
        norm_factor_rel_unc=rel_unc,
        norm_status=status,
        norm_dataset_rel_unc=dataset_rel_unc,
    )
    out["sigma_norm_mb"] = out["sigma_mb"] * factor
    # the factor's own uncertainty is added in quadrature (fully correlated within a group)
    out["d_sigma_norm_mb"] = np.hypot(out["d_sigma_mb"] * factor, out["sigma_norm_mb"] * rel_unc)
    for status, count in out["norm_status"].value_counts().items():
        log.info(
            "  normalisation status {}: {} points ({:.1%})",
            status,
            format_count(int(count)),
            count / max(len(out), 1),
        )
    return out


@dataclass(frozen=True)
class GammaNDataset:
    """Result of the build: all points with reasons, the kept points, and reports."""

    all_points: pd.DataFrame
    points: pd.DataFrame
    datasets: pd.DataFrame
    normalisation: NormalisationResult


def build_gamma_n_dataset(
    raw: pd.DataFrame, thresholds: pd.DataFrame, config: DataConfig
) -> GammaNDataset:
    """Select, check and normalise the (gamma,n) cross sections.

    Args:
        raw: points from :func:`nn_nuclear_xs.sources.exfor_json.read_exfor_photoneutron`.
        thresholds: per nuclide ``z, a, s_n, s_2n`` (MeV).
        config: data configuration.

    """
    q = config.quality
    log.info(
        "Selecting total (gamma,n) cross sections from {} extracted points",
        format_count(len(raw)),
    )
    df = _with_thresholds(raw, thresholds)
    df["source_class"] = df["inc_source"].map(source_class)
    # institute codes occasionally carry padding, e.g. "(1USAUI )" vs "(1USAUI)"
    institute = df["institute"].str.split(";").str[0].str.replace(r"\s+\)", ")", regex=True)
    df["norm_group"] = institute + "|" + df["source_class"]
    df["drop_reason"] = _assign_selection_reasons(df, config)

    # a cross section significantly below zero is impossible (typically produced by the
    # neutron-multiplicity sorting, s(g,1n) = s(g,xn) - 2 s(g,2n), i.e. F1 < 0)
    negative = (df["sigma_mb"] + q.n_sigma * _unc(df["sigma_mb"], df["d_sigma_mb"])) < 0
    newly_negative = negative & (df["drop_reason"] == "")
    df.loc[newly_negative, "drop_reason"] = DropReason.NEGATIVE
    log.debug("{} points are more than {} sigma below zero", int(newly_negative.sum()), q.n_sigma)

    # consistency tests use every absolute, energy-resolved point (also g2n and xn)
    usable_for_checks = df["drop_reason"].isin(
        ["", DropReason.AUXILIARY, DropReason.XN_ABOVE_S2N, DropReason.XN_DISABLED]
    )
    multiplicity = _multiplicity_violations(df[usable_for_checks], q.n_sigma)
    df.loc[multiplicity.index, "drop_reason"] = df.loc[multiplicity.index, "drop_reason"].where(
        (df.loc[multiplicity.index, "drop_reason"] != "") | (multiplicity == ""), multiplicity
    )
    log.debug(
        "Transitional-multiplicity checks: {} points violate F1 <= 1 or F2 <= 1/2",
        int((multiplicity != "").sum()),
    )
    kept = df["drop_reason"] == ""
    trk = _trk_violations(df[kept & df["quantity"].isin(DIRECT_QUANTITIES)], q.trk_bound_factor)
    df.loc[trk[trk].index, "drop_reason"] = DropReason.TRK_VIOLATION
    log.debug(
        "TRK sum-rule check: {} data sets ({} points) exceed {} x 60NZ/A mb MeV",
        df.loc[trk[trk].index, "dataset_id"].nunique(),
        int(trk.sum()),
        q.trk_bound_factor,
    )

    # a data set with many impossible points is unreliable as a whole: removing only those
    # points would keep its upward fluctuations and bias the data
    impossible = df["drop_reason"].isin(
        [DropReason.NEGATIVE, DropReason.F1_VIOLATION, DropReason.F2_VIOLATION]
    )
    candidates = (df["drop_reason"] == "") | impossible
    fraction = impossible[candidates].groupby(df.loc[candidates, "dataset_id"]).mean()
    unreliable = fraction.index[fraction > q.max_impossible_fraction]
    df.loc[df["dataset_id"].isin(unreliable) & (df["drop_reason"] == ""), "drop_reason"] = (
        DropReason.UNRELIABLE
    )
    log.debug(
        "{} data sets have more than {:.0%} impossible points and are dropped whole: {}",
        len(unreliable),
        q.max_impossible_fraction,
        list(unreliable) or "none",
    )

    kept = df["drop_reason"] == ""
    redundant = _redundant_points(df[kept])
    df.loc[redundant, "drop_reason"] = DropReason.REDUNDANT
    log.debug("{} points repeat a measurement already kept in another quantity", len(redundant))

    flagged = _subthreshold_signal(df, q.n_sigma)
    df["flag_subthreshold_signal"] = df["dataset_id"].isin(flagged)
    df["flag_nonpositive"] = df["sigma_mb"] <= 0
    df["flag_uncertainty"] = (
        df["unc_kind"].map({"none": "missing", "stat-only": "statistical-only"}).fillna("")
    )

    kept = df["drop_reason"] == ""
    log.info(
        "Flags on the kept data (kept for the modelling phase to decide): {} data sets with "
        "sub-threshold signal ({} including dropped data sets), {} points with sigma <= 0, "
        "{} points with missing and {} with statistical-only uncertainties",
        df.loc[kept & df["flag_subthreshold_signal"], "dataset_id"].nunique(),
        len(flagged),
        int((kept & df["flag_nonpositive"]).sum()),
        int((kept & (df["flag_uncertainty"] == "missing")).sum()),
        int((kept & (df["flag_uncertainty"] == "statistical-only")).sum()),
    )
    norm = compute_normalisation(df[kept & (df["sigma_mb"] > 0)], config)
    points = apply_normalisation(df[kept].copy(), norm, config)
    datasets = summarise_datasets(df, norm)

    # every point is either kept or has exactly one reason: the counts must add up
    log_reason_counts(df["drop_reason"], level="INFO", title="Drop reasons")
    n_dropped = int((df["drop_reason"] != "").sum())
    if n_dropped + len(points) != len(df):  # pragma: no cover - guards the bookkeeping
        msg = f"bookkeeping error: {n_dropped} dropped + {len(points)} kept != {len(df)}"
        raise RuntimeError(msg)
    log.info(
        "(gamma,n) data: kept {} of {} points, {} data sets, {} targets",
        format_count(len(points)),
        format_count(len(df)),
        points["dataset_id"].nunique(),
        points.groupby(["z", "a"]).ngroups,
    )
    return GammaNDataset(df, points.reset_index(drop=True), datasets, norm)


def summarise_datasets(df: pd.DataFrame, norm: NormalisationResult) -> pd.DataFrame:
    """One row per data set with provenance, kept/dropped counts and flags."""
    kept = df["drop_reason"] == ""
    summary = (
        df.assign(kept=kept)
        .groupby("dataset_id")
        .agg(
            z=("z", "first"),
            a=("a", "first"),
            quantity=("quantity", "first"),
            first_author=("first_author", "first"),
            year=("year", "first"),
            institute=("institute", "first"),
            source_class=("source_class", "first"),
            norm_group=("norm_group", "first"),
            reaction_code=("reaction_code", "first"),
            n_points=("row", "size"),
            n_kept=("kept", "sum"),
            e_min=("energy_mev", "min"),
            e_max=("energy_mev", "max"),
            subthreshold_signal=("flag_subthreshold_signal", "any"),
            main_drop_reason=(
                "drop_reason",
                lambda s: s[s != ""].mode().iloc[0] if (s != "").any() else "",
            ),
        )
        .reset_index()
    )
    return summary.merge(
        norm.dataset_ratios[["dataset_id", "ratio_to_reference", "n_overlap"]],
        on="dataset_id",
        how="left",
    )
