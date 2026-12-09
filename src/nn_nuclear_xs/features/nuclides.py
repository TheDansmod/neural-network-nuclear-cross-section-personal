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

"""Per-nuclide properties, used for both the target (A) and the residual (A-1) nucleus.

Columns are grouped by source; ``NUCLIDE_FEATURE_GROUPS`` records for each group whether
it is independent of measured photonuclear data (a requirement for features of nuclei
without (gamma,n) data) and whether it is available for every nucleus.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.physics.gdr import GdrParameters, LorentzianModel, gdr_systematics
from nn_nuclear_xs.physics.level_density import LevelDensityTable
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.physics.thresholds import separation_energies


@dataclass(frozen=True, kw_only=True)
class FeatureGroup:
    """A group of columns with common provenance."""

    columns: tuple[str, ...]
    source: str
    data_independent: bool  # does not use photonuclear data of the nucleus itself
    complete_coverage: bool  # available for every nucleus in scope
    note: str = ""


def _gdr_cols(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}_{k}" for k in ("e1", "w1", "s1", "sig1", "e2", "w2", "s2", "sig2"))


NUCLIDE_FEATURE_GROUPS: dict[str, FeatureGroup] = {
    "identity": FeatureGroup(
        columns=("z", "n", "a", "z_odd", "n_odd"),
        source="-",
        data_independent=True,
        complete_coverage=True,
    ),
    "thresholds": FeatureGroup(
        columns=("s_n", "s_2n", "s_p"),
        source="AME2020 (RIPL-4 masses)",
        data_independent=True,
        complete_coverage=True,
    ),
    "deformation_frdm": FeatureGroup(
        columns=("beta2_frdm", "beta4_frdm", "emic_frdm"),
        source="FRDM2012 (RIPL-4 masses)",
        data_independent=True,
        complete_coverage=True,
        note="emic = shell + pairing (microscopic) energy",
    ),
    "deformation_deflib": FeatureGroup(
        columns=("beta2_deflib",),
        source="RIPL deflib (from SMLO tables)",
        data_independent=True,
        complete_coverage=True,
        note="effective deformation used to calibrate the GDR systematics",
    ),
    "gdr_sys_deflib": FeatureGroup(
        columns=_gdr_cols("gdr"),
        source="SMLO systematics (Plujko 2018) + deflib deformation",
        data_independent=True,
        complete_coverage=True,
    ),
    "gdr_sys_frdm": FeatureGroup(
        columns=_gdr_cols("gdrf"),
        source="SMLO systematics (Plujko 2018) + FRDM2012 deformation",
        data_independent=True,
        complete_coverage=True,
    ),
    "ld_micro": FeatureGroup(
        columns=("ld_log10_rho_sn", "ld_log10_rho_u5", "ld_log10_n_u2"),
        source="BSkG3 + combinatorial (RIPL-4)",
        data_independent=True,
        complete_coverage=True,
        note="unnormalised microscopic tables",
    ),
    "ld_fitted_ripl": FeatureGroup(
        columns=(
            "egsm_a",
            "egsm_a_sys",
            "egsm_shell",
            "bsfg_ainf",
            "bsfg_dw",
            "bsfg_pairing",
            "ct_t",
            "ct_e0",
            "ct_ematch",
            "log10_d0_ev",
        ),
        source="RIPL-4 EGSM, RIPL-3 BSFG/CT (fitted to neutron-resonance D0)",
        data_independent=True,
        complete_coverage=False,
        note="only nuclei with measured D0; thesis-style inputs, use with availability flags",
    ),
}


def _nan_if_none(value: float | None) -> float:
    """``None`` (quantity not computable) -> NaN, so it can live in a float column."""
    return np.nan if value is None else value


def mass_table(ame: pd.DataFrame) -> dict[Nuclide, float]:
    """``{Nuclide: mass excess (MeV)}`` from the AME2020 frame."""
    return {
        Nuclide(int(z), int(a)): float(m)
        for z, a, m in ame[["z", "a", "Mexp"]].itertuples(index=False)
    }


def _gdr_columns(params: GdrParameters, prefix: str) -> dict[str, float]:
    """Flatten one- or two-component GDR parameters into eight columns with ``prefix``."""
    comps = params.components
    peaks = params.peak_cross_sections()
    first = comps[0]
    second = comps[1] if len(comps) > 1 else None
    return {
        f"{prefix}_e1": first.energy,
        f"{prefix}_w1": first.width,
        f"{prefix}_s1": first.strength,
        f"{prefix}_sig1": peaks[0],
        # spherical nuclei: second component of zero strength at the same energy/width
        f"{prefix}_e2": second.energy if second else first.energy,
        f"{prefix}_w2": second.width if second else first.width,
        f"{prefix}_s2": second.strength if second else 0.0,
        f"{prefix}_sig2": peaks[1] if second else 0.0,
    }


def _ld_columns(table: LevelDensityTable | None, s_n: float | None) -> dict[str, float]:
    """Per-nucleus level-density summaries: log10 rho at S_n and at 5 MeV, log10 N(2 MeV).

    rho(S_n) is the density probed by neutron resonances (the quantity D0 measures);
    5 MeV and N(2 MeV) characterise the continuum and the discrete-level region.
    """
    if table is None:
        return dict.fromkeys(NUCLIDE_FEATURE_GROUPS["ld_micro"].columns, np.nan)
    return {
        "ld_log10_rho_sn": float(table.log10_rho(s_n)) if s_n is not None else np.nan,
        "ld_log10_rho_u5": float(table.log10_rho(5.0)),
        "ld_log10_n_u2": float(table.log10_n_cumulative(2.0)),
    }


@dataclass(frozen=True)
class NuclideSources:
    """All per-nuclide inputs, already loaded."""

    masses: Mapping[Nuclide, float]
    frdm: pd.DataFrame
    deflib: pd.DataFrame
    abundances: pd.DataFrame
    ld_tables: Mapping[Nuclide, LevelDensityTable]
    egsm: pd.DataFrame
    bsfg: pd.DataFrame
    ct: pd.DataFrame


def _fitted_ld(sources: NuclideSources) -> pd.DataFrame:
    """D0-fitted LD parameters; RIPL rows are keyed by the compound nucleus (= this nucleus)."""
    egsm = sources.egsm.rename(
        columns={"a_value": "egsm_a", "a_sys": "egsm_a_sys", "Esh": "egsm_shell"}
    )
    bsfg = sources.bsfg.rename(
        columns={
            "ainf": "bsfg_ainf",
            "dW": "bsfg_dw",
            "pairing": "bsfg_pairing",
            "Do": "bsfg_d0_ev",
        }
    )
    ct = sources.ct.rename(columns={"T": "ct_t", "E0": "ct_e0", "Ematch": "ct_ematch"})
    out = egsm[["z", "a", "egsm_a", "egsm_a_sys", "egsm_shell"]].merge(
        bsfg[["z", "a", "bsfg_ainf", "bsfg_dw", "bsfg_pairing", "bsfg_d0_ev"]],
        on=["z", "a"],
        how="outer",
    )
    out = out.merge(ct[["z", "a", "ct_t", "ct_e0", "ct_ematch"]], on=["z", "a"], how="outer")
    out["log10_d0_ev"] = np.log10(out.pop("bsfg_d0_ev"))
    log.debug(
        "Fitted level-density parameters: {} nuclei (EGSM {}, BSFG {}, CT {})",
        len(out),
        len(egsm),
        len(bsfg),
        len(ct),
    )
    return out


def build_nuclide_table(nuclides: Iterable[Nuclide], sources: NuclideSources) -> pd.DataFrame:
    """Per-nuclide feature table for the given nuclides (targets and residuals)."""
    frdm = sources.frdm.set_index(["z", "a"])
    deflib = sources.deflib.set_index(["z", "a"])["beta2_deflib"]
    rows = []
    for nuc in sorted(set(nuclides)):
        sep = separation_energies(sources.masses, nuc)
        log.trace("{}: S_n={} S_2n={} S_p={} MeV", nuc.label, sep.s_n, sep.s_2n, sep.s_p)
        key = (nuc.z, nuc.a)
        fr = frdm.loc[key] if key in frdm.index else None
        beta_frdm = float(fr["beta2"]) if fr is not None else np.nan
        beta_deflib = float(deflib.loc[key]) if key in deflib.index else np.nan
        row: dict[str, float | int | bool] = {
            "z": nuc.z,
            "n": nuc.n,
            "a": nuc.a,
            "z_odd": nuc.z % 2,
            "n_odd": nuc.n % 2,
            "s_n": _nan_if_none(sep.s_n),
            "s_2n": _nan_if_none(sep.s_2n),
            "s_p": _nan_if_none(sep.s_p),
            "beta2_frdm": beta_frdm,
            "beta4_frdm": float(fr["beta4"]) if fr is not None else np.nan,
            "emic_frdm": float(fr["Emic"]) if fr is not None else np.nan,
            "beta2_deflib": beta_deflib,
        }
        for prefix, beta in (("gdr", beta_deflib), ("gdrf", beta_frdm)):
            if np.isfinite(beta):
                row.update(
                    _gdr_columns(gdr_systematics(nuc.z, nuc.a, beta, LorentzianModel.SMLO), prefix)
                )
            else:
                row.update(
                    dict.fromkeys(
                        NUCLIDE_FEATURE_GROUPS[
                            f"gdr_sys_{'deflib' if prefix == 'gdr' else 'frdm'}"
                        ].columns,
                        np.nan,
                    )
                )
        row.update(_ld_columns(sources.ld_tables.get(nuc), sep.s_n))
        rows.append(row)
    table = pd.DataFrame(rows)
    table = table.merge(_fitted_ld(sources), on=["z", "a"], how="left")
    abundance = sources.abundances[["z", "a", "abundance"]].rename(
        columns={"abundance": "abundance_pct"}
    )
    table = table.merge(abundance, on=["z", "a"], how="left")
    table["abundance_pct"] = table["abundance_pct"].fillna(0.0)
    _log_missing_features(table)
    return table


def _log_missing_features(table: pd.DataFrame) -> None:
    """Report, per feature group, how many nuclides lack values (and which, if few).

    Missing values in the data-independent groups are unexpected (WARNING); the fitted
    level-density group is incomplete by construction (DEBUG).
    """
    log.info("Nuclide table: {} nuclides x {} columns", len(table), table.shape[1])
    for name, group in NUCLIDE_FEATURE_GROUPS.items():
        cols = [c for c in group.columns if c in table.columns]
        incomplete = table.loc[table[cols].isna().any(axis=1), ["z", "a"]]
        if incomplete.empty:
            log.debug("  feature group {}: complete", name)
            continue
        labels = [Nuclide(int(z), int(a)).label for z, a in incomplete.to_numpy()]
        shown = ", ".join(labels[:15]) + (" ..." if len(labels) > 15 else "")  # noqa: PLR2004
        level = "DEBUG" if not group.complete_coverage else "WARNING"
        log.log(level, "  feature group {}: {} nuclides incomplete: {}", name, len(labels), shown)
