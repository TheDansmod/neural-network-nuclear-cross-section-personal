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

"""Data configuration: source pins, paths, scope and selection rules.

Every external input is pinned to an immutable git commit, so a fresh clone
fetches byte-identical files (checked against ``data/sources.lock.json``).
See the "Data Provenance" section of the README for the meaning of each source.
"""

from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------
# Source pins
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExforJsonSource:
    """EXFOR library as one JSON document per entry (IAEA-NDS/exfor_json).

    Only the photonuclear EXFOR areas (G, K, L, M) are fetched (sparse checkout, ~43 MB).
    All entries with photoneutron data for 40 <= Z <= 83 live in these areas (checked
    against the full EXFOR 2025 master file).
    """

    repo_url: str = "https://github.com/IAEA-NDS/exfor_json.git"
    commit: str = "36b38778d9feb27d0142cd052f078ad2452c2e31"  # 2026-09-08
    areas: tuple[str, ...] = ("G", "K", "L", "M")


@dataclass(frozen=True)
class ExfortablesSource:
    """IAEA-NDS/exfortables_py: used only as an independent cross-check of our parsing."""

    raw_base_url: str = "https://raw.githubusercontent.com/IAEA-NDS/exfortables_py"
    repo_url: str = "https://github.com/IAEA-NDS/exfortables_py.git"
    commit: str = "f9c2d73f780b576cf1276b8e4018fddd1430fee8"  # 2026-09-11


@dataclass(frozen=True)
class Ripl4Source:
    """Individual files of the RIPL-4 GitHub release (IAEA-NDS/RIPL-4).

    The repository is ~4 GB; only the files listed here are downloaded (~400 MB for the
    default Z range, dominated by the per-Z microscopic level-density tables).
    """

    raw_base_url: str = "https://raw.githubusercontent.com/IAEA-NDS/RIPL-4"
    commit: str = "9fab0be31484d5c920e243524153b8f565b03693"  # 2026-11-13
    files: tuple[str, ...] = (
        "masses/mass-ame20.dat",  # AME2020 mass excesses -> separation energies
        "masses/mass-frdm12.dat",  # FRDM2012: beta2, beta4, microscopic energy (all nuclei)
        "masses/abundance.dat",  # natural abundances -> candidate (stable) targets
        "gamma/gdr-parameters_exp&systematics_smlo.dat",  # SMLO params (validation only)
        "gamma/gdr_parameters_recommended_exp_smlo.dat",  # exp. GDR fits (evaluation only)
        "gamma/smlo_E1.zip",  # SMLO tables: deflib deformation + formula validation
        "gamma/d1m.zip",  # D1M+QRPA microscopic E1 strength (all nuclei)
        "densities/total/level-densities-egsm.dat",  # RIPL-4 EGSM (D0-fitted, optional)
    )
    # per-Z microscopic level density tables (BSkG3 + combinatorial)
    ld_table_template: str = "densities/total/bskg3-comb/z{z:03d}.tab"


@dataclass(frozen=True)
class VendoredSource:
    """Files that cannot be fetched automatically (IAEA web server returns HTTP 403).

    They are committed to the repository and checked against the lock file.
    """

    ripl3_bsfg: Path = Path("data/vendored/ripl3/level-densities-bfmeff.dat")
    ripl3_ct: Path = Path("data/vendored/ripl3/level-densities-ctmeff.dat")


# --------------------------------------------------------------------------------------
# Scope and selection rules
# --------------------------------------------------------------------------------------

LANTHANIDES_Z: tuple[int, int] = (57, 71)


@dataclass(frozen=True)
class Scope:
    """Which target nuclei are in the data set.

    Z >= 40 keeps (gamma,p) competition small; Z <= 83 excludes actinides, where
    photofission competes with neutron emission.
    """

    z_min: int = 40
    z_max: int = 83
    # danish doubt: why have we restricted E_max to 30.0 MeV?
    # Answer: the question being modelled is threshold -> GDR. For A = 90-210 the SMLO
    # systematics put the GDR components at 12-18 MeV with widths of 4-6 MeV (checked on
    # data/interim/nuclides.parquet), so the GDR is essentially exhausted by ~25 MeV. Above,
    # (gamma,n) is small and falls as (gamma,2n), (gamma,3n) take over, photoabsorption is
    # dominated by the quasi-deuteron mechanism (a different physics), and data are
    # sparse (only 292 points dropped by this cut). The TALYS decks also stop at 30 MeV.
    e_max_mev: float = 30.0


@dataclass(frozen=True)
class ExforSelection:
    """Rules deciding which EXFOR data count as a total (gamma,n) cross section."""

    # only the total cross section: SF5 (branch) must be empty (no PAR, isomer ratios...)
    # SF8: BRS marks cross sections unfolded from bremsstrahlung yields (e.g. Penfold-Leiss),
    # given versus photon energy -> sigma(E), accepted (data given only versus the
    # bremsstrahlung end-point energy are rejected separately). BRA/SPA/AV are flux
    # averages and REL is relative: rejected.
    accepted_sf8: tuple[str | None, ...] = (None, "BRS")
    # EVAL = Varlamov-type experimental-theoretical evaluations (model-dependent)
    include_evaluated: bool = False
    # the sum (G,N)+(G,N+P) is the "(gamma,1n)" quantity of Livermore/Saclay; (gamma,np)
    # is negligible for Z >= 40 below ~20 MeV (Coulomb barrier), so it is accepted
    accept_n_plus_np_sum: bool = True
    # below S2n the neutron-yield (G,X)0-NN-1 and (G,SN) equal sigma(gamma,1n)
    include_xn_below_s2n: bool = True
    # stay this far below S2n to allow for the beam energy spread
    xn_s2n_margin_mev: float = 1.0
    accepted_data_units: dict[str, float] = field(
        default_factory=lambda: {"MB": 1.0, "B": 1.0e3, "MILLI-B": 1.0, "MICRO-B": 1.0e-3}
    )


@dataclass(frozen=True)
class QualityRules:
    """Thresholds of the physical-consistency checks."""

    # number of standard deviations used when testing an inequality against data
    n_sigma: float = 2.0
    # TRK bound: integral of sigma(gamma,n) over E must stay below this x 60NZ/A mb MeV
    trk_bound_factor: float = 1.5
    # minimum overlapping points to compute a dataset/reference ratio
    min_overlap_points: int = 3
    # ignore the lowest part of the reference curve (noisy, threshold region)
    min_reference_fraction_of_peak: float = 0.1
    # a data set with more than this fraction of physically impossible points is dropped
    max_impossible_fraction: float = 0.1


@dataclass(frozen=True)
class Normalisation:
    """Data-driven, facility-level normalisation to the reference measurement technique.

    Laser-Compton-scattering (LCS) photons are quasi-monochromatic with an absolutely
    measured flux; LCS (gamma,n) data are used as the reference scale.
    """

    reference_source_class: str = "LCS"
    # independent experiments (EXFOR entries) needed before a group factor is trusted
    min_experiments_per_group: int = 2
    # a factor less precise than this (relative standard error) is not applied
    max_factor_rel_unc: float = 0.15


@dataclass(frozen=True)
class DataPaths:
    """Directory layout: raw (fetched, immutable) -> interim -> processed."""

    root: Path = Path("data")
    raw: Path = Path("data/raw")
    interim: Path = Path("data/interim")
    processed: Path = Path("data/processed")
    reports: Path = Path("data/processed/reports")
    lock_file: Path = Path("data/sources.lock.json")

    @property
    def exfor_json_dir(self) -> Path:
        """Sparse checkout of exfor_json."""
        return self.raw / "exfor_json"

    @property
    def ripl4_dir(self) -> Path:
        """RIPL-4 subset, with the original directory layout (riplpy expects it)."""
        return self.raw / "ripl4"

    @property
    def exfortables_dir(self) -> Path:
        """Selected exfortables_py files (validation only)."""
        return self.raw / "exfortables_py"


@dataclass(frozen=True)
class DataConfig:
    """Complete data configuration."""

    paths: DataPaths = field(default_factory=DataPaths)
    exfor_json: ExforJsonSource = field(default_factory=ExforJsonSource)
    exfortables: ExfortablesSource = field(default_factory=ExfortablesSource)
    ripl4: Ripl4Source = field(default_factory=Ripl4Source)
    vendored: VendoredSource = field(default_factory=VendoredSource)
    scope: Scope = field(default_factory=Scope)
    selection: ExforSelection = field(default_factory=ExforSelection)
    quality: QualityRules = field(default_factory=QualityRules)
    normalisation: Normalisation = field(default_factory=Normalisation)
    http_timeout_s: float = 120.0
