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

"""RIPL-4 (and vendored RIPL-3) inputs: download of the needed files and typed readers.

Fixed-format RIPL files are read with ``riplpy`` (the IAEA's own reader). Only the two
zip archives of tabulated photon strength functions, which riplpy does not read from
the archive, are parsed here (simple whitespace tables).
"""

import dataclasses
import re
import warnings
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.physics.level_density import LevelDensityTable
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.sources.download import LockFile, download_file

with warnings.catch_warnings():
    # riplpy warns at import time that no global RIPL path is set; we pass explicit paths
    warnings.simplefilter("ignore", UserWarning)
    import riplpy.densities.bsfg as ripl_bsfg
    import riplpy.densities.bskg3_comb as ripl_bskg3
    import riplpy.densities.ct as ripl_ct
    import riplpy.densities.egsm as ripl_egsm
    import riplpy.gamma.exp as ripl_gamma_exp
    import riplpy.gamma.systematics as ripl_gamma_sys
    import riplpy.masses.ab as ripl_abundance
    import riplpy.masses.ame20 as ripl_ame20
    import riplpy.masses.frdm12 as ripl_frdm12

# danish doubt: should these paths not be relocated to the config?
# (answer: yes, together with the other RIPL paths below; tracked for the Phase 6 clean-up.
# They are already pinned through Ripl4Source.files, which lists the same paths.)
GDR_EXP_SYS_SMLO = "gamma/gdr-parameters_exp&systematics_smlo.dat"
GDR_EXP_SMLO = "gamma/gdr_parameters_recommended_exp_smlo.dat"
SMLO_E1_ZIP = "gamma/smlo_E1.zip"
D1M_ZIP = "gamma/d1m.zip"

# matches: fe1_the_DDD_DDD_photoabs_h_SMLO.dat where D is a 0-9 digit
# the 2 groups of 3 digits each are capturing groups which are returned as strings
# this is the format of the filenames in the data/raw/ripl4/gamma/smlo_E1.zip file
_SMLO_MEMBER_RE = re.compile(r"fe1_the_(\d{3})_(\d{3})_photoabs_h_SMLO\.dat$")

# Z= - Matches the literal characters Z=.
# \s* - Matches zero or more whitespace characters (spaces, tabs, newlines), allowing
#       optional spacing after =.
# (\d+) - First capturing group: matches one or more digits (0-9) for the Z value.
# \s+ - Matches one or more whitespace characters separating the Z=... token from A=....
# A= - Matches the literal characters A=.
# \s* - Matches zero or more optional whitespace characters after =.
# (\d+) - Second capturing group: matches one or more digits for the A value.
# eg matches (anywhere in the string): Z= 26   A=56
_D1M_HEADER_RE = re.compile(r"Z=\s*(\d+)\s+A=\s*(\d+)")


# --------------------------------------------------------------------------------------
# fetching
# --------------------------------------------------------------------------------------


def ripl4_file_list(config: DataConfig) -> list[str]:
    """All RIPL-4 files needed for the configured scope (relative paths)."""
    # residual nuclei have the same Z as the targets
    zs = range(config.scope.z_min, config.scope.z_max + 1)
    return [*config.ripl4.files, *(config.ripl4.ld_table_template.format(z=z) for z in zs)]


def fetch_ripl4(config: DataConfig, lock: LockFile) -> Path:
    """Download the RIPL-4 subset at the pinned commit (cached, checksum-verified)."""
    src = config.ripl4
    root = config.paths.ripl4_dir
    files = ripl4_file_list(config)
    log.info("RIPL-4 at commit {}: {} files -> {}", src.commit[:12], len(files), root)
    for rel in files:
        url = f"{src.raw_base_url}/{src.commit}/{rel}"
        download_file(
            url, root / rel, lock=lock, key=f"ripl4/{rel}", timeout_s=config.http_timeout_s
        )
    log.success("All {} RIPL-4 files present and checksum-verified", len(files))
    return root


def verify_vendored(config: DataConfig, lock: LockFile) -> None:
    """Check the committed RIPL-3 files against the lock file."""
    for path in (config.vendored.ripl3_bsfg, config.vendored.ripl3_ct):
        lock.verify_or_record(f"vendored/{path.name}", path)
        log.debug("Vendored file {} verified", path)
    log.success("Vendored RIPL-3 level-density files verified against the lock")


# --------------------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------------------


def _db_to_frame(db: Any) -> pd.DataFrame:  # noqa: ANN401 - riplpy databases are untyped
    """Convert a riplpy database (``{Nuclide: Entry}``) to a DataFrame with z, a columns.

    Entry fields that clash with the identity columns (e.g. the EGSM level-density
    parameter ``a``) are renamed with a ``_value`` suffix.
    """
    rows = []
    for entry in db.data.values():
        row = {
            (f"{k}_value" if k in {"z", "a"} else k): v
            for k, v in dataclasses.asdict(entry).items()
            if k != "n"
        }
        row["z"], row["a"] = entry.n.Z, entry.n.A
        rows.append(row)
    frame = pd.DataFrame(rows)
    first = ["z", "a"]
    return frame[first + [c for c in frame.columns if c not in first]].sort_values(first)


def _loaded(frame: pd.DataFrame, what: str, path: str | Path) -> pd.DataFrame:
    """Log what a reader returned (one DEBUG line per file) and pass the frame through."""
    log.debug("Read {}: {} rows x {} columns from {}", what, len(frame), frame.shape[1], path)
    if frame.empty:
        log.warning("{} is empty ({})", what, path)
    return frame


def _path(config: DataConfig, rel: str) -> str:
    # validates that the file actually exists before it is loaded
    path = config.paths.ripl4_dir / rel
    if not path.is_file():
        msg = f"{path} missing; run the fetch step first"
        raise FileNotFoundError(msg)
    return str(path)


def load_ame2020(config: DataConfig) -> pd.DataFrame:
    """AME2020 mass excesses (MeV): z, a, flag, Mexp, Err."""
    # the flag indicates whether the mass excess is recommended (1) or experimental (2)
    # danish doubt: should the paths not be in the config? (answer: yes; Phase 6 clean-up)
    path = _path(config, "masses/mass-ame20.dat")
    return _loaded(_db_to_frame(ripl_ame20.load(file_path=path)), "AME2020 masses", path)


def load_frdm2012(config: DataConfig) -> pd.DataFrame:
    """FRDM2012 ground-state properties: deformations beta2..beta6, microscopic energy Emic."""
    # this gives the same data as AME2020 and beta2, beta3, beta4, beta6 values
    # it also gives Mth (FRDM derived mass excess) and Emic (microscopic energy)
    # the flag (fl) indicates whether the mass excess is recommended (1) or experimental (2)
    # danish doubt: should the paths not be in the config? (answer: yes; Phase 6 clean-up)
    path = _path(config, "masses/mass-frdm12.dat")
    return _loaded(_db_to_frame(ripl_frdm12.load(file_path=path)), "FRDM2012 properties", path)


def load_abundances(config: DataConfig) -> pd.DataFrame:
    """Natural isotopic abundances (%)."""
    # all the isotopes of one element add up to 100%
    # danish doubt: should the paths not be in the config? (answer: yes; Phase 6 clean-up)
    path = _path(config, "masses/abundance.dat")
    return _loaded(_db_to_frame(ripl_abundance.load(file_path=path)), "abundances", path)


def load_gdr_exp_systematics(config: DataConfig) -> pd.DataFrame:
    """RIPL SMLO GDR table (experimental where ``In == 1``, systematics otherwise).

    Not used for features (it mixes experiment and systematics); kept for validation.
    """
    path = _path(config, GDR_EXP_SYS_SMLO)
    return _loaded(
        _db_to_frame(ripl_gamma_sys.load_smlo(file_path=path)), "SMLO GDR exp+systematics", path
    )


# danish doubt: why do we need both exp&sys and exp? Does the exp&sys file not already contain
# danish doubt: all the content of the exp file?
# Answer (checked 2026-12-07 on the pinned RIPL-4 files): no. The exp&sys file has 135
# experimental rows (In = 1) with only E, Gamma, S, sigma_peak. The recommended-exp file
# has 163 fits and, in addition, the fit uncertainties (dEr1, dWr1, ...), the energy range
# of the fit (Emin, Emax), the reaction that was fitted and the literature reference.
# The extra columns are what shows *which data* a fit used (the leakage argument), and
# the 28 extra fits are not in the combined table at all.
def load_gdr_experimental(config: DataConfig) -> pd.DataFrame:
    """Recommended experimental SMLO GDR fits (evaluation only: fitted to the target data)."""
    path = _path(config, GDR_EXP_SMLO)
    return _loaded(
        _db_to_frame(ripl_gamma_exp.load_smlo(file_path=path)), "experimental GDR fits", path
    )


def load_deflib_deformations(config: DataConfig) -> pd.DataFrame:
    """Effective quadrupole deformations used by the RIPL GDR systematics ("deflib").

    The deformation is recorded in the header of each tabulated SMLO file. It comes from
    measured quadrupole moments where available, otherwise from a mass model; it does not
    depend on photonuclear data.
    """
    rows = []
    with zipfile.ZipFile(_path(config, SMLO_E1_ZIP)) as archive:
        for name in archive.namelist():
            match = _SMLO_MEMBER_RE.search(name)
            if match is None:
                continue
            with archive.open(name) as fh:
                for _ in range(10):
                    line = fh.readline().decode("ascii", errors="replace")
                    if "beta=" in line:
                        beta = float(line.split("beta=")[1].split()[0])
                        rows.append({"z": int(match[1]), "a": int(match[2]), "beta2_deflib": beta})
                        break
                else:
                    # no "beta=" in the header lines: the table format changed
                    log.warning("No deformation found in the header of {}", name)
    frame = pd.DataFrame(rows).sort_values(["z", "a"]).reset_index(drop=True)
    return _loaded(frame, "deflib deformations", SMLO_E1_ZIP)


def read_smlo_table(config: DataConfig, nuclide: Nuclide) -> pd.DataFrame:
    """Tabulated RIPL SMLO E1 strength at T = 0 for one nucleus (validation only)."""
    name = f"smlo_E1/fe1_the_{nuclide.z:03d}_{nuclide.a:03d}_photoabs_h_SMLO.dat"
    with zipfile.ZipFile(_path(config, SMLO_E1_ZIP)) as archive:
        lines = archive.read(name).decode("ascii").splitlines()
    rows = [
        line.split()[:2] for line in lines if line.strip() and not line.lstrip().startswith("#")
    ]
    log.debug("Read SMLO table {} ({} energies)", name, len(rows))
    return pd.DataFrame(np.array(rows, dtype=float), columns=["energy_mev", "f_e1"])


def parse_d1m_block_text(text: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Parse one per-Z D1M+QRPA file: ``{A: (E grid, f_E1 at U=0)}``."""
    out: dict[int, tuple[list[float], list[float]]] = {}
    current: int | None = None
    for line in text.splitlines():
        header = _D1M_HEADER_RE.search(line)
        if header is not None:
            current = int(header[2])
            out[current] = ([], [])
            continue
        fields = line.split()
        if current is None or not fields or not fields[0][0].isdigit():
            continue
        out[current][0].append(float(fields[0]))
        out[current][1].append(float(fields[1]))  # U = 0 MeV column: ground-state absorption
    return {a: (np.asarray(e), np.asarray(f)) for a, (e, f) in out.items()}


def load_d1m_psf(
    config: DataConfig, zs: Iterable[int]
) -> dict[Nuclide, tuple[np.ndarray, np.ndarray]]:
    """D1M+QRPA ground-state E1 strength (MeV^-3) on its energy grid, per nucleus."""
    result: dict[Nuclide, tuple[np.ndarray, np.ndarray]] = {}
    with zipfile.ZipFile(_path(config, D1M_ZIP)) as archive:
        names = set(archive.namelist())
        for z in zs:
            member = f"d1m/z{z:03d}_e1"
            if member not in names:
                log.warning("No D1M+QRPA table for Z={}", z)
                continue
            blocks = parse_d1m_block_text(archive.read(member).decode("ascii"))
            log.trace("D1M+QRPA Z={}: {} nuclei", z, len(blocks))
            for a, table in blocks.items():
                result[Nuclide(z, a)] = table
    log.debug("Read D1M+QRPA E1 strength for {} nuclei from {}", len(result), D1M_ZIP)
    return result


def load_level_density_tables(config: DataConfig, z: int) -> dict[Nuclide, LevelDensityTable]:
    """BSkG3 + combinatorial level densities (both parities summed) for element Z."""
    rel = config.ripl4.ld_table_template.format(z=z)
    db = ripl_bskg3.load(file_path=_path(config, rel))
    tables: dict[Nuclide, LevelDensityTable] = {}
    for entry in db.data.values():
        pos, neg = entry.positive_parity, entry.negative_parity
        if pos is None or neg is None:
            log.debug("Z={} A={}: only one parity tabulated; skipped", entry.n.Z, entry.n.A)
            continue
        u = np.asarray(pos.U, dtype=float)
        if not np.allclose(u, np.asarray(neg.U, dtype=float)):
            log.warning("Parity grids differ for Z={} A={}; skipped", entry.n.Z, entry.n.A)
            continue
        tables[Nuclide(entry.n.Z, entry.n.A)] = LevelDensityTable(
            u=u,
            rho=np.asarray(pos.rho_obs, dtype=float) + np.asarray(neg.rho_obs, dtype=float),
            n_cumulative=np.asarray(pos.Ncumul, dtype=float) + np.asarray(neg.Ncumul, dtype=float),
        )
    log.trace("Level densities Z={}: {} nuclei from {}", z, len(tables), rel)
    return tables


def load_egsm_ripl4(config: DataConfig) -> pd.DataFrame:
    """RIPL-4 EGSM level-density parameters (D0-fitted; rows keyed by compound nucleus)."""
    path = _path(config, "densities/total/level-densities-egsm.dat")
    return _loaded(_db_to_frame(ripl_egsm.load(file_path=path)), "RIPL-4 EGSM parameters", path)


def load_ripl3_bsfg(config: DataConfig) -> pd.DataFrame:
    """Vendored RIPL-3 BSFG parameters (D0- and level-fitted; keyed by compound nucleus)."""
    path = config.vendored.ripl3_bsfg
    return _loaded(_db_to_frame(ripl_bsfg.load(file_path=str(path))), "RIPL-3 BSFG", path)


def load_ripl3_ct(config: DataConfig) -> pd.DataFrame:
    """Vendored RIPL-3 constant-temperature parameters (fitted; keyed by compound nucleus)."""
    path = config.vendored.ripl3_ct
    return _loaded(_db_to_frame(ripl_ct.load(file_path=str(path))), "RIPL-3 CT", path)
