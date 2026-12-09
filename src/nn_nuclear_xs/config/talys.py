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

"""TALYS configuration: executable, run directory, energy grid, parallelism.

Nothing here runs TALYS; see :mod:`nn_nuclear_xs.sources.talys` (decks and runner) and
:mod:`nn_nuclear_xs.sources.talys_results` (checking and parsing the outputs).

The TALYS executable is not part of this repository. It is found, in this order, from
the ``--talys`` command-line option, the ``NNXS_TALYS`` environment variable, or
``TalysConfig.executable``.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

ENV_TALYS_EXECUTABLE = "NNXS_TALYS"


@dataclass(frozen=True)
class TalysConfig:
    """Settings for generating, running and parsing TALYS photonuclear calculations.

    Attributes:
        executable: path of the TALYS binary (``None``: use ``NNXS_TALYS``).
        runs_dir: root of the run directories ``<runs_dir>/<variant>/<Sym-A>/``.
        expected_version: version line that every ``talys.out`` must contain. The decks
            and the source-code checks in this project were verified against this build;
            another build may have different defaults (see docs/references.md).
        e_min_mev, e_max_mev, e_step_mev: the coarse incident-energy grid (MeV).
        fine_step_mev, fine_width_mev: an extra grid from S_n to S_n + fine_width with
            this step, because sigma(gamma,n) rises steeply just above threshold
            (Wigner law, sigma ~ (E - S_n)^(l + 1/2)) and a 0.25 MeV grid interpolates it
            poorly. TALYS accepts at most 600 incident energies (numenin in
            A0_talys_mod.f90).
        energy_decimals: decimals of the energies written to the TALYS energy file.
        jobs: TALYS processes run in parallel. One run of a heavy nucleus needs ~1.2 GB
            of memory and ~1 min of one CPU core (measured 2026-12-07), so this is limited
            by memory rather than by cores.
        diagnostic_nuclei: (Z, A) for which ``outgamma y`` is added to the default and
            global decks, so the photon strength actually used is printed in talys.out.

    """

    executable: Path | None = None
    runs_dir: Path = Path("talys_runs")
    expected_version: str = "TALYS-2.2 (Version: December 18, 2025)"
    e_min_mev: float = 4.0
    e_max_mev: float = 30.0
    e_step_mev: float = 0.25
    fine_step_mev: float = 0.05
    fine_width_mev: float = 2.0
    energy_decimals: int = 3
    jobs: int = 6
    diagnostic_nuclei: tuple[tuple[int, int], ...] = field(
        default_factory=lambda: ((57, 139), (60, 144), (62, 149), (64, 156), (68, 166))
    )

    def resolve_executable(self, override: str | Path | None = None) -> Path:
        """Return the TALYS binary: ``override`` > ``NNXS_TALYS`` > ``executable``.

        Raises:
            FileNotFoundError: when none is set or the file does not exist.

        """
        candidate = override or os.environ.get(ENV_TALYS_EXECUTABLE) or self.executable
        if not candidate:
            msg = (
                "No TALYS executable: pass --talys PATH or set the environment variable "
                f"{ENV_TALYS_EXECUTABLE}"
            )
            raise FileNotFoundError(msg)
        path = Path(candidate).expanduser()
        if not path.is_file():
            msg = f"TALYS executable {path} does not exist"
            raise FileNotFoundError(msg)
        return path
