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

"""Tabulated nuclear level densities and the quantities (gamma,n) depends on.

After photoabsorption the target nucleus A sits at excitation energy E* = E_gamma.
Neutron emission leaves the residual A-1 at U <= E_gamma - S_n, so the open phase space
is governed by the residual's level density, via the number of accessible levels
N_{A-1}(E_gamma - S_n). Gamma-decay competition depends on rho_A near E_gamma.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# floor used when taking logarithms of densities that are exactly zero at low U
# danish doubt: should be in config file
# Answer: no; it is a numerical guard (log of 0), not a modelling choice. Any value far
# below the smallest non-zero tabulated density (2.8e-4 /MeV in the BSkG3 tables for
# Z = 40-83, checked 2026-12-07) gives the same results.
_RHO_FLOOR: float = 1.0e-10


@dataclass(frozen=True)
class LevelDensityTable:
    """Parity-summed level density of one nucleus on an excitation-energy grid.

    Attributes:
        u: excitation energies (MeV), strictly increasing.
        rho: total level density (levels/MeV), both parities summed.
        n_cumulative: cumulative number of levels below ``u`` (both parities).

    danish doubt: what does parity summed mean - what parity?

    Answer: every nuclear level has a parity, + or -, the sign its wave function takes
    under spatial inversion (r -> -r). Microscopic (combinatorial) tables give the level
    density separately for positive- and negative-parity levels, rho(U, pi). Phenomeno-
    logical models assume both parities equally likely at high U; at low U the
    microscopic values differ. The *total* density of levels of either parity,
    rho = rho(+) + rho(-), is what we use. (For an E1 photon on an even-even 0+ target
    only 1- states are reached, so a parity-resolved feature is a possible refinement.)

    """

    u: FloatArray
    rho: FloatArray
    n_cumulative: FloatArray

    def __post_init__(self) -> None:
        """Validate the grid."""
        if not (len(self.u) == len(self.rho) == len(self.n_cumulative)):
            msg = "u, rho and n_cumulative must have equal lengths"
            raise ValueError(msg)
        if np.any(np.diff(self.u) <= 0):
            msg = "excitation-energy grid must be strictly increasing"
            raise ValueError(msg)

    def log10_rho(self, u: FloatArray | float) -> FloatArray:
        """log10 of the level density at ``u``, interpolated linearly in log space.

        Values below the first grid point are clamped to the first point, values above
        the last grid point to the last point.
        """
        log_rho = np.log10(np.maximum(self.rho, _RHO_FLOOR))
        # np.interp(x, xp, fp):
        # compute linearly interpolated values at x, for a function with given
        # discrete data points (xp, fp), evaluated at x. See diagram on page:
        # https://numpy.org/doc/stable/reference/generated/numpy.interp.html
        return np.interp(np.asarray(u, dtype=np.float64), self.u, log_rho)

    def log10_n_cumulative(self, u: FloatArray | float) -> FloatArray:
        """log10 of the cumulative level count below ``u`` (at least the ground state).

        Below the first grid point the nucleus has only its ground state: N = 1.
        """
        u_arr = np.asarray(u, dtype=np.float64)
        log_n = np.log10(np.maximum(self.n_cumulative, 1.0))
        out = np.interp(u_arr, self.u, log_n)
        return np.where(u_arr < self.u[0], 0.0, out)
