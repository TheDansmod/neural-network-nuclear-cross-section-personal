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

"""Energy windows of sigma(gamma,n), defined from data-independent quantities only.

Different physics dominates in different energy ranges, so every metric is reported per
window (plan, section 0):

* **W1 threshold**, S_n <= E < S_n + 3 MeV: neutron emission competes with gamma decay;
  the level densities matter most here (and the p-process sensitivity is highest).
* **W2 flank**, between W1 and the GDR: the rising (or falling) side of the resonance.
* **W3 peak**, E_1 - Gamma_1/2 <= E <= E_hi + Gamma_hi/2: the GDR itself, set by the
  photon strength function. E_1, Gamma_1 belong to the lower SMLO-systematics component;
  (E_hi, Gamma_hi) to the upper one for a deformed nucleus (S_2 > 0), else to the first.
* **W4 above S_2n**, E >= S_2n: (gamma,2n) is open and takes flux from (gamma,n).

They are assigned in the order W4, W1, W3, W2 (the first that applies wins), so a point
just above S_2n is W4 even if it lies in the GDR. Only AME2020 thresholds and the SMLO
*systematics* enter, never the measured cross sections: otherwise the evaluation regions
would depend on the data being evaluated.
"""

from enum import StrEnum

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

THRESHOLD_WINDOW_MEV = 3.0


class Window(StrEnum):
    """Energy windows (see the module docstring)."""

    THRESHOLD = "W1_threshold"
    FLANK = "W2_flank"
    PEAK = "W3_peak"
    ABOVE_S2N = "W4_above_s2n"


WINDOW_ORDER: tuple[Window, ...] = (Window.THRESHOLD, Window.FLANK, Window.PEAK, Window.ABOVE_S2N)


def assign_windows(  # noqa: PLR0913 - one argument per physical input, all arrays
    energy: npt.ArrayLike,
    *,
    s_n: npt.ArrayLike,
    s_2n: npt.ArrayLike,
    gdr_e1: npt.ArrayLike,
    gdr_w1: npt.ArrayLike,
    gdr_e2: npt.ArrayLike,
    gdr_w2: npt.ArrayLike,
    gdr_s2: npt.ArrayLike,
) -> npt.NDArray[np.str_]:
    """Window of each point (all arguments broadcast; energies and widths in MeV).

    ``gdr_*`` are the SMLO-systematics parameters of the target (``target_gdr_*``
    columns); ``gdr_s2`` is the strength of the second component (0 for spherical
    nuclei). Points below S_n get W1 too, but the data set has none (pandera invariant).
    """
    e = np.asarray(energy, dtype=np.float64)
    sn = np.asarray(s_n, dtype=np.float64)
    s2n = np.asarray(s_2n, dtype=np.float64)
    e1, w1 = np.asarray(gdr_e1, dtype=np.float64), np.asarray(gdr_w1, dtype=np.float64)
    deformed = np.asarray(gdr_s2, dtype=np.float64) > 0
    e_hi = np.where(deformed, np.asarray(gdr_e2, dtype=np.float64), e1)
    w_hi = np.where(deformed, np.asarray(gdr_w2, dtype=np.float64), w1)
    peak = (e >= e1 - w1 / 2) & (e <= e_hi + w_hi / 2)
    return np.select(
        [e >= s2n, e < sn + THRESHOLD_WINDOW_MEV, peak],
        [Window.ABOVE_S2N.value, Window.THRESHOLD.value, Window.PEAK.value],
        default=Window.FLANK.value,
    )
