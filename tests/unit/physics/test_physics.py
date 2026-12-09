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

"""Physics helpers checked against published reference values."""

import numpy as np
import pytest

from nn_nuclear_xs.physics.gdr import (
    GdrComponent,
    GdrParameters,
    LorentzianModel,
    gdr_systematics,
    photoabsorption_cross_section,
    psf_to_cross_section,
    trk_sum_rule,
)
from nn_nuclear_xs.physics.level_density import LevelDensityTable
from nn_nuclear_xs.physics.nuclide import Nuclide, parse_exfor_nuclide
from nn_nuclear_xs.physics.thresholds import separation_energies

# AME2020 mass excesses (MeV), as given in RIPL-4 masses/mass-ame20.dat
MASSES = {
    Nuclide(62, 149): -77.136,
    Nuclide(62, 148): -79.336,
    Nuclide(62, 147): -79.266,
    Nuclide(61, 148): -76.866,
    Nuclide(82, 208): -21.749,
    Nuclide(82, 207): -22.452,
    Nuclide(82, 206): -23.786,
    Nuclide(81, 207): -21.034,
}


@pytest.mark.parametrize(
    ("nuclide", "s_n", "s_2n", "s_p"),
    [
        # AME2020 rct1/rct2 tables (keV -> MeV)
        (Nuclide(62, 149), 5.8711496, 14.0124863, 7.5589924),
        (Nuclide(82, 208), 7.3678686, 14.1056489, 8.0030539),
    ],
)
def test_separation_energies_match_ame2020(
    nuclide: Nuclide, s_n: float, s_2n: float, s_p: float
) -> None:
    """Thresholds from 1-keV-rounded masses agree with AME2020 to a few keV."""
    sep = separation_energies(MASSES, nuclide)
    assert sep.s_n == pytest.approx(s_n, abs=3e-3)
    assert sep.s_2n == pytest.approx(s_2n, abs=3e-3)
    assert sep.s_p == pytest.approx(s_p, abs=3e-3)


def test_separation_energy_missing_mass_is_none() -> None:
    """An unknown mass gives None, not an exception or a wrong number."""
    assert separation_energies(MASSES, Nuclide(62, 150)).s_n is None


def test_nuclide_helpers() -> None:
    """Residual of (gamma,n) and EXFOR code parsing (isomers detected)."""
    assert Nuclide(62, 149).gamma_n_residual() == Nuclide(62, 148)
    assert Nuclide(62, 149).label == "Sm-149"
    assert parse_exfor_nuclide("62-SM-148") == (62, 148, None)
    assert parse_exfor_nuclide("49-IN-114-M") == (49, 114, "M")
    assert parse_exfor_nuclide("0-NN-1") == (0, 1, None)
    assert parse_exfor_nuclide("ELEM/MASS") is None


@pytest.mark.parametrize(
    ("z", "a", "beta", "expected"),
    [
        # rows with In=0 of RIPL-4 gdr-parameters_exp&systematics_smlo.dat; beta from the
        # header of the matching smlo_E1 table: (E1, W1, S1, E2, W2, S2)
        (62, 149, 0.192, (13.202, 4.284, 0.400, 15.527, 4.957, 0.800)),  # prolate
        (50, 121, -0.008, (15.422, 4.927, 0.800, 15.529, 4.958, 0.400)),  # oblate
        (50, 123, 0.0, (15.361, 4.909, 1.200, None, None, None)),  # spherical
        (13, 34, 0.001, (20.173, 6.274, 1.200, None, None, None)),  # |beta| = 0.001: spherical
    ],
)
def test_gdr_systematics_reproduce_ripl(
    z: int, a: int, beta: float, expected: tuple[float | None, ...]
) -> None:
    """The SMLO systematics formulas reproduce the tabulated RIPL values."""
    params = gdr_systematics(z, a, beta, LorentzianModel.SMLO)
    got = [(c.energy, c.width, c.strength) for c in params.components]
    assert got[0] == pytest.approx(expected[:3], abs=1.5e-3)
    if expected[3] is None:
        assert len(got) == 1
    else:
        assert got[1] == pytest.approx(expected[3:], abs=1.5e-3)


def test_peak_cross_section_ripl_convention() -> None:
    """CSp = 2 S TRK / (pi W): 129.124 mb for the first 149Sm component in RIPL."""
    params = gdr_systematics(62, 149, 0.192)
    assert params.peak_cross_sections()[0] == pytest.approx(129.124, rel=2e-3)


def test_smlo_cross_section_matches_ripl_table() -> None:
    """SMLO photoabsorption equals the RIPL smlo_E1 table (149Sm, T=0) converted to mb."""
    params = gdr_systematics(62, 149, 0.192)
    # (E [MeV], f_E1 [MeV^-3]) from smlo_E1/fe1_the_062_149_photoabs_h_SMLO.dat
    table = np.array(
        [
            [4.1, 0.208e-07],
            [8.1, 0.148e-06],
            [12.1, 0.115e-05],
            [14.1, 0.170e-05],
            [16.1, 0.139e-05],
            [20.1, 0.377e-06],
            [28.1, 0.940e-07],
        ]
    )
    expected = psf_to_cross_section(table[:, 0], table[:, 1])
    got = photoabsorption_cross_section(table[:, 0], params, LorentzianModel.SMLO)
    # the table has three significant digits
    np.testing.assert_allclose(got, expected, rtol=6e-3)


def test_psf_conversion_constant() -> None:
    """Sigma = E f / 8.674e-8 (the standard conversion constant)."""
    assert psf_to_cross_section(1.0, 8.674e-8) == pytest.approx(1.0, rel=1e-3)


def test_slo_integral_obeys_trk_sum_rule() -> None:
    """The SLO integral is (pi/2) sigma_r Gamma_r = S x TRK."""
    params = GdrParameters(62, 148, (GdrComponent(15.0, 5.0, 1.2),))
    energy = np.linspace(1e-3, 2000.0, 400_001)
    integral = np.trapezoid(
        photoabsorption_cross_section(energy, params, LorentzianModel.SLO), energy
    )
    assert integral == pytest.approx(1.2 * trk_sum_rule(62, 148), rel=5e-3)


def test_cross_section_is_non_negative_and_zero_at_zero_energy() -> None:
    """Photoabsorption is physical: >= 0 everywhere and vanishing as E -> 0."""
    params = gdr_systematics(66, 162, 0.292)
    energy = np.linspace(0.0, 40.0, 401)
    sigma = photoabsorption_cross_section(energy, params)
    assert np.all(sigma >= 0)
    assert sigma[0] == 0.0


def _ld_table() -> LevelDensityTable:
    return LevelDensityTable(
        u=np.array([0.25, 1.0, 2.0, 4.0]),
        rho=np.array([0.0, 1.0, 10.0, 1000.0]),
        n_cumulative=np.array([1.0, 2.0, 8.0, 900.0]),
    )


def test_level_density_log_interpolation() -> None:
    """log10 rho is interpolated linearly in log space and clamped at the ends."""
    table = _ld_table()
    assert table.log10_rho(2.0) == pytest.approx(1.0)
    assert table.log10_rho(3.0) == pytest.approx(2.0)
    assert table.log10_rho(10.0) == pytest.approx(3.0)


def test_level_density_cumulative_below_grid_is_ground_state() -> None:
    """Below the first grid point only the ground state exists: log10 N = 0."""
    table = _ld_table()
    assert table.log10_n_cumulative(0.0) == 0.0
    assert table.log10_n_cumulative(2.0) == pytest.approx(np.log10(8.0))


def test_level_density_rejects_bad_grid() -> None:
    """A non-increasing energy grid is an error."""
    with pytest.raises(ValueError, match="strictly increasing"):
        LevelDensityTable(np.array([1.0, 1.0]), np.ones(2), np.ones(2))
