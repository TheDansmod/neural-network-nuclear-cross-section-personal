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

"""Phase 5.2 parametric model: plan T5.4 (assembly, TRK, spherical gate) and T5.7."""

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import integrate

from nn_nuclear_xs.models.parametric import (
    ParametricMember,
    ParametricParams,
    smlo_sigma,
    trk_ratio,
)
from nn_nuclear_xs.models.run_record import load_run_config
from nn_nuclear_xs.physics.gdr import (
    LorentzianModel,
    gdr_systematics,
    photoabsorption_cross_section,
)

ROOT = Path(__file__).parents[3]


def theta_of(z: int, a: int, beta2: float) -> torch.Tensor:
    """(E1, Gamma1, sigma1, E2, Gamma2, sigma2) of the SMLO systematics, as one row."""
    p = gdr_systematics(z, a, beta2)
    peaks = p.peak_cross_sections()
    comps = list(zip(p.components, peaks, strict=True))
    if len(comps) == 1:
        comps.append((p.components[0], 0.0))
    values = [v for c, s in comps for v in (c.energy, c.width, s)]
    return torch.tensor([values], dtype=torch.float64)


@pytest.mark.parametrize(("z", "a", "beta2"), [(62, 154, 0.27), (58, 140, 0.0), (66, 164, 0.3)])
def test_assembly_reproduces_the_smlo_photoabsorption(z: int, a: int, beta2: float) -> None:
    """T5.4: with the systematics parameters, smlo_sigma equals physics.gdr (P_n = 1)."""
    theta = theta_of(z, a, beta2)
    energy = np.linspace(6.0, 30.0, 97)
    ours = smlo_sigma(torch.tensor(energy), theta.repeat(len(energy), 1)).numpy()
    reference = photoabsorption_cross_section(
        energy, gdr_systematics(z, a, beta2), LorentzianModel.SMLO
    )
    np.testing.assert_allclose(ours, reference, rtol=1e-10)


def test_trk_integral_matches_direct_quadrature_and_the_sum_rule() -> None:
    """T5.4: the TRK ratio (0.5-30 MeV) agrees with quadrature to 1 %; ~ the 1.2 TRK strength."""
    z, a = 62, 154
    theta = theta_of(z, a, 0.27)
    trk = 60.0 * (a - z) * z / a
    ours = float(trk_ratio(theta, torch.tensor([trk], dtype=torch.float64))[0])
    params = gdr_systematics(z, a, 0.27)
    direct, _ = integrate.quad(
        lambda e: float(photoabsorption_cross_section(np.array([e]), params)[0]),
        0.5,
        30.0,
        limit=200,
    )
    assert ours == pytest.approx(direct / trk, rel=0.01)
    # the systematics carry S = 1.2 TRK units over 0..inf; up to 30 MeV a few % is missing
    assert 1.0 < ours < 1.2


def test_spherical_nucleus_keeps_one_component() -> None:
    """T5.4 gate: sigma_2,sys = 0 stays 0 whatever the network outputs."""
    params = ParametricParams(hidden=[4], seed=0)
    member = ParametricMember(params, ("target_a",))
    sys = theta_of(58, 140, 0.0).float()
    h = torch.randn(1, 7) * 5
    theta = member.parameters_from(h, sys)
    assert float(theta[0, 5]) == 0.0
    assert float(theta[0, 2]) > 0.0


def test_offsets_are_bounded() -> None:
    """Energies move by at most max_energy_shift; widths and peaks by at most e^max_log_scale."""
    params = ParametricParams(hidden=[4], seed=0, max_energy_shift=1.5, max_log_scale=0.5)
    member = ParametricMember(params, ("target_a",))
    sys = theta_of(66, 164, 0.3).float().repeat(200, 1)
    theta = member.parameters_from(torch.randn(200, 7) * 100, sys)
    assert torch.all((theta[:, 0] - sys[:, 0]).abs() <= 1.5 + 1e-5)
    ratio = theta[:, 1] / sys[:, 1]
    assert torch.all((ratio >= np.exp(-0.5) - 1e-5) & (ratio <= np.exp(0.5) + 1e-5))


def test_shipped_parametric_config_parses() -> None:
    """configs/parametric_smlo.toml: valid parameters, the plan's TRK range, global P_n."""
    config = load_run_config(ROOT / "configs" / "parametric_smlo.toml")
    params = ParametricParams.from_dict({**config.model.params, "seed": config.seed})
    assert config.model.kind == "parametric_ensemble"
    assert (params.trk_lo, params.trk_hi) == (1.0, 1.4)
    assert params.p_n_variant == "global"
    with pytest.raises(ValueError, match="unknown parametric"):
        ParametricParams.from_dict({"bogus": 1})
