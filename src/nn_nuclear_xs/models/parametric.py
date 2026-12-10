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

"""Phase 5.2: the parametric-output model (per-nucleus GDR parameters).

**Model** (plan 5.2). A network of *nucleus-level* features only (``FEATURE_SETS
["parametric"]``: no energy) predicts offsets from the SMLO systematics of the two GDR
components (Plujko et al., ADNDT 123-124 (2018); physics.gdr):

    E_k = E_k,sys + dE_max tanh(h),  Gamma_k = Gamma_k,sys exp(r tanh(h')),
    sigma_k = sigma_k,sys exp(r tanh(h'')),          k = 1, 2,

and the cross section is assembled with physics:

    sigma(gamma,n)(E) = sigma_abs,SMLO(E; theta) x P_n^TALYS(E),

    sigma_abs,SMLO = sum_k sigma_k Gamma_k E^2 Gamma_k(E) / ((E^2 - E_k^2)^2 + E^2 Gamma_k(E)^2),
    Gamma_k(E) = Gamma_k E / E_k     (the SMLO at T = 0, as physics.gdr),

with P_n^TALYS = clip(sigma_TALYS(gamma,n) / sigma_TALYS,abs, 0, 1) of the data-independent
``global`` run (plan A.2-10; 0 below S_n, it falls above S_2n as (gamma,2n) opens). A
spherical nucleus has sigma_2,sys = 0, so its second component stays 0 (the gate of the
plan, through the systematics).

**Priors.** The offsets are centred on 0 (the systematics) by a penalty
``offset_penalty`` x mean(squared offsets in their natural units: dE/1 MeV, d ln Gamma,
d ln sigma), and bounded (``max_energy_shift``, ``max_log_scale``). A soft TRK constraint
penalises the integral of sigma_abs up to 30 MeV outside [1.0, 1.4] x 60 NZ/A mb MeV
(``trk_range``; the range of the plan, consistent with kappa = 0.1-0.4 of Berman & Fultz,
RMP 47, 713 (1975)).

**Uncertainty** as in Phase 4: an ensemble over bootstrap resamples of the nuclei, the
data-set factors c_d, and a model-error sd, here *relative* (s = mu x softplus(h_s) x 0.2:
the parametric shape cannot depend on energy otherwise).

**Output.** Besides the cross section, the ensemble-mean parameters of each held-out
nucleus (``par_e1`` ... ``par_sig2``) are written to the predictions, so they can be compared
with the experimental GDR fits of RIPL *after* training (validation only; never an input).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from loguru import logger as log
from torch import nn

from nn_nuclear_xs.models.data import TrainingTable
from nn_nuclear_xs.models.uq import DeepEnsemble, HeteroscedasticBBNN, UQParams, _Tensors
from nn_nuclear_xs.physics.constants import TRK_MB_MEV

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
P_N_COLUMN = "p_n_talys"
SYS_COLUMNS = (
    "target_gdr_e1",
    "target_gdr_w1",
    "target_gdr_sig1",
    "target_gdr_e2",
    "target_gdr_w2",
    "target_gdr_sig2",
)
PARAM_NAMES = ("e1", "w1", "sig1", "e2", "w2", "sig2")
N_PARAMS = len(PARAM_NAMES)
TRK_E_MAX = 30.0  # MeV, upper limit of the TRK integral (plan 5.2)
TRK_GRID = np.linspace(0.5, TRK_E_MAX, 120)
REL_SD_SCALE = 0.2


@dataclass(frozen=True)
class ParametricParams(UQParams):
    """Phase 4 ensemble parameters plus the GDR-offset priors and the TRK constraint."""

    max_energy_shift: float = 2.0  # MeV
    max_log_scale: float = 0.7  # factor e^0.7 ~ 2 on widths and peak cross sections
    offset_penalty: float = 0.01
    trk_weight: float = 1.0
    trk_lo: float = 1.0
    trk_hi: float = 1.4
    p_n_variant: str = "global"

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "ParametricParams":
        """Build from a config's ``[model.params]`` (unknown keys are an error)."""
        unknown = sorted(set(params) - set(cls.__dataclass_fields__))
        if unknown:
            msg = f"unknown parametric parameter(s): {unknown}"
            raise ValueError(msg)
        return cls(**params)


def smlo_sigma(energy: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """SMLO photoabsorption (mb) at ``energy`` (n,) for parameters ``theta`` (n, 6).

    Columns of theta: E1, Gamma1, sigma1, E2, Gamma2, sigma2 (MeV, MeV, mb); identical to
    physics.gdr.photoabsorption_cross_section with the RIPL peak cross sections.
    """
    e = energy
    total = torch.zeros_like(e)
    for k in range(2):
        e_k, w_k, s_k = theta[:, 3 * k], theta[:, 3 * k + 1], theta[:, 3 * k + 2]
        w_e = w_k * e / e_k
        total = total + s_k * w_k * e**2 * w_e / ((e**2 - e_k**2) ** 2 + e**2 * w_e**2)
    return total


def trk_ratio(theta: torch.Tensor, trk: torch.Tensor) -> torch.Tensor:
    """Integral of sigma_abs from 0.5 to 30 MeV over 60 NZ/A, per row of theta (trapezoid)."""
    grid = torch.tensor(TRK_GRID, dtype=theta.dtype, device=theta.device)
    n = theta.shape[0]
    e = grid.repeat(n)
    sig = smlo_sigma(e, theta.repeat_interleave(len(grid), dim=0)).reshape(n, len(grid))
    integral = torch.trapezoid(sig, grid, dim=1)
    return integral / trk


class ParametricMember(HeteroscedasticBBNN):
    """One network: nucleus features -> GDR offsets; sigma assembled with SMLO x P_n."""

    params: ParametricParams

    def __init__(self, params: UQParams, columns: tuple[str, ...]) -> None:
        """As the parent; ``params`` must be :class:`ParametricParams`."""
        if not isinstance(params, ParametricParams):
            msg = "ParametricMember needs ParametricParams"
            raise TypeError(msg)
        super().__init__(params, columns)
        self._last: tuple[torch.Tensor, torch.Tensor] | None = None

    def _n_outputs(self) -> int:
        return N_PARAMS + 1

    def _aux_tensor(self, frame: pd.DataFrame) -> torch.Tensor:
        """[E, P_n, six systematics parameters, TRK] per point."""
        trk = TRK_MB_MEV * (frame["target_a"] - frame["target_z"]) * frame["target_z"]
        trk = trk / frame["target_a"]
        cols = np.column_stack(
            [
                frame["energy_mev"].to_numpy(dtype=np.float64),
                frame[P_N_COLUMN].to_numpy(dtype=np.float64),
                frame[list(SYS_COLUMNS)].to_numpy(dtype=np.float64),
                trk.to_numpy(dtype=np.float64),
            ]
        )
        return torch.tensor(cols, dtype=torch.float32)

    def parameters_from(self, h: torch.Tensor, sys: torch.Tensor) -> torch.Tensor:
        """Theta (n, 6) from the raw outputs and the systematics (n, 6)."""
        p = self.params
        theta = []
        for k in range(2):
            e = sys[:, 3 * k] + p.max_energy_shift * torch.tanh(h[:, 3 * k])
            w = sys[:, 3 * k + 1] * torch.exp(p.max_log_scale * torch.tanh(h[:, 3 * k + 1]))
            s = sys[:, 3 * k + 2] * torch.exp(p.max_log_scale * torch.tanh(h[:, 3 * k + 2]))
            theta += [torch.clamp(e, min=1.0), w, s]
        return torch.stack(theta, dim=1)

    def _offsets(self, h: torch.Tensor) -> torch.Tensor:
        p = self.params
        scale = torch.tensor(
            [p.max_energy_shift, p.max_log_scale, p.max_log_scale] * 2, device=h.device
        )
        return torch.tanh(h[:, :N_PARAMS]) * scale

    def _outputs(
        self, x: torch.Tensor, aux: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.network is not None  # noqa: S101 - internal invariant
        if aux is None:
            msg = "the parametric model needs energies, P_n and the systematics"
            raise ValueError(msg)
        aux = aux.to(x.device)
        h = self.network(x)
        theta = self.parameters_from(h, aux[:, 2:8])
        mu = smlo_sigma(aux[:, 0], theta) * aux[:, 1]
        sd = mu * REL_SD_SCALE * nn.functional.softplus(h[:, N_PARAMS])
        self._last = (h, theta)
        return mu, sd

    def _penalty(self, data: _Tensors) -> torch.Tensor | float:
        """Offset prior plus the soft TRK constraint (nucleus-balanced means)."""
        if self._last is None or data.aux is None:
            return 0.0
        p = self.params
        h, theta = self._last
        w = data.w / torch.sum(data.w)
        offsets = self._offsets(h)
        total = p.offset_penalty * torch.sum(w * torch.sum(offsets**2, dim=1))
        if p.trk_weight > 0:
            # one representative row per nucleus is enough, but the rows share parameters,
            # so the point-weighted mean equals the nucleus mean; a subsample keeps it cheap
            idx = torch.arange(0, theta.shape[0], max(1, theta.shape[0] // 256))
            ratio = trk_ratio(theta[idx], data.aux[idx, 8].to(theta.device))
            excess = torch.relu(p.trk_lo - ratio) + torch.relu(ratio - p.trk_hi)
            total = total + p.trk_weight * torch.mean(excess**2)
        return total

    def gdr_parameters(self, frame: pd.DataFrame) -> FloatArray:
        """Fitted (E1, Gamma1, sigma1, E2, Gamma2, sigma2) for the rows of a frame."""
        if self.network is None:
            msg = "gdr_parameters called before fit"
            raise RuntimeError(msg)
        x = torch.tensor(self.scaler.transform(frame), dtype=torch.float32)
        sys = torch.tensor(
            frame[list(SYS_COLUMNS)].to_numpy(dtype=np.float64), dtype=torch.float32
        )
        self.network.eval()
        with torch.no_grad():
            return self.parameters_from(self.network(x), sys).numpy().astype(np.float64)


class ParametricEnsemble(DeepEnsemble):
    """Deep ensemble of :class:`ParametricMember` networks."""

    member_class = ParametricMember


class ParametricModel:
    """Per-nucleus GDR parameters -> sigma(gamma,n), with Phase 4 uncertainties."""

    def __init__(self, params: ParametricParams, columns: tuple[str, ...]) -> None:
        """Load the TALYS table for P_n; the ensemble is created here, fitted in :meth:`fit`."""
        from nn_nuclear_xs.models.talys_baseline import LEAKY_VARIANTS, load_talys_xs  # noqa: PLC0415

        if params.p_n_variant in LEAKY_VARIANTS:
            msg = f"P_n must come from a data-independent TALYS variant, not {params.p_n_variant}"
            raise ValueError(msg)
        self.params = params
        self.columns = columns
        self.talys_xs = load_talys_xs()
        self.ensemble = ParametricEnsemble(params, columns)

    def _with_p_n(self, frame: pd.DataFrame) -> pd.DataFrame:
        from nn_nuclear_xs.models.talys_baseline import neutron_branching  # noqa: PLC0415

        out = frame.copy()
        p_n = neutron_branching(self.talys_xs, out, self.params.p_n_variant)
        below = out["energy_mev"].to_numpy() < out["target_s_n"].to_numpy()
        out[P_N_COLUMN] = np.where(below, 0.0, p_n)
        return out

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Add P_n to the table and fit the ensemble."""
        frame = table.frame.copy()
        frame[P_N_COLUMN] = 0.0
        frame.iloc[rows, frame.columns.get_loc(P_N_COLUMN)] = self._with_p_n(
            table.frame.iloc[rows]
        )[P_N_COLUMN].to_numpy()
        self.ensemble.fit(TrainingTable(frame, table.feature_set, table.point_filter), rows)

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Mixture prediction plus the ensemble-mean GDR parameters of each row's nucleus."""
        frame = self._with_p_n(table.frame.iloc[rows])
        out = self.ensemble.predict_frame(frame)
        params = np.mean(
            [cast("ParametricMember", m).gdr_parameters(frame) for m in self.ensemble.members],
            axis=0,
        )  # (n, 6)
        for i, name in enumerate(PARAM_NAMES):
            out[f"par_{name}"] = params[:, i]
        out[P_N_COLUMN] = frame[P_N_COLUMN].to_numpy()
        log.debug("Parametric model: predicted {} rows", len(rows))
        return out

    def save(self, directory: Path) -> None:
        """Save the ensemble (members, OOB predictions)."""
        self.ensemble.save(directory)
