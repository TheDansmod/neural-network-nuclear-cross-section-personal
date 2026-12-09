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

"""Phase 4 comparison methods on the same heteroscedastic network: MC-dropout and Laplace.

Both wrap one :class:`~nn_nuclear_xs.models.uq.HeteroscedasticBBNN` (same features,
likelihood, data-set random effect and hyper-parameters as an ensemble member, fitted on
all training nuclei with a validation split of nuclei) and return the same prediction
columns as the deep ensemble: ``pred_mb``, ``pred_sd_model`` (the network's model-error
sd s), ``pred_sd_epistemic`` and ``pred_sd`` (both in quadrature). Plan 4.1 and §B: these
are the controlled comparisons for the ensemble.

**MC-dropout** (Gal & Ghahramani, ICML 2016). The network is trained with dropout (rate
from ``bbnn_core``); at prediction time dropout stays on and T = 100 masks are drawn. The
T Gaussians (mu_t, s_t) are combined like ensemble members, by the law of total variance.

**Last-layer Laplace** (MacKay 1992; Kristiadi et al., ICML 2020; Daxberger et al.,
NeurIPS 2021), hand-written (plan 4.3, decision 3). Only the weights theta of the *mean*
output of the last layer are treated as random; the model-error output s and the data-set
factors c_d stay at their fitted values. With features phi(x) (last hidden layer and a 1)
and a = phi . theta, the mean is mu = S softplus(a), so the Jacobian is
``J = c_d S sigmoid(a) phi``. For the Gaussian likelihood with the training variance
v = dy_stat^2 + s^2 + s0^2, the generalised Gauss-Newton posterior precision is

    H(lambda) = sum_i w_i J_i^T J_i / v_i + lambda I,

and the predictive uses the linearised ("GLM") predictive of Immer et al. (AISTATS 2021):
``var_epistemic(x) = J(x) H^-1 J(x)^T`` (with c = 1 for a new data set).

* **Weights w_i** are the training weights 1/N_n per nucleus (they sum to the number of
  nuclei; option ``likelihood_weighting = "nucleus"``, a *choice*): plan §B argues that the
  data constrain ~107 nuclei, not 14,561 independent points, and an unweighted sum would
  contract the posterior ~N_n-fold. ``"point"`` (w = 1) is available as an ablation.
* **Prior precision lambda** maximises the Laplace approximation of the log evidence with
  theta fixed at the fitted value (MacKay 1992; post-hoc, as in Daxberger et al. 2021):
  ``log Z(lambda) = const - lambda |theta|^2 / 2 + P/2 log lambda - 1/2 log det H(lambda)``,
  on a log grid. No inner folds are needed.
* The ``laplace-torch`` package (Daxberger et al.) cannot take a per-point noise or a
  softplus link, so it is used only as a cross-check of :func:`last_layer_precision` and
  :func:`glm_variance` in the fixed-noise, identity-link case (tests).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from loguru import logger as log
from torch import nn

from nn_nuclear_xs.models.data import TrainingTable
from nn_nuclear_xs.models.nn import OUTPUT_SCALE_MB, nucleus_weights, split_validation_nuclei
from nn_nuclear_xs.models.uq import HeteroscedasticBBNN, UQParams, mixture

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
# log10 grid of the prior precision for the evidence maximisation
PRIOR_PRECISION_GRID = np.logspace(-6, 6, 241)


def _features(net: HeteroscedasticBBNN, frame: pd.DataFrame) -> torch.Tensor:
    """Standardised network inputs for the rows of a feature frame."""
    return torch.tensor(net.scaler.transform(frame), dtype=torch.float32)


def _below_threshold(frame: pd.DataFrame) -> npt.NDArray[np.bool_]:
    return frame["energy_mev"].to_numpy() < frame["target_s_n"].to_numpy()


def _fit_member(
    params: UQParams, columns: tuple[str, ...], table: TrainingTable, rows: IntArray
) -> tuple[HeteroscedasticBBNN, IntArray]:
    """Fit one heteroscedastic network; return it and the rows it was fitted on."""
    fit_rows, val_rows = split_validation_nuclei(table.frame["nucleus"], rows, params.seed)
    net = HeteroscedasticBBNN(params, columns)
    net.fit(table, fit_rows, val_rows)
    return net, fit_rows


# --------------------------------------------------------------------------------------
# MC-dropout
# --------------------------------------------------------------------------------------


class MCDropoutBBNN:
    """One heteroscedastic BB-NN; predictive = mixture over T dropout masks (Model protocol)."""

    def __init__(self, params: UQParams, columns: tuple[str, ...], n_samples: int = 100) -> None:
        """Remember the hyper-parameters; ``n_samples`` = T dropout masks at prediction."""
        if params.dropout <= 0:
            msg = "MC-dropout needs dropout > 0"
            raise ValueError(msg)
        self.params, self.columns, self.n_samples = params, columns, n_samples
        self.net: HeteroscedasticBBNN | None = None

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Fit the network (dropout active during training, as for every member)."""
        self.net, _ = _fit_member(self.params, self.columns, table, rows)

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Mixture over ``n_samples`` dropout masks; reproducible (seeded generator)."""
        if self.net is None or self.net.network is None:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        x = _features(self.net, frame)
        torch.manual_seed(self.params.seed)
        self.net.network.train()  # dropout on; the network has no batch-norm
        mu = np.empty((self.n_samples, len(frame)))
        sd = np.empty_like(mu)
        with torch.no_grad():
            for t in range(self.n_samples):
                m, s = self.net._outputs(x)  # noqa: SLF001 - same package, shared head
                mu[t], sd[t] = m.numpy(), s.numpy()
        self.net.network.eval()
        below = _below_threshold(frame)
        mu[:, below], sd[:, below] = 0.0, 0.0
        return mixture(mu, sd)

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Prediction columns for ``rows`` of the table."""
        return self.predict_frame(table.frame.iloc[rows])

    def save(self, directory: Path) -> None:
        """Save the underlying network and ``mc_dropout.json``."""
        if self.net is not None:
            self.net.save(directory)
        meta = {"n_samples": self.n_samples, "dropout": self.params.dropout}
        (directory / "mc_dropout.json").write_text(json.dumps(meta, indent=2) + "\n")


# --------------------------------------------------------------------------------------
# last-layer Laplace
# --------------------------------------------------------------------------------------


def last_layer_precision(
    jacobian: torch.Tensor, variance: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Generalised Gauss-Newton term sum_i w_i J_i^T J_i / v_i (P x P; no prior)."""
    scaled = jacobian * torch.sqrt(weight / variance)[:, None]
    return scaled.T @ scaled


def glm_variance(jacobian: torch.Tensor, covariance: torch.Tensor) -> torch.Tensor:
    """Linearised predictive variance J Sigma J^T for each row of ``jacobian``."""
    return torch.einsum("np,pq,nq->n", jacobian, covariance, jacobian)


def log_evidence(
    ggn: torch.Tensor, theta: torch.Tensor, prior_precision: FloatArray
) -> FloatArray:
    """Laplace log evidence up to a lambda-independent constant, for each lambda.

    ``-lambda |theta|^2 / 2 + P/2 log lambda - 1/2 log det(GGN + lambda I)``; the data
    term at the fitted theta does not depend on lambda (MacKay, Neural Comput. 4, 448 (1992),
    evidence framework; post-hoc form as in Daxberger et al. 2021).
    """
    eig = torch.linalg.eigvalsh(ggn.double()).clamp(min=0).numpy()
    sq = float(theta.double() @ theta.double())
    p = len(eig)
    lam = np.asarray(prior_precision, dtype=np.float64)
    logdet = np.log(eig[None, :] + lam[:, None]).sum(axis=1)
    return -0.5 * lam * sq + 0.5 * p * np.log(lam) - 0.5 * logdet


@dataclass
class _LaplaceState:
    prior_precision: float
    covariance: torch.Tensor
    log_evidence: FloatArray


class LastLayerLaplaceBBNN:
    """One heteroscedastic BB-NN with a last-layer Laplace posterior on its mean output."""

    def __init__(
        self, params: UQParams, columns: tuple[str, ...], likelihood_weighting: str = "nucleus"
    ) -> None:
        """Remember the hyper-parameters; see the module doc for ``likelihood_weighting``."""
        if likelihood_weighting not in {"nucleus", "point"}:
            msg = "likelihood_weighting must be 'nucleus' or 'point'"
            raise ValueError(msg)
        self.params, self.columns = params, columns
        self.likelihood_weighting = likelihood_weighting
        self.net: HeteroscedasticBBNN | None = None
        self.state: _LaplaceState | None = None

    def _last_layer(self) -> nn.Linear:
        assert self.net is not None  # noqa: S101
        assert self.net.network is not None  # noqa: S101
        last = self.net.network[-1]
        assert isinstance(last, nn.Linear)  # noqa: S101
        return last

    def _phi_and_a(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Last-layer features with a bias column, and the mean output's pre-activation."""
        assert self.net is not None  # noqa: S101
        assert self.net.network is not None  # noqa: S101
        self.net.network.eval()
        with torch.no_grad():
            hidden = self.net.network[:-1](x)
            phi = torch.cat([hidden, torch.ones(len(x), 1)], dim=1)
            a = phi @ self.theta()
        return phi, a

    def theta(self) -> torch.Tensor:
        """Fitted last-layer weights and bias of the mean output (P = width + 1)."""
        last = self._last_layer()
        return torch.cat([last.weight[0], last.bias[:1]]).detach()

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Fit the network, then the Laplace posterior on its fit rows."""
        self.net, fit_rows = _fit_member(self.params, self.columns, table, rows)
        frame = table.frame.iloc[fit_rows]
        x = _features(self.net, frame)
        phi, a = self._phi_and_a(x)
        with torch.no_grad():
            _, s = self.net._outputs(x)  # noqa: SLF001 - same package, shared head
        c = np.ones(len(frame))
        if self.net.log_c is not None:
            factors = self.net.dataset_factors()
            c = frame["dataset_id"].astype(str).map(factors).fillna(1.0).to_numpy()
        jac = (
            torch.tensor(c, dtype=torch.float32)[:, None]
            * OUTPUT_SCALE_MB
            * torch.sigmoid(a)[:, None]
            * phi
        )
        noise = self.net.measurement.noise_variance(frame)
        variance = torch.tensor(noise, dtype=torch.float32) + s**2
        weight = (
            torch.tensor(nucleus_weights(frame["nucleus"]), dtype=torch.float32)
            if self.likelihood_weighting == "nucleus"
            else torch.ones(len(frame))
        )
        ggn = last_layer_precision(jac, variance, weight).double()
        evidence = log_evidence(ggn, self.theta(), PRIOR_PRECISION_GRID)
        best = int(np.argmax(evidence))
        lam = float(PRIOR_PRECISION_GRID[best])
        if best in {0, len(PRIOR_PRECISION_GRID) - 1}:
            log.warning("Laplace prior precision at the edge of its grid: {:.3g}", lam)
        precision = ggn + lam * torch.eye(len(ggn), dtype=torch.float64)
        self.state = _LaplaceState(lam, torch.linalg.inv(precision), evidence)
        log.debug(
            "Last-layer Laplace: P = {}, prior precision {:.3g} ({} weighting), {} fit points",
            len(ggn),
            lam,
            self.likelihood_weighting,
            len(frame),
        )

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """MAP mean, model-error sd s, and the linearised epistemic sd (c = 1)."""
        if self.net is None or self.state is None:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        x = _features(self.net, frame)
        phi, a = self._phi_and_a(x)
        with torch.no_grad():
            mu, s = self.net._outputs(x)  # noqa: SLF001 - same package, shared head
        jac = (OUTPUT_SCALE_MB * torch.sigmoid(a)[:, None] * phi).double()
        var_epi = glm_variance(jac, self.state.covariance).clamp(min=0).numpy()
        below = _below_threshold(frame)
        mu_np = np.where(below, 0.0, mu.numpy().astype(np.float64))
        s_np = np.where(below, 0.0, s.numpy().astype(np.float64))
        epi = np.where(below, 0.0, np.sqrt(var_epi))
        return pd.DataFrame(
            {
                "pred_mb": mu_np,
                "pred_sd_model": s_np,
                "pred_sd_epistemic": epi,
                "pred_sd": np.sqrt(s_np**2 + epi**2),
            }
        )

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Prediction columns for ``rows`` of the table."""
        return self.predict_frame(table.frame.iloc[rows])

    def save(self, directory: Path) -> None:
        """Save the network, ``laplace.json`` (prior precision, evidence curve) and Sigma."""
        if self.net is not None:
            self.net.save(directory)
        if self.state is not None:
            meta: dict[str, Any] = {
                "prior_precision": self.state.prior_precision,
                "likelihood_weighting": self.likelihood_weighting,
                "grid": PRIOR_PRECISION_GRID.tolist(),
                "log_evidence": self.state.log_evidence.tolist(),
            }
            (directory / "laplace.json").write_text(json.dumps(meta, indent=2) + "\n")
            torch.save(self.state.covariance, directory / "laplace_covariance.pt")
