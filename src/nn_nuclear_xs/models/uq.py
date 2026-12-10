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

"""Phase 4 uncertainty: heteroscedastic BB-NN with a data-set random effect; deep ensembles.

**Model** (plan section B and 4.1). For point i of data set d,

    y_i ~ N(c_d mu(x_i), dy_stat,i^2 + s(x_i)^2 + s0^2),   log c_d ~ N(0, tau_d^2).

* ``mu(x)`` is the cross section (mb, softplus output as in the BB-NN, 0 below S_n);
  ``s(x)`` is the *model-error* standard deviation (mb, a second softplus output): the
  scatter of real cross sections around what the features can explain.
* ``dy_stat`` is the point's uncertainty *without* the normalisation part
  (:func:`statistical_uncertainty`); the normalisation enters only through ``c_d``.
  Using the total ``dy`` here as well would count it twice.
* ``c_d`` is one factor per training data set, estimated jointly with the network (MAP,
  i.e. "profiled"; the plan allows profiling or marginalising). It absorbs the data set's
  residual normalisation, so a mis-normalised data set cannot drag ``mu``. It is never
  used for prediction (c = 1).
* ``tau_d`` (:func:`normalisation_width`): for data sets normalised with a facility
  factor, the expected deviation of one data set after the factor,
  ``norm_dataset_rel_unc`` (between-experiment spread and the factor's standard error in
  quadrature; NOT ``norm_factor_rel_unc``, which is only the standard error and ~sqrt(n)
  too small); ``tau_reference`` for the reference (LCS) data sets; ``tau_unnormalised``
  for data sets without a factor (0.05 and 0.15; plan 4.3, decision 4, and
  ``docs/references.md``, Phase 4).

**Weights.** Points are weighted 1/N_n per nucleus as in the BB-NN (each nucleus counts the
same). The prior of c_d gets the weight of its data set's points, so within a data set the
balance between likelihood and prior is that of the unweighted posterior.

**beta-NLL** (Seitzer et al., ICLR 2022), an option beyond the plan: the point NLL is
multiplied by a stop-gradient var^beta, rescaled to mean 1 so the learning rate keeps its
meaning. beta = 0 (the default) is the plan's Gaussian NLL; beta > 0 stops high-variance
points from keeping the mean unfitted, a known failure of heteroscedastic NLL training.
On the synthetic data (T4.1) beta = 0 and 0.5 calibrate equally (2026-12-08); whether
beta > 0 helps on the real data is decided on inner folds.

**Early stopping** on validation nuclei with the predictive NLL of a measurement in a
*new* data set: variance ``dy_stat^2 + s^2 + s0^2 + (tau_d mu)^2`` with c = 1.

**Deep ensemble** (Lakshminarayanan et al., NeurIPS 2017; plan 4.1): M members with
different seeds, each trained on a bootstrap resample of the training *nuclei*
(multiplicities as weights, so a nucleus drawn twice counts twice; duplicating rows would
not, because the weights are per nucleus); the out-of-bag nuclei early-stop the member.
The mixture is summarised by its mean and the law of total variance:
``var = mean_m s_m^2 (model error) + var_m mu_m (epistemic)``.

**Out-of-bag predictions** (plan 4.3, decision of 2026-12-09: the "bootstrap shortcut" for
fitting the variance temperature and the conformal scale without nested refits). For every
training row, the mixture of the members whose bag did *not* contain that row's nucleus
(about 37 % of the members, Efron & Tibshirani 1997, JASA 92, 548, the ".632" paper) is
written to ``oob_predictions.parquet`` with ``n_oob_members``. Two known approximations,
recorded and checked against true nested CV on one run (plan 4.3): (1) the OOB mixture has
~M/e members, so its epistemic part is noisier than the full ensemble's; (2) each member is
early-stopped on its own OOB nuclei, so its OOB error is slightly optimistic (one stopping
epoch is selected on them). The per-member test predictions are also saved
(``member_predictions.npz``) so smaller ensembles can be evaluated without refitting.
"""

import copy
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from loguru import logger as log
from torch import nn

from nn_nuclear_xs.models.data import FALLBACK_REL_UNC, TARGET_COLUMN, TrainingTable
from nn_nuclear_xs.models.nn import (
    OUTPUT_SCALE_MB,
    TrainingHistory,
    make_mlp,
    nucleus_weights,
    resolve_device,
    split_validation_nuclei,
)
from nn_nuclear_xs.models.preprocessing import FeatureScaler

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
# scale of the model-error output: softplus(0) * 10 mb ~ 7 mb at initialisation
MODEL_SD_SCALE_MB = 10.0
# seeds of ensemble members: seed * MEMBER_SEED_STRIDE + m (distinct across run seeds)
MEMBER_SEED_STRIDE = 1000


# --------------------------------------------------------------------------------------
# parameters and the measurement model
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class UQParams:
    """Hyper-parameters of the heteroscedastic BB-NN and its ensemble."""

    hidden: list[int] = field(default_factory=lambda: [128, 128, 64])
    activation: str = "silu"
    dropout: float = 0.05
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    abs_floor_mb: float = 0.5  # numerical floor s0 of every variance
    beta_nll: float = 0.0  # 0: Gaussian NLL (plan); > 0: beta-NLL (option)
    random_effect: bool = True  # per-data-set c_d; False: total dy, no c_d (ablation)
    # widths checked against the literature and the data on 2026-12-09 (docs/references.md,
    # Phase 4): LCS flux 3 % + efficiency 3 % + thickness ~1 % = 4.3-4.4 %, rounded up to
    # 0.05; data sets without a facility factor: single-experiment groups log-sd 0.15,
    # IAEA-2019 Saclay/Livermore ratios 0.76-1.34
    tau_reference: float = 0.05
    tau_unnormalised: float = 0.15
    max_epochs: int = 2000
    patience: int = 100
    n_members: int = 10
    bootstrap: bool = True
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        """Reject values outside their meaning."""
        if not 0.0 <= self.beta_nll <= 1.0:
            msg = f"beta_nll must be in [0, 1], got {self.beta_nll}"
            raise ValueError(msg)
        if self.n_members < 1:
            msg = f"n_members must be >= 1, got {self.n_members}"
            raise ValueError(msg)
        if min(self.tau_reference, self.tau_unnormalised, self.abs_floor_mb) <= 0:
            msg = "tau_reference, tau_unnormalised and abs_floor_mb must be > 0"
            raise ValueError(msg)

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "UQParams":
        """Build from a config's ``[model.params]`` (unknown keys are an error)."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(params) - known - {"drop_groups"})
        if unknown:
            msg = f"unknown UQ parameter(s): {unknown}"
            raise ValueError(msg)
        return cls(**{k: v for k, v in params.items() if k in known})


def statistical_uncertainty(frame: pd.DataFrame) -> FloatArray:
    """Point uncertainty (mb) *without* the facility-normalisation part.

    ``d_sigma_mb * norm_factor``: the published uncertainty scaled like the cross section.
    Where EXFOR gives none, 10 % of |sigma| (as in models.data.total_uncertainty).
    """
    sigma = frame[TARGET_COLUMN].abs()
    stat = frame["d_sigma_mb"] * frame["norm_factor"]
    return stat.fillna(FALLBACK_REL_UNC * sigma).clip(lower=1e-6).to_numpy(dtype=np.float64)


def normalisation_width(
    frame: pd.DataFrame, *, tau_reference: float, tau_unnormalised: float
) -> FloatArray:
    """Prior width tau_d of log c_d for each point's data set (see the module doc).

    A group-factor width is floored at ``tau_reference``: a data set normalised to the
    reference cannot be known better than the reference itself (a group whose
    experiments agree exactly would otherwise get tau = 0).
    """
    status = frame["norm_status"].to_numpy()
    if "norm_dataset_rel_unc" in frame.columns:
        group = np.fmax(frame["norm_dataset_rel_unc"].to_numpy(dtype=np.float64), tau_reference)
    else:
        group = np.full(len(frame), np.nan)
    tau = np.select(
        [status == "reference", status == "unnormalised"],
        [tau_reference, tau_unnormalised],
        default=group,
    ).astype(np.float64)
    if not np.all(np.isfinite(tau)):
        msg = (
            "group-factor points without norm_dataset_rel_unc: rebuild the data or train "
            "with data.fold_normalisation = true (the fold tables carry the column)"
        )
        raise ValueError(msg)
    return tau


@dataclass(frozen=True)
class MeasurementModel:
    """How a measured point scatters around a predicted cross section.

    With the random effect: ``var = sd_pred^2 + dy_stat^2 + (tau_d mu)^2 + s0^2`` (a point
    of a new data set, c = 1). Without: ``var = sd_pred^2 + dy^2 + s0^2`` (the total dy,
    normalisation included, as in the chi^2 of the BB-NN).
    """

    random_effect: bool
    tau_reference: float
    tau_unnormalised: float
    abs_floor_mb: float

    @classmethod
    def from_params(cls, p: UQParams) -> "MeasurementModel":
        """Return the measurement model a network with these parameters was trained with."""
        return cls(p.random_effect, p.tau_reference, p.tau_unnormalised, p.abs_floor_mb)

    def noise_variance(self, frame: pd.DataFrame) -> FloatArray:
        """Per-point variance (mb^2) not involving the prediction: dy^2 + s0^2."""
        dy = statistical_uncertainty(frame) if self.random_effect else frame["dy"].to_numpy()
        return np.asarray(dy, dtype=np.float64) ** 2 + self.abs_floor_mb**2

    def tau(self, frame: pd.DataFrame) -> FloatArray:
        """tau_d per point (0 without the random effect)."""
        if not self.random_effect:
            return np.zeros(len(frame))
        return normalisation_width(
            frame, tau_reference=self.tau_reference, tau_unnormalised=self.tau_unnormalised
        )

    def measurement_sd(
        self, frame: pd.DataFrame, mu: npt.ArrayLike, sd_pred: npt.ArrayLike
    ) -> FloatArray:
        """Return the sd of a measured point around ``mu`` (for calibration checks)."""
        mu_a = np.asarray(mu, dtype=np.float64)
        sd_a = np.asarray(sd_pred, dtype=np.float64)
        var = sd_a**2 + self.noise_variance(frame) + (self.tau(frame) * mu_a) ** 2
        return np.sqrt(var)


# --------------------------------------------------------------------------------------
# one heteroscedastic network
# --------------------------------------------------------------------------------------


def gaussian_nll(y: torch.Tensor, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """Point-wise Gaussian negative log-likelihood without the constant log(2 pi)/2."""
    return 0.5 * (torch.log(var) + (y - mean) ** 2 / var)


@dataclass
class _Tensors:
    x: torch.Tensor
    y: torch.Tensor
    w: torch.Tensor
    noise_var: torch.Tensor
    tau: torch.Tensor
    aux: torch.Tensor | None = None  # per-point extra input of a subclass (e.g. a base sigma)


class HeteroscedasticBBNN:
    """BB-NN with a model-error output and per-data-set factors (one ensemble member)."""

    def __init__(self, params: UQParams, columns: tuple[str, ...]) -> None:
        """Remember the hyper-parameters and the feature columns."""
        self.params = params
        self.columns = columns
        self.measurement = MeasurementModel.from_params(params)
        self.scaler = FeatureScaler(columns=columns)
        self.network: nn.Sequential | None = None
        self.datasets: list[str] = []
        self.fit_nuclei: list[str] = []
        self.log_c: torch.Tensor | None = None
        self.history = TrainingHistory()

    def _tensors(self, frame: pd.DataFrame, multiplicity: FloatArray | None) -> _Tensors:
        device = resolve_device(self.params.device)
        weight = nucleus_weights(frame["nucleus"])
        if multiplicity is not None:
            weight = weight * multiplicity

        def t(values: npt.ArrayLike) -> torch.Tensor:
            return torch.tensor(np.asarray(values), dtype=torch.float32, device=device)

        return _Tensors(
            x=t(self.scaler.transform(frame)),
            y=t(frame[TARGET_COLUMN].to_numpy()),
            w=t(weight),
            noise_var=t(self.measurement.noise_variance(frame)),
            tau=t(self.measurement.tau(frame)),
            aux=self._aux_tensor(frame),
        )

    def _n_outputs(self) -> int:
        """Network outputs: mu and the model-error sd (subclasses may need more)."""
        return 2

    def _aux_tensor(self, frame: pd.DataFrame) -> torch.Tensor | None:  # noqa: ARG002 - hook
        """Per-point auxiliary input of a subclass (none here; see models.residual)."""
        return None

    def _penalty(self, data: _Tensors) -> torch.Tensor | float:  # noqa: ARG002 - hook
        """Extra training penalty of a subclass, computed after ``_outputs`` (none here)."""
        return 0.0

    def _outputs(
        self,
        x: torch.Tensor,
        aux: torch.Tensor | None = None,  # noqa: ARG002 - used by subclasses
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.network is not None  # noqa: S101 - internal invariant
        h = self.network(x)
        mu = OUTPUT_SCALE_MB * nn.functional.softplus(h[:, 0])
        sd = MODEL_SD_SCALE_MB * nn.functional.softplus(h[:, 1])
        return mu, sd

    def _training_loss(
        self, data: _Tensors, codes: torch.Tensor, prior_w: torch.Tensor, prior_tau: torch.Tensor
    ) -> torch.Tensor:
        mu, sd = self._outputs(data.x, data.aux)
        var = data.noise_var + sd**2
        mean = mu * torch.exp(self.log_c[codes]) if self.log_c is not None else mu
        nll = gaussian_nll(data.y, mean, var)
        if self.params.beta_nll > 0:
            factor = var.detach() ** self.params.beta_nll
            nll = nll * factor / (torch.sum(data.w * factor) / torch.sum(data.w))
        loss = torch.sum(data.w * nll) / torch.sum(data.w) + self._penalty(data)
        if self.log_c is not None:
            prior = torch.sum(prior_w * self.log_c**2 / (2 * prior_tau**2))
            loss = loss + prior / torch.sum(data.w)
        return loss

    def _validation_nll(self, data: _Tensors) -> float:
        mu, sd = self._outputs(data.x, data.aux)
        var = data.noise_var + sd**2 + (data.tau * mu) ** 2
        nll = gaussian_nll(data.y, mu, var)
        return float(torch.sum(data.w * nll) / torch.sum(data.w))

    def _dataset_prior(
        self, frame: pd.DataFrame, data: _Tensors
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Integer data-set codes per point, and prior weight and width per data set."""
        codes_np, uniques = pd.factorize(frame["dataset_id"], sort=True)
        self.datasets = [str(u) for u in uniques]
        codes = torch.tensor(codes_np, dtype=torch.long, device=data.x.device)
        n = len(self.datasets)
        ones = torch.ones_like(data.w)
        count = torch.zeros(n, device=data.x.device).index_add_(0, codes, ones)
        prior_w = torch.zeros(n, device=data.x.device).index_add_(0, codes, data.w) / count
        prior_tau = torch.zeros(n, device=data.x.device).index_add_(0, codes, data.tau) / count
        return codes, prior_w, prior_tau

    def fit(
        self,
        table: TrainingTable,
        rows: IntArray,
        validation_rows: IntArray | None = None,
        multiplicity: FloatArray | None = None,
    ) -> None:
        """Train on ``rows`` (weights x ``multiplicity``); early-stop on validation nuclei."""
        p = self.params
        if validation_rows is None:
            if multiplicity is not None:
                msg = "multiplicity needs explicit validation_rows"
                raise ValueError(msg)
            rows, validation_rows = split_validation_nuclei(table.frame["nucleus"], rows, p.seed)
        torch.manual_seed(p.seed)
        fit_frame = table.frame.iloc[rows]
        self.fit_nuclei = sorted(set(fit_frame["nucleus"]))
        self.scaler = FeatureScaler(columns=self.columns).fit(fit_frame)
        data = self._tensors(fit_frame, multiplicity)
        val = self._tensors(table.frame.iloc[validation_rows], None)
        self.network = make_mlp(
            data.x.shape[1], list(p.hidden), p.activation, p.dropout, n_outputs=self._n_outputs()
        ).to(data.x.device)
        groups: list[dict[str, Any]] = [
            {"params": list(self.network.parameters()), "weight_decay": p.weight_decay}
        ]
        codes = prior_w = prior_tau = torch.zeros(0)
        self.log_c = None
        if p.random_effect:
            codes, prior_w, prior_tau = self._dataset_prior(fit_frame, data)
            self.log_c = torch.zeros(len(self.datasets), device=data.x.device, requires_grad=True)
            groups.append({"params": [self.log_c], "weight_decay": 0.0})
        optimiser = torch.optim.AdamW(groups, lr=p.learning_rate)
        best: tuple[dict[str, torch.Tensor], torch.Tensor | None] | None = None
        best_loss, since_best = np.inf, 0
        self.history = TrainingHistory()
        for epoch in range(p.max_epochs):
            self.network.train()
            optimiser.zero_grad()
            loss = self._training_loss(data, codes, prior_w, prior_tau)
            loss.backward()
            optimiser.step()
            self.network.eval()
            with torch.no_grad():
                val_nll = self._validation_nll(val)
            self.history.train_loss.append(loss.item())
            self.history.val_loss.append(val_nll)
            if val_nll < best_loss:
                best_loss, since_best = val_nll, 0
                self.history.best_epoch = epoch
                log_c = self.log_c.detach().clone() if self.log_c is not None else None
                best = (copy.deepcopy(self.network.state_dict()), log_c)
            else:
                since_best += 1
                if since_best >= p.patience:
                    break
        if best is not None:
            self.network.load_state_dict(best[0])
            if best[1] is not None:
                self.log_c = best[1]
        log.debug(
            "Heteroscedastic BB-NN (seed {}): {} points, {} data sets; best epoch {} of {}, "
            "validation NLL {:.4g}",
            p.seed,
            len(rows),
            len(self.datasets),
            self.history.best_epoch,
            len(self.history.val_loss),
            best_loss,
        )

    def dataset_factors(self) -> pd.Series:
        """Fitted c_d per training data set (empty without the random effect)."""
        if self.log_c is None:
            return pd.Series(dtype=float, name="c_d")
        values = np.exp(self.log_c.detach().cpu().numpy().astype(np.float64))
        return pd.Series(values, index=pd.Index(self.datasets, name="dataset_id"), name="c_d")

    def predict_frame(self, frame: pd.DataFrame) -> tuple[FloatArray, FloatArray]:
        """(mu, s) in mb for the rows of a feature frame; both exactly 0 below S_n."""
        if self.network is None:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        x = torch.tensor(
            self.scaler.transform(frame),
            dtype=torch.float32,
            device=resolve_device(self.params.device),
        )
        self.network.eval()
        with torch.no_grad():
            mu_t, sd_t = self._outputs(x, self._aux_tensor(frame))
        below = frame["energy_mev"].to_numpy() < frame["target_s_n"].to_numpy()
        mu = np.where(below, 0.0, mu_t.cpu().numpy().astype(np.float64))
        sd = np.where(below, 0.0, sd_t.cpu().numpy().astype(np.float64))
        return mu, sd

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """``pred_mb`` and ``pred_sd`` (model-error standard deviation) for ``rows``."""
        mu, sd = self.predict_frame(table.frame.iloc[rows])
        return pd.DataFrame({"pred_mb": mu, "pred_sd": sd})

    def save(self, directory: Path) -> None:
        """Weights, scaler, hyper-parameters, history and the fitted data-set factors."""
        directory.mkdir(parents=True, exist_ok=True)
        fitted = self.network is not None
        if self.network is not None:
            torch.save(
                {k: v.cpu() for k, v in self.network.state_dict().items()},
                directory / "weights.pt",
            )
        meta = {
            "params": asdict(self.params),
            "columns": list(self.columns),
            "scaler_mean": self.scaler.mean_.tolist() if fitted else None,
            "scaler_scale": self.scaler.scale_.tolist() if fitted else None,
            "best_epoch": self.history.best_epoch,
            "n_epochs": len(self.history.val_loss),
        }
        (directory / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
        self.dataset_factors().to_csv(directory / "dataset_factors.csv")


# --------------------------------------------------------------------------------------
# deep ensemble
# --------------------------------------------------------------------------------------


def mixture(mu: FloatArray, sd: FloatArray) -> pd.DataFrame:
    """Mean and law-of-total-variance summary of an (M, n) ensemble of Gaussians."""
    mean = mu.mean(axis=0)
    model_var = (sd**2).mean(axis=0)
    epistemic_var = mu.var(axis=0)
    return pd.DataFrame(
        {
            "pred_mb": mean,
            "pred_sd_model": np.sqrt(model_var),
            "pred_sd_epistemic": np.sqrt(epistemic_var),
            "pred_sd": np.sqrt(model_var + epistemic_var),
        }
    )


@dataclass(frozen=True)
class MemberData:
    """Rows a member is fitted and early-stopped on, and the fit rows' multiplicities."""

    fit_rows: IntArray
    validation_rows: IntArray
    multiplicity: FloatArray
    n_out_of_bag: int


def member_rows(nuclei: pd.Series, rows: IntArray, seed: int, *, bootstrap: bool) -> MemberData:
    """Bootstrap over nuclei (out-of-bag nuclei validate), or a plain validation split."""
    if not bootstrap:
        fit, val = split_validation_nuclei(nuclei, rows, seed)
        return MemberData(fit, val, np.ones(len(fit)), 0)
    keys = np.asarray(nuclei)[rows]
    unique = np.array(sorted(set(keys)))
    rng = np.random.default_rng(seed)
    counts = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
    in_bag = dict(zip(unique, counts, strict=True))
    if np.all(counts > 0):  # no out-of-bag nucleus (tiny tables only): split the bag
        fit, val = split_validation_nuclei(nuclei, rows, seed)
        mult = np.array([in_bag[k] for k in np.asarray(nuclei)[fit]], dtype=np.float64)
        return MemberData(fit, val, mult, 0)
    is_fit = np.array([in_bag[k] > 0 for k in keys])
    fit = rows[is_fit]
    mult = np.array([in_bag[k] for k in keys[is_fit]], dtype=np.float64)
    return MemberData(fit, rows[~is_fit], mult, int(np.sum(counts == 0)))


def out_of_bag_mixture(
    frame: pd.DataFrame, mu: FloatArray, sd: FloatArray, is_oob: npt.NDArray[np.bool_]
) -> pd.DataFrame:
    """Mixture over each row's out-of-bag members; rows that are never out of bag are dropped.

    ``mu``, ``sd`` and ``is_oob`` are (M, n) over the rows of ``frame``. Returns the rows of
    ``frame`` (all columns) with :func:`mixture`'s columns and ``n_oob_members``.
    """
    n_oob = is_oob.sum(axis=0)
    keep = n_oob > 0
    weights = is_oob[:, keep] / n_oob[keep]
    mean = (weights * mu[:, keep]).sum(axis=0)
    model_var = (weights * sd[:, keep] ** 2).sum(axis=0)
    epistemic_var = (weights * (mu[:, keep] - mean) ** 2).sum(axis=0)
    summary = pd.DataFrame(
        {
            "pred_mb": mean,
            "pred_sd_model": np.sqrt(model_var),
            "pred_sd_epistemic": np.sqrt(epistemic_var),
            "pred_sd": np.sqrt(model_var + epistemic_var),
            "n_oob_members": n_oob[keep],
        }
    )
    rows = frame.iloc[np.flatnonzero(keep)].reset_index(drop=True)
    return pd.concat([rows, summary], axis=1)


class DeepEnsemble:
    """M heteroscedastic BB-NNs on bootstrap resamples of the nuclei (Model protocol)."""

    # the member type; models.residual swaps in a network that corrects a base prediction
    member_class: type[HeteroscedasticBBNN] = HeteroscedasticBBNN

    def __init__(self, params: UQParams, columns: tuple[str, ...]) -> None:
        """Remember the hyper-parameters; members are created by :meth:`fit`."""
        self.params = params
        self.columns = columns
        self.members: list[HeteroscedasticBBNN] = []
        self.member_info: list[dict[str, int]] = []
        self.oob_predictions: pd.DataFrame | None = None
        self.member_outputs: dict[str, npt.NDArray[Any]] | None = None

    def member_seed(self, m: int) -> int:
        """Seed of member ``m`` (also the seed of its bootstrap draw)."""
        return self.params.seed * MEMBER_SEED_STRIDE + m

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Fit every member on its own bootstrap of the training nuclei."""
        self.members, self.member_info = [], []
        frame = table.frame.iloc[rows]
        oob_mu = np.zeros((self.params.n_members, len(rows)))
        oob_sd = np.zeros_like(oob_mu)
        is_oob = np.zeros(oob_mu.shape, dtype=bool)
        for m in range(self.params.n_members):
            seed = self.member_seed(m)
            split = member_rows(
                table.frame["nucleus"], rows, seed, bootstrap=self.params.bootstrap
            )
            member = self.member_class(replace(self.params, seed=seed), self.columns)
            member.fit(table, split.fit_rows, split.validation_rows, split.multiplicity)
            self.members.append(member)
            self.member_info.append(
                {"seed": seed, "fit_points": len(split.fit_rows), "out_of_bag": split.n_out_of_bag}
            )
            if split.n_out_of_bag > 0:  # out-of-bag = the validation nuclei of a bootstrap
                is_oob[m] = np.isin(rows, split.validation_rows)
                oob_mu[m], oob_sd[m] = member.predict_frame(frame)
        self.oob_predictions = out_of_bag_mixture(frame, oob_mu, oob_sd, is_oob)
        log.info(
            "Deep ensemble: {} members fitted on {} training points",
            len(self.members),
            len(rows),
        )

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Mixture summary (see :func:`mixture`) for the rows of a feature frame."""
        if not self.members:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        outputs = [member.predict_frame(frame) for member in self.members]
        mu = np.stack([o[0] for o in outputs])
        sd = np.stack([o[1] for o in outputs])
        self.member_outputs = {"mu": mu, "sd": sd}
        return mixture(mu, sd)

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """``pred_mb``, ``pred_sd`` (total) and its model-error and epistemic parts."""
        return self.predict_frame(table.frame.iloc[rows])

    def dataset_factors(self) -> pd.DataFrame:
        """Fitted c_d of every member (columns m00, m01, ...; NaN if not in a member's bag)."""
        return pd.DataFrame(
            {f"m{i:02d}": member.dataset_factors() for i, member in enumerate(self.members)}
        )

    def save(self, directory: Path) -> None:
        """Each member in ``mNN/``, plus ``ensemble.json``."""
        directory.mkdir(parents=True, exist_ok=True)
        for i, member in enumerate(self.members):
            member.save(directory / f"m{i:02d}")
        meta = {"params": asdict(self.params), "members": self.member_info}
        (directory / "ensemble.json").write_text(json.dumps(meta, indent=2) + "\n")
        if self.oob_predictions is not None and len(self.oob_predictions):
            self.oob_predictions.to_parquet(directory / "oob_predictions.parquet")
        if self.member_outputs is not None:  # test rows of the last predict call
            np.savez_compressed(
                directory / "member_predictions.npz",
                mu=self.member_outputs["mu"],
                sd=self.member_outputs["sd"],
            )
