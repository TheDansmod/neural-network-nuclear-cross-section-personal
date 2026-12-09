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

"""Point-wise black-box networks (BB-NN): sigma(gamma,n) = f(nucleus features, E).

Two variants share this module:

**Corrected BB-NN** (plan 3.2), ``BBNNModel``:

* output mu = ``OUTPUT_SCALE_MB`` * softplus(f(x)) in mb: positive by construction. The
  scale (100 mb, the order of a GDR cross section) keeps the initial outputs and
  gradients of order one;
* below S_n the prediction is set to exactly 0 (physics, not learned; the training data
  have no points there);
* loss: per-nucleus balanced chi^2 (:func:`balanced_chi2`), so each nucleus counts the
  same however many points it has; relative and absolute floors keep points with tiny
  quoted errors from dominating;
* full-batch AdamW (decoupled weight decay; Loshchilov & Hutter, ICLR 2019);
* early stopping on *validation nuclei* (a seeded 20 % of the training nuclei, never
  the test nuclei), restoring the best weights.

**Thesis replica** (plan 3.1, diagnostic), ``ThesisMLP``: as in the thesis code
(``origin/main:Training_Codes/train_ld_egsm.py``): linear output on the standardised
log1p(sigma), MSE, Adam, batch 32, at most 100 epochs, early stopping on the *training*
loss with patience 10. It reproduces the thesis's set-up, including its flaws, so their
effect can be measured; it is never a reported model.
"""

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from loguru import logger as log
from torch import nn

from nn_nuclear_xs.models.data import TrainingTable
from nn_nuclear_xs.models.preprocessing import FeatureScaler

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
OUTPUT_SCALE_MB = 100.0
VALIDATION_FRACTION = 0.2
ACTIVATIONS: dict[str, type[nn.Module]] = {"silu": nn.SiLU, "relu": nn.ReLU, "elu": nn.ELU}


# --------------------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------------------


def nucleus_weights(nuclei: npt.ArrayLike) -> FloatArray:
    """Weight 1/N_n for each point of nucleus n, normalised to sum to the number of nuclei.

    With these weights every nucleus contributes equally to a loss, however many points
    it has (9 to 1,400 in the data).
    """
    keys = np.asarray(nuclei)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return (1.0 / counts[inverse]).astype(np.float64)


def balanced_chi2(  # noqa: PLR0913 - keyword-only floors
    mu: torch.Tensor,
    y: torch.Tensor,
    dy: torch.Tensor,
    weight: torch.Tensor,
    *,
    rel_floor: float,
    abs_floor_mb: float,
) -> torch.Tensor:
    """Sum_n (1/N_n) Sum_i (mu_i - y_i)^2 / (dy_i^2 + (r y_i)^2 + s0^2), divided by #nuclei.

    ``weight`` is :func:`nucleus_weights`; the result is the mean over nuclei of each
    nucleus's mean squared normalised residual.
    """
    variance = dy**2 + (rel_floor * y) ** 2 + abs_floor_mb**2
    return torch.sum(weight * (mu - y) ** 2 / variance) / torch.sum(weight)


# --------------------------------------------------------------------------------------
# networks
# --------------------------------------------------------------------------------------


def make_mlp(
    n_inputs: int,
    hidden: list[int],
    activation: str | list[str],
    dropout: float | list[float],
    n_outputs: int = 1,
) -> nn.Sequential:
    """Fully connected network: [Linear -> activation -> Dropout] x len(hidden) -> Linear.

    ``activation`` and ``dropout`` are one value for every layer or a list with one per
    hidden layer (the thesis tuned them per layer). ``n_outputs`` is 1 for a mean and 2
    for the heteroscedastic networks of Phase 4 (mean and model-error scale).
    """
    acts = activation if isinstance(activation, list) else [activation] * len(hidden)
    drops = dropout if isinstance(dropout, list) else [dropout] * len(hidden)
    if not len(acts) == len(drops) == len(hidden):
        msg = "one activation and one dropout rate per hidden layer"
        raise ValueError(msg)
    layers: list[nn.Module] = []
    width = n_inputs
    for units, act, rate in zip(hidden, acts, drops, strict=True):
        layers += [nn.Linear(width, units), ACTIVATIONS[act]()]
        if rate > 0:
            layers.append(nn.Dropout(rate))
        width = units
    layers.append(nn.Linear(width, n_outputs))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class BBNNParams:
    """Hyper-parameters of the corrected BB-NN (defaults: a sensible middle of the space)."""

    hidden: list[int] = field(default_factory=lambda: [128, 128, 64])
    activation: str = "silu"
    dropout: float = 0.05
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    rel_floor: float = 0.05
    abs_floor_mb: float = 1.0
    max_epochs: int = 2000
    patience: int = 100
    loss: str = "chi2"  # "chi2" (balanced chi^2) or "log_mse" (ablation: MSE of ln(sigma+1mb))
    seed: int = 0
    # "cpu", "cuda" or "auto". These networks are small (~1e4-1e5 parameters, ~1e4 points,
    # full batch), so a GPU is *expected* to gain little per fit (kernel-launch overhead
    # dominates), while parallel CPU processes over folds/trials use the machine well.
    # NOT measured: installing CUDA PyTorch timed out on 2026-12-08 (README "GPU" says
    # how to try). CUDA results are not bit-identical to CPU ones.
    device: str = "cpu"

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "BBNNParams":
        """Build from a config's ``[model.params]`` (unknown keys are an error)."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(params) - known - {"drop_groups", "n_trials", "inner_k"})
        if unknown:
            msg = f"unknown BB-NN parameter(s): {unknown}"
            raise ValueError(msg)
        return cls(**{k: v for k, v in params.items() if k in known})


def resolve_device(device: str) -> torch.device:
    """``"auto"`` -> CUDA if available, else CPU; ``"cuda"`` without CUDA is an error."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        msg = (
            "device = 'cuda' but this PyTorch has no CUDA support (the project installs the "
            "CPU wheels); see README 'GPU' to switch"
        )
        raise RuntimeError(msg)
    return torch.device(device)


def split_validation_nuclei(
    nuclei: npt.ArrayLike, rows: IntArray, seed: int
) -> tuple[IntArray, IntArray]:
    """Split ``rows`` into (fit, validation) by whole nuclei: ~20 % of the nuclei validate."""
    keys = np.asarray(nuclei)[rows]
    unique = np.array(sorted(set(keys)))
    rng = np.random.default_rng(seed)
    n_val = max(1, round(VALIDATION_FRACTION * len(unique)))
    val_nuclei = set(rng.choice(unique, size=n_val, replace=False))
    is_val = np.isin(keys, list(val_nuclei))
    return rows[~is_val], rows[is_val]


@dataclass
class TrainingHistory:
    """Per-epoch losses; ``best_epoch`` is where the *validation* loss was lowest."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = -1


class BBNNModel:
    """The corrected point-wise BB-NN (implements models.training.Model)."""

    def __init__(self, params: BBNNParams, columns: tuple[str, ...]) -> None:
        """Remember the hyper-parameters and the feature columns."""
        self.params = params
        self.columns = columns
        self.scaler = FeatureScaler(columns=columns)
        self.network: nn.Sequential | None = None
        self.history = TrainingHistory()

    def _tensors(self, table: TrainingTable, rows: IntArray) -> tuple[torch.Tensor, ...]:
        frame = table.frame.iloc[rows]
        device = resolve_device(self.params.device)
        x = torch.tensor(self.scaler.transform(frame), dtype=torch.float32, device=device)
        y = torch.tensor(frame["sigma_norm_mb"].to_numpy(), dtype=torch.float32, device=device)
        dy = torch.tensor(frame["dy"].to_numpy(), dtype=torch.float32, device=device)
        w = torch.tensor(nucleus_weights(frame["nucleus"]), dtype=torch.float32, device=device)
        return x, y, dy, w

    def _loss(
        self, mu: torch.Tensor, y: torch.Tensor, dy: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        p = self.params
        if p.loss == "log_mse":
            # ablation: thesis-like MSE of ln(sigma + 1 mb), nucleus-balanced
            diff = torch.log(mu + 1.0) - torch.log(torch.clamp(y, min=0.0) + 1.0)
            return torch.sum(w * diff**2) / torch.sum(w)
        return balanced_chi2(mu, y, dy, w, rel_floor=p.rel_floor, abs_floor_mb=p.abs_floor_mb)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        assert self.network is not None  # noqa: S101 - internal invariant
        return OUTPUT_SCALE_MB * nn.functional.softplus(self.network(x).squeeze(-1))

    def fit(
        self, table: TrainingTable, rows: IntArray, validation_rows: IntArray | None = None
    ) -> None:
        """Train on ``rows``; early-stop on ``validation_rows`` (default: 20 % of the nuclei).

        The scaler is fitted on the fitting rows only (not the validation rows).
        """
        p = self.params
        if validation_rows is None:
            rows, validation_rows = split_validation_nuclei(table.frame["nucleus"], rows, p.seed)
        torch.manual_seed(p.seed)
        self.scaler = FeatureScaler(columns=self.columns).fit(table.frame.iloc[rows])
        x, y, dy, w = self._tensors(table, rows)
        xv, yv, dyv, wv = self._tensors(table, validation_rows)
        self.network = make_mlp(x.shape[1], list(p.hidden), p.activation, p.dropout).to(x.device)
        optimiser = torch.optim.AdamW(
            self.network.parameters(), lr=p.learning_rate, weight_decay=p.weight_decay
        )
        best_state, best_loss, since_best = None, np.inf, 0
        self.history = TrainingHistory()
        for epoch in range(p.max_epochs):
            self.network.train()
            optimiser.zero_grad()
            loss = self._loss(self._forward(x), y, dy, w)
            loss.backward()
            optimiser.step()
            self.network.eval()
            with torch.no_grad():
                val = float(self._loss(self._forward(xv), yv, dyv, wv))
            self.history.train_loss.append(loss.item())
            self.history.val_loss.append(val)
            if val < best_loss:
                best_loss, since_best = val, 0
                self.history.best_epoch = epoch
                best_state = copy.deepcopy(self.network.state_dict())
            else:
                since_best += 1
                if since_best >= p.patience:
                    break
            if epoch % 200 == 0:
                log.trace("epoch {}: train {:.4g}, validation {:.4g}", epoch, loss.item(), val)
        if best_state is not None:
            self.network.load_state_dict(best_state)
        log.debug(
            "BB-NN fitted on {} points ({} nuclei), validated on {} nuclei: best epoch {} of {}, "
            "validation loss {:.4g}",
            len(rows),
            table.frame["nucleus"].iloc[rows].nunique(),
            table.frame["nucleus"].iloc[validation_rows].nunique(),
            self.history.best_epoch,
            len(self.history.val_loss),
            best_loss,
        )

    def predict_frame(self, frame: pd.DataFrame) -> FloatArray:
        """Predictions (mb) for the rows of a feature frame; exactly 0 below S_n."""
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
            mu = self._forward(x).cpu().numpy().astype(np.float64)
        below = frame["energy_mev"].to_numpy() < frame["target_s_n"].to_numpy()
        return np.where(below, 0.0, mu)

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Predictions for ``rows`` of the table."""
        return pd.DataFrame({"pred_mb": self.predict_frame(table.frame.iloc[rows])})

    def save(self, directory: Path) -> None:
        """Weights, scaler statistics, hyper-parameters and the training history."""
        directory.mkdir(parents=True, exist_ok=True)
        if self.network is not None:
            torch.save(
                {k: v.cpu() for k, v in self.network.state_dict().items()},
                directory / "weights.pt",
            )
        meta = {
            "params": asdict(self.params),
            "columns": list(self.columns),
            "scaler_mean": self.scaler.mean_.tolist() if self.network is not None else None,
            "scaler_scale": self.scaler.scale_.tolist() if self.network is not None else None,
            "best_epoch": self.history.best_epoch,
            "n_epochs": len(self.history.val_loss),
        }
        (directory / "model.json").write_text(json.dumps(meta, indent=2) + "\n")


# --------------------------------------------------------------------------------------
# thesis replica (diagnostic)
# --------------------------------------------------------------------------------------

THESIS_BATCH = 32
THESIS_EPOCHS = 100
THESIS_PATIENCE = 10


@dataclass(frozen=True)
class ThesisParams:
    """One configuration of the thesis's Keras search space (per-layer choices)."""

    hidden: list[int] = field(default_factory=lambda: [128, 128])
    activation: list[str] = field(default_factory=lambda: ["relu", "relu"])
    dropout: list[float] = field(default_factory=lambda: [0.0, 0.0])
    learning_rate: float = 1e-3
    seed: int = 0


class ThesisMLP:
    """Thesis set-up: linear output on standardised log1p(sigma), MSE, ES on training loss."""

    def __init__(self, params: ThesisParams, columns: tuple[str, ...]) -> None:
        """Remember the configuration."""
        self.params = params
        self.columns = columns
        self.scaler = FeatureScaler(columns=columns, log1p_columns=())
        self.network: nn.Sequential | None = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.final_train_loss = np.nan

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Train as the thesis did (all of ``rows`` used for fitting and stopping)."""
        p = self.params
        torch.manual_seed(p.seed)
        frame = table.frame.iloc[rows]
        self.scaler.fit(frame)
        x = torch.tensor(self.scaler.transform(frame), dtype=torch.float32)
        target = np.log1p(np.clip(frame["sigma_norm_mb"].to_numpy(), 0.0, None))
        self.y_mean, self.y_std = float(target.mean()), float(target.std()) or 1.0
        y = torch.tensor((target - self.y_mean) / self.y_std, dtype=torch.float32)
        self.network = make_mlp(x.shape[1], list(p.hidden), p.activation, p.dropout)
        optimiser = torch.optim.Adam(self.network.parameters(), lr=p.learning_rate)
        generator = torch.Generator().manual_seed(p.seed)
        best, since, best_state = np.inf, 0, None
        for _ in range(THESIS_EPOCHS):
            self.network.train()
            total = 0.0
            for batch in torch.randperm(len(x), generator=generator).split(THESIS_BATCH):
                optimiser.zero_grad()
                loss = nn.functional.mse_loss(self.network(x[batch]).squeeze(-1), y[batch])
                loss.backward()
                optimiser.step()
                total += loss.item() * len(batch)
            epoch_loss = total / len(x)
            # the thesis monitored the *training* loss (EarlyStopping(monitor="loss"))
            if epoch_loss < best:
                best, since, best_state = epoch_loss, 0, copy.deepcopy(self.network.state_dict())
            else:
                since += 1
                if since >= THESIS_PATIENCE:
                    break
        if best_state is not None:
            self.network.load_state_dict(best_state)
        self.final_train_loss = best
        log.debug("Thesis MLP: training loss {:.4g} on {} points", best, len(rows))

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Return expm1 of the de-standardised output (unbounded: can be negative)."""
        if self.network is None:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        x = torch.tensor(self.scaler.transform(table.frame.iloc[rows]), dtype=torch.float32)
        self.network.eval()
        with torch.no_grad():
            out = self.network(x).squeeze(-1).numpy().astype(np.float64)
        return pd.DataFrame({"pred_mb": np.expm1(out * self.y_std + self.y_mean)})

    def save(self, directory: Path) -> None:
        """Hyper-parameters and weights."""
        directory.mkdir(parents=True, exist_ok=True)
        if self.network is not None:
            torch.save(self.network.state_dict(), directory / "weights.pt")
        (directory / "model.json").write_text(
            json.dumps({"params": asdict(self.params), "train_loss": self.final_train_loss}) + "\n"
        )
