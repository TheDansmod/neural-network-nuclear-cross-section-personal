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

"""Phase 5.1: error correction on top of a base prediction ("residual" or "delta" learning).

**Model** (plan 5.1). For a base prediction b(x) of sigma(gamma,n),

    mu(x) = b(x) * exp(g(x)),   g -> 0 as the prior,

with g a small network on a deliberately reduced feature set (``FEATURE_SETS["residual"]``:
E - S_n, E - S_2n, E, A, Z, beta2, the SMLO-systematics GDR parameters and the point-wise
level densities). Everything else is the Phase 4 machinery unchanged: a second output s(x)
for the model error, the per-data-set normalisation factors c_d with the same prior widths,
nucleus-balanced weights, a deep ensemble over bootstrap resamples of the nuclei, out-of-bag
predictions for recalibration. So the residual model is directly comparable with the
Phase 4 ensemble, and its uncertainty is calibrated the same way.

**Prior g -> 0.** (1) An explicit penalty ``residual_penalty`` x (nucleus-balanced mean of
g^2 over the training points), i.e. a Gaussian prior on the correction at the data; (2)
weight decay; (3) optionally a noise-contrastive prior (Hafner et al., UAI 2019): the same
penalty, weight ``ncp_weight``, at training inputs perturbed by Gaussian noise of sd
``ncp_noise`` in standardised feature space, which pulls g to 0 *away* from the data so that
a nucleus far from the training set falls back to the base. g is soft-clipped to
|g| < ``max_log_correction`` (a factor e^4 ~ 55) for numerical safety.

**Bases** (``params.base``):

* ``talys:<variant>``: TALYS-2.2 sigma(gamma,n) of a data-independent variant (``global``,
  ``global_ldN``, ``global_egsm`` ...; the leaky ``default``/``ldN`` variants are refused),
  log-linearly interpolated onto the data energies (models.talys_baseline). This is the
  plan's primary model: positivity and the S_n threshold come from TALYS.
* ``analytic:<variant>``: sigma_abs(SMLO systematics) x P_n (models.talys_baseline).
* ``stacked:<config.toml>``: any model of the project (e.g. ``configs/gbt_core.toml``),
  **cross-fitted**: the base on the training rows comes from ``stack_k`` inner nucleus
  folds (each inner model never saw the nuclei it predicts), the base on the held-out rows
  from the model refitted on all training rows. Without cross-fitting a flexible base
  reproduces its own training data and the correction would learn nothing (stacked
  generalisation, Wolpert, Neural Networks 5, 241 (1992); Breiman, Mach. Learn. 24, 49
  (1996)).
* ``predictions:<file.parquet>``: predictions of an earlier run, e.g. the Phase 4 deep
  ensemble, exported by ``nnxs export-base`` (:func:`export_base_predictions`): the held-out
  predictions of the same seed, scheme and outer fold for the test rows, and that fold's
  *out-of-bag* predictions for the training rows (the same honesty as cross-fitting, at no
  cost; training rows never out of bag, ~1 %, are dropped). Approximation, recorded: the
  out-of-bag mixture has ~M/e members, so the training base is noisier than the test base.

Points where the base is below ``base_floor_mb`` above S_n (e.g. TALYS = 0 at its first
node above threshold) use the floor, so g can still act; below S_n the prediction is 0.
The predictions carry ``base_mb`` so the correction ln(mu/b) can be analysed.
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from loguru import logger as log
from torch import nn

from nn_nuclear_xs.models.data import FEATURE_SETS, TrainingTable
from nn_nuclear_xs.models.uq import (
    MODEL_SD_SCALE_MB,
    DeepEnsemble,
    HeteroscedasticBBNN,
    UQParams,
    _Tensors,
)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BASE_COLUMN = "base_mb"
KEY_COLUMNS = ("dataset_id", "row")  # identifies a data point across runs


# --------------------------------------------------------------------------------------
# parameters and the correcting network
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualParams(UQParams):
    """Phase 4 ensemble parameters plus the correction's prior and the base."""

    base: str = "talys:global"
    residual_penalty: float = 1.0
    ncp_weight: float = 0.0
    ncp_noise: float = 1.0
    max_log_correction: float = 4.0
    base_floor_mb: float = 0.1
    stack_k: int = 5

    def __post_init__(self) -> None:
        """Validate the inherited and the residual parameters."""
        super().__post_init__()
        if min(self.residual_penalty, self.ncp_weight) < 0:
            msg = "residual_penalty and ncp_weight must be >= 0"
            raise ValueError(msg)
        if min(self.ncp_noise, self.max_log_correction, self.base_floor_mb) <= 0:
            msg = "ncp_noise, max_log_correction and base_floor_mb must be > 0"
            raise ValueError(msg)
        if self.stack_k < 2:  # noqa: PLR2004 - cross-fitting needs two folds
            msg = f"stack_k must be >= 2, got {self.stack_k}"
            raise ValueError(msg)
        kind = self.base.split(":", 1)[0]
        if kind not in BASE_KINDS or ":" not in self.base:
            msg = f"base must be '<kind>:<argument>' with kind in {sorted(BASE_KINDS)}"
            raise ValueError(msg)

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "ResidualParams":
        """Build from a config's ``[model.params]`` (unknown keys are an error)."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(params) - known)
        if unknown:
            msg = f"unknown residual parameter(s): {unknown}"
            raise ValueError(msg)
        return cls(**params)


class ResidualMember(HeteroscedasticBBNN):
    """A heteroscedastic network whose mean is ``base * exp(g)`` (one ensemble member)."""

    params: ResidualParams

    def __init__(self, params: UQParams, columns: tuple[str, ...]) -> None:
        """As the parent; ``params`` must be :class:`ResidualParams`."""
        if not isinstance(params, ResidualParams):
            msg = "ResidualMember needs ResidualParams"
            raise TypeError(msg)
        super().__init__(params, columns)
        self._last_g: torch.Tensor | None = None

    def _aux_tensor(self, frame: pd.DataFrame) -> torch.Tensor:
        """Return the base prediction (mb), floored above S_n, 0 below."""
        base = frame[BASE_COLUMN].to_numpy(dtype=np.float64)
        above = frame["energy_mev"].to_numpy() >= frame["target_s_n"].to_numpy()
        floored = np.where(above, np.fmax(base, self.params.base_floor_mb), 0.0)
        return torch.tensor(floored, dtype=torch.float32)

    def correction(self, h: torch.Tensor) -> torch.Tensor:
        """G = soft clip of the first network output to |g| < max_log_correction."""
        bound = self.params.max_log_correction
        return bound * torch.tanh(h / bound)

    def _outputs(
        self, x: torch.Tensor, aux: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.network is not None  # noqa: S101 - internal invariant
        if aux is None:
            msg = "the residual model needs the base prediction"
            raise ValueError(msg)
        h = self.network(x)
        g = self.correction(h[:, 0])
        self._last_g = g
        sd = MODEL_SD_SCALE_MB * nn.functional.softplus(h[:, 1])
        return aux.to(x.device) * torch.exp(g), sd

    def _penalty(self, data: _Tensors) -> torch.Tensor | float:
        """Lambda x balanced mean g^2 at the data, plus the noise-contrastive term."""
        p = self.params
        total: torch.Tensor | float = 0.0
        if p.residual_penalty > 0 and self._last_g is not None:
            total = p.residual_penalty * torch.sum(data.w * self._last_g**2) / torch.sum(data.w)
        if p.ncp_weight > 0:
            assert self.network is not None  # noqa: S101 - internal invariant
            noisy = data.x + p.ncp_noise * torch.randn_like(data.x)
            g_far = self.correction(self.network(noisy)[:, 0])
            total = total + p.ncp_weight * torch.sum(data.w * g_far**2) / torch.sum(data.w)
        return total

    def log_correction(self, frame: pd.DataFrame) -> FloatArray:
        """g(x) for the rows of a feature frame (no base needed)."""
        if self.network is None:
            msg = "log_correction called before fit"
            raise RuntimeError(msg)
        x = torch.tensor(self.scaler.transform(frame), dtype=torch.float32)
        self.network.eval()
        with torch.no_grad():
            return self.correction(self.network(x)[:, 0]).numpy().astype(np.float64)


class ResidualEnsemble(DeepEnsemble):
    """Deep ensemble of :class:`ResidualMember` networks (needs ``base_mb`` in the frame)."""

    member_class = ResidualMember


# --------------------------------------------------------------------------------------
# bases
# --------------------------------------------------------------------------------------


class PhysicsBase:
    """A TALYS or analytic baseline: the same function on training and held-out rows."""

    def __init__(self, kind: str, variant: str, talys_xs_path: Path | None = None) -> None:
        """``kind`` is ``talys`` or ``analytic``; leaky TALYS variants are refused."""
        from nn_nuclear_xs.models.talys_baseline import (  # noqa: PLC0415
            LEAKY_VARIANTS,
            AnalyticBaseline,
            TalysBaseline,
            load_talys_xs,
        )

        if variant in LEAKY_VARIANTS:
            msg = f"base {kind}:{variant} is leaky (psfglobal n; plan A.2-5): not allowed"
            raise ValueError(msg)
        talys_xs = load_talys_xs(path=talys_xs_path)
        self.label = f"{kind}:{variant}"
        self.model = (
            TalysBaseline(variant, talys_xs)
            if kind == "talys"
            else AnalyticBaseline(talys_xs, variant)
        )

    def training_base(self, table: TrainingTable, rows: IntArray) -> tuple[IntArray, FloatArray]:
        """(rows kept, base at those rows): every row."""
        return rows, self.model.predict(table, rows)["pred_mb"].to_numpy(dtype=np.float64)

    def test_base(self, table: TrainingTable, rows: IntArray) -> FloatArray:
        """Base at held-out rows."""
        return self.model.predict(table, rows)["pred_mb"].to_numpy(dtype=np.float64)

    def describe(self) -> dict[str, Any]:
        """Describe the base (saved with the model)."""
        return {"base": self.label}


class StackedBase:
    """A project model cross-fitted on inner nucleus folds (see the module doc)."""

    def __init__(self, config_path: Path, k: int, seed: int) -> None:
        """Load the base configuration; ``seed`` replaces its seed."""
        from nn_nuclear_xs.models.run_record import load_run_config  # noqa: PLC0415

        self.config = replace(load_run_config(config_path), seed=seed)
        self.path = config_path
        self.k, self.seed = k, seed
        self.full_model: Any = None
        self.inner_iterations: list[dict[str, Any]] = []

    def _view(self, table: TrainingTable) -> TrainingTable:
        """Return the same rows with the base configuration's feature set."""
        return TrainingTable(
            table.frame, FEATURE_SETS[self.config.data.feature_set], table.point_filter
        )

    def _new_model(self, table: TrainingTable) -> Any:  # noqa: ANN401 - any Model
        from nn_nuclear_xs.models.training import make_model  # noqa: PLC0415

        return make_model(self.config, table)

    def training_base(self, table: TrainingTable, rows: IntArray) -> tuple[IntArray, FloatArray]:
        """Out-of-fold base on the training rows (``k`` inner nucleus folds)."""
        from nn_nuclear_xs.models.splits import Fold, inner_folds  # noqa: PLC0415

        view = self._view(table)
        outer = Fold("outer", rows, np.zeros(0, dtype=np.int64), ())
        base = pd.Series(np.nan, index=rows)
        for fold in inner_folds(table.frame, outer, k=self.k, seed=self.seed):
            model = self._new_model(view)
            model.fit(view, fold.train)
            base.loc[fold.test] = model.predict(view, fold.test)["pred_mb"].to_numpy()
            log.debug("Stacked base {}: {} cross-fitted", self.path.name, fold.name)
        if base.isna().any():
            msg = "cross-fitting left training rows without a base prediction"
            raise RuntimeError(msg)
        self.full_model = self._new_model(view)
        self.full_model.fit(view, rows)
        return rows, base.to_numpy(dtype=np.float64)

    def test_base(self, table: TrainingTable, rows: IntArray) -> FloatArray:
        """Base at held-out rows from the model refitted on all training rows."""
        if self.full_model is None:
            msg = "test_base called before training_base"
            raise RuntimeError(msg)
        pred = self.full_model.predict(self._view(table), rows)["pred_mb"]
        return pred.to_numpy(dtype=np.float64)

    def describe(self) -> dict[str, Any]:
        """Describe the base."""
        return {"base": f"stacked:{self.path}", "stack_k": self.k, "seed": self.seed}


class PredictionsBase:
    """Held-out and out-of-bag predictions of an earlier run (``nnxs export-base``)."""

    def __init__(self, path: Path, seed: int) -> None:
        """Load the exported predictions of run seed ``seed``."""
        frame = pd.read_parquet(path)
        self.frame = frame[frame["seed"] == seed]
        if self.frame.empty:
            msg = f"{path}: no base predictions for seed {seed}"
            raise KeyError(msg)
        self.path, self.seed = path, seed
        self.fold: tuple[str, str] | None = None

    def _match_fold(self, test_nuclei: set[str]) -> tuple[str, str]:
        """(scheme, fold) whose held-out nuclei are exactly ``test_nuclei``."""
        tests = self.frame[self.frame["kind"] == "test"]
        for (scheme, fold), grp in tests.groupby(["scheme", "fold"]):
            if set(grp["nucleus"]) == test_nuclei:
                return str(scheme), str(fold)
        msg = f"{self.path}: no fold of seed {self.seed} holds out these nuclei"
        raise KeyError(msg)

    def _lookup(self, table: TrainingTable, rows: IntArray, kind: str) -> pd.Series:
        assert self.fold is not None  # noqa: S101 - set by training_base
        sel = self.frame[
            (self.frame["scheme"] == self.fold[0])
            & (self.frame["fold"] == self.fold[1])
            & (self.frame["kind"] == kind)
        ]
        keys = pd.MultiIndex.from_frame(table.frame.iloc[rows][list(KEY_COLUMNS)])
        return sel.set_index(list(KEY_COLUMNS))["pred_mb"].reindex(keys)

    def training_base(self, table: TrainingTable, rows: IntArray) -> tuple[IntArray, FloatArray]:
        """Out-of-bag base of the matching fold; rows never out of bag are dropped."""
        held_out = set(table.frame["nucleus"]) - set(table.frame["nucleus"].iloc[rows])
        self.fold = self._match_fold(held_out)
        values = self._lookup(table, rows, "oob").to_numpy(dtype=np.float64)
        keep = np.isfinite(values)
        log.info(
            "Base {} ({}, {}): {} of {} training points have an out-of-bag prediction",
            self.path.name,
            *self.fold,
            int(keep.sum()),
            len(rows),
        )
        return rows[keep], values[keep]

    def test_base(self, table: TrainingTable, rows: IntArray) -> FloatArray:
        """Held-out predictions of the matching fold (all must exist)."""
        values = self._lookup(table, rows, "test").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)):
            msg = f"{self.path}: held-out rows without a base prediction"
            raise KeyError(msg)
        return values

    def describe(self) -> dict[str, Any]:
        """Describe the base."""
        return {"base": f"predictions:{self.path}", "seed": self.seed, "fold": self.fold}


BASE_KINDS = frozenset({"talys", "analytic", "stacked", "predictions"})


def make_base(
    spec: str, seed: int, stack_k: int = 5
) -> PhysicsBase | StackedBase | PredictionsBase:
    """Instantiate a base from ``<kind>:<argument>`` (see the module doc)."""
    kind, argument = spec.split(":", 1)
    if kind in {"talys", "analytic"}:
        return PhysicsBase(kind, argument)
    if kind == "stacked":
        return StackedBase(Path(argument), stack_k, seed)
    if kind == "predictions":
        return PredictionsBase(Path(argument), seed)
    msg = f"unknown base kind {kind!r}"
    raise KeyError(msg)


# --------------------------------------------------------------------------------------
# the model (training.Model protocol)
# --------------------------------------------------------------------------------------


class ResidualModel:
    """Base prediction x exp(ensemble correction), with Phase 4 uncertainties."""

    def __init__(self, params: ResidualParams, columns: tuple[str, ...]) -> None:
        """Remember the parameters; the base is created per fit (it may be cross-fitted)."""
        self.params = params
        self.columns = columns
        self.base = make_base(params.base, params.seed, params.stack_k)
        self.ensemble = ResidualEnsemble(params, columns)

    @staticmethod
    def _with_base(table: TrainingTable, rows: IntArray, base: FloatArray) -> TrainingTable:
        frame = table.frame.copy()
        frame[BASE_COLUMN] = np.nan
        frame.iloc[rows, frame.columns.get_loc(BASE_COLUMN)] = base
        return TrainingTable(frame, table.feature_set, table.point_filter)

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Fit the base on the training rows (honest for flexible bases), then the ensemble."""
        kept, base = self.base.training_base(table, rows)
        self.ensemble.fit(self._with_base(table, kept, base), kept)

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Mixture of the corrected predictions plus ``base_mb``."""
        base = self.base.test_base(table, rows)
        frame = table.frame.iloc[rows].copy()
        frame[BASE_COLUMN] = base
        out = self.ensemble.predict_frame(frame)
        below = frame["energy_mev"].to_numpy() < frame["target_s_n"].to_numpy()
        out[BASE_COLUMN] = np.where(below, 0.0, base)
        return out

    def save(self, directory: Path) -> None:
        """Save the ensemble (members, OOB predictions) and the base description."""
        self.ensemble.save(directory)
        meta = {"params": asdict(self.params), **self.base.describe()}
        (directory / "residual.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


# --------------------------------------------------------------------------------------
# exporting an earlier run's predictions as a base
# --------------------------------------------------------------------------------------


def export_base_predictions(runs: dict[tuple[str, int], Path], out: Path) -> pd.DataFrame:
    """Write the held-out and out-of-bag predictions of runs as one base file.

    ``runs`` maps (scheme, seed) to a run directory with ``predictions.parquet`` and
    ``model/<fold>/oob_predictions.parquet`` (the Phase 4 ensemble). Columns: scheme, seed,
    fold, kind (``test``/``oob``), nucleus, dataset_id, row, pred_mb.
    """
    cols = ["nucleus", *KEY_COLUMNS, "pred_mb"]
    parts = []
    for (scheme, seed), run_dir in sorted(runs.items()):
        pred = pd.read_parquet(run_dir / "predictions.parquet", columns=[*cols, "fold"])
        parts.append(pred.assign(kind="test", scheme=scheme, seed=seed))
        for fold_dir in sorted((run_dir / "model").iterdir()):
            path = fold_dir / "oob_predictions.parquet"
            if path.is_file():
                oob = pd.read_parquet(path, columns=cols)
                parts.append(oob.assign(kind="oob", scheme=scheme, seed=seed, fold=fold_dir.name))
    if not parts:
        msg = "no runs to export"
        raise ValueError(msg)
    frame = pd.concat(parts, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    log.info("Base predictions of {} runs ({} rows) written to {}", len(runs), len(frame), out)
    return frame
