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

"""Phase 4 "exact Bayes" reference: NUTS on a small heteroscedastic network (plan 4.1, T4.4).

**Model.** The same likelihood as the ensemble members (``models.uq``): for point i of data
set d, ``y_i ~ N(c_d mu(x_i), dy_stat,i^2 + s(x_i)^2 + s0^2)``, ``log c_d ~ N(0, tau_d^2)``,
mu = 100 mb softplus, s = 10 mb softplus, on a network of at most 2 x 32 units (plan
4.1). Here the c_d are *sampled* (marginalised), not profiled.

* **Priors** (a *choice*, recorded in ``docs/references.md``): weights
  ``N(0, prior_scale^2 / fan_in)`` and biases ``N(0, prior_scale^2)`` (the fan-in scaling
  of Neal, *Bayesian Learning for Neural Networks*, 1996), ``prior_scale = 1``.
* **Likelihood weights** 1/N_n per nucleus, as in every other Phase 4 model (plan §B: the
  data constrain ~100 nuclei, not ~10^4 independent points). This is a tempered
  ("power") likelihood, not the textbook one; the choice is the same for all methods
  so the comparison is like for like.

**Sampler.** Pyro's NUTS (Hoffman & Gelman, JMLR 15, 1593 (2014)) on the flattened
parameter vector through ``potential_fn``, with step-size and diagonal mass-matrix
adaptation during warm-up. ``max_tree_depth = 8`` (at most 255 leapfrog steps per
iteration) bounds the cost: one potential + gradient takes ~10 ms on one core for ~11,000
training points, so a full depth of 10 would cost up to 10 s per iteration. The depth limit
affects efficiency (and therefore ESS), not the validity of accepted draws. Each chain
starts from its own short MAP optimisation (different seeds), so the chains begin
dispersed, as R-hat requires.

**Diagnostics** (T4.4; Vehtari et al., Bayesian Analysis 16, 667 (2021), §2): rank-normalised
split R-hat < 1.01, bulk and tail ESS > 400 with >= 4 chains, and no divergent
transitions; otherwise the run is **rejected** (recorded in ``nuts.json``, and the report
excludes it). Computed with ``arviz-stats`` (its ``rhat`` default is the rank-normalised
split R-hat; Pyro's own summary reports the classic split Gelman-Rubin statistic, which is
not the quantity the threshold refers to). They are evaluated in *function space* - on the
predicted mu at up to ``n_probe`` held-out points - and on the identifiable log c_d, not on
raw weights: permutation and sign symmetries make weight-space R-hat fail for networks even
when the predictive distribution has converged.
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyro
import torch
from arviz_stats.base import array_stats
from loguru import logger as log
from pyro.infer import MCMC, NUTS
from torch import nn

from nn_nuclear_xs.models.data import TARGET_COLUMN, TrainingTable
from nn_nuclear_xs.models.nn import ACTIVATIONS, OUTPUT_SCALE_MB, nucleus_weights
from nn_nuclear_xs.models.preprocessing import FeatureScaler
from nn_nuclear_xs.models.uq import MODEL_SD_SCALE_MB, MeasurementModel, mixture

IntArray = npt.NDArray[np.int64]
Potential = Callable[[dict[str, torch.Tensor]], torch.Tensor]
FloatArray = npt.NDArray[np.float64]
MAX_WIDTH, MAX_LAYERS = 32, 2  # plan 4.1: NUTS on <= 2 x 32 units
RHAT_MAX, ESS_MIN, MIN_CHAINS = 1.01, 400.0, 4  # Vehtari et al. (2021), section 2
TAIL_PROB = (0.05, 0.95)  # tail-ESS quantiles (Vehtari et al. 2021)


@dataclass(frozen=True)
class NUTSParams:
    """Network, prior, likelihood and sampler settings of the NUTS reference."""

    hidden: list[int] = field(default_factory=lambda: [32, 32])
    activation: str = "silu"
    prior_scale: float = 1.0
    abs_floor_mb: float = 0.5
    random_effect: bool = True
    tau_reference: float = 0.05
    tau_unnormalised: float = 0.15
    num_chains: int = 4
    warmup: int = 700
    samples: int = 700
    max_tree_depth: int = 8
    init_steps: int = 2000
    init_learning_rate: float = 1e-2
    n_probe: int = 200
    keep_draws: int = 400
    seed: int = 1

    def __post_init__(self) -> None:
        """Reject networks larger than the plan's 2 x 32 and unusable sampler settings."""
        if len(self.hidden) > MAX_LAYERS or max(self.hidden) > MAX_WIDTH:
            msg = f"NUTS network must be <= {MAX_LAYERS} x {MAX_WIDTH} units (plan 4.1)"
            raise ValueError(msg)
        if self.num_chains < 2 or self.samples < 1 or self.warmup < 1:  # noqa: PLR2004
            msg = "NUTS needs >= 2 chains (R-hat) and >= 1 warm-up and sampling step"
            raise ValueError(msg)

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "NUTSParams":
        """Build from a config's ``[model.params]`` (unknown keys are an error)."""
        unknown = sorted(set(params) - set(cls.__dataclass_fields__) - {"drop_groups"})
        if unknown:
            msg = f"unknown NUTS parameter(s): {unknown}"
            raise ValueError(msg)
        return cls(**{k: v for k, v in params.items() if k in cls.__dataclass_fields__})


def diagnostics(draws: FloatArray, divergences: int) -> dict[str, float | int | bool]:
    """Rank-normalised R-hat, bulk/tail ESS over the K quantities of (chains, draws, K).

    Returns the worst values over the quantities and whether the run is accepted.
    """
    n_chains = draws.shape[0]
    rhat = np.atleast_1d(array_stats.rhat(draws, chain_axis=0, draw_axis=1, method="rank"))
    bulk = np.atleast_1d(array_stats.ess(draws, chain_axis=0, draw_axis=1, method="bulk"))
    tail = np.atleast_1d(
        array_stats.ess(draws, chain_axis=0, draw_axis=1, method="tail", prob=TAIL_PROB)
    )
    worst = {
        "max_rhat": float(np.nanmax(rhat)),
        "min_ess_bulk": float(np.nanmin(bulk)),
        "min_ess_tail": float(np.nanmin(tail)),
        "divergences": int(divergences),
        "n_chains": int(n_chains),
    }
    worst["accepted"] = bool(
        n_chains >= MIN_CHAINS
        and worst["max_rhat"] < RHAT_MAX
        and worst["min_ess_bulk"] > ESS_MIN
        and worst["min_ess_tail"] > ESS_MIN
        and divergences == 0
    )
    return worst


class _Network:
    """Flat-parameter MLP: unpacks a vector into layers (so NUTS sees one tensor)."""

    def __init__(self, n_inputs: int, hidden: list[int], activation: str) -> None:
        widths = [n_inputs, *hidden, 2]
        self.shapes: list[tuple[int, ...]] = []
        for w_in, w_out in pairwise(widths):
            self.shapes += [(w_in, w_out), (w_out,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.n_params = sum(self.sizes)
        self.act = ACTIVATIONS[activation]()

    def prior_sd(self, scale: float) -> torch.Tensor:
        """Per-parameter prior sd: scale / sqrt(fan_in) for weights, scale for biases."""
        parts = [
            torch.full((size,), scale / np.sqrt(shape[0]) if len(shape) == 2 else scale)  # noqa: PLR2004
            for shape, size in zip(self.shapes, self.sizes, strict=True)
        ]
        return torch.cat(parts)

    def outputs(self, theta: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(mu, s) in mb for inputs x and the flat parameter vector theta."""
        parts = torch.split(theta, self.sizes)
        h = x
        n_layers = len(self.shapes) // 2
        for k in range(n_layers):
            h = h @ parts[2 * k].reshape(self.shapes[2 * k]) + parts[2 * k + 1]
            if k < n_layers - 1:
                h = self.act(h)
        mu = OUTPUT_SCALE_MB * nn.functional.softplus(h[:, 0])
        sd = MODEL_SD_SCALE_MB * nn.functional.softplus(h[:, 1])
        return mu, sd


class NUTSBNN:
    """Heteroscedastic Bayesian MLP sampled with NUTS (Model protocol); see the module doc."""

    def __init__(self, params: NUTSParams, columns: tuple[str, ...]) -> None:
        """Remember the settings; :meth:`fit` samples the posterior."""
        self.params, self.columns = params, columns
        self.measurement = MeasurementModel(
            params.random_effect,
            params.tau_reference,
            params.tau_unnormalised,
            params.abs_floor_mb,
        )
        self.scaler = FeatureScaler(columns=columns)
        self.net = _Network(len(columns), list(params.hidden), params.activation)
        self.draws: torch.Tensor | None = None  # (chains, samples, n_params + n_datasets)
        self.datasets: list[str] = []
        self.divergences = 0
        self.n_datasets = 0
        self.report: dict[str, Any] = {}

    def _potential(self, frame: pd.DataFrame) -> tuple[Potential, int]:
        """Return U(q) = -log posterior (up to a constant) and the number of data sets."""
        p = self.params
        x = torch.tensor(self.scaler.transform(frame), dtype=torch.float32)
        y = torch.tensor(frame[TARGET_COLUMN].to_numpy(), dtype=torch.float32)
        w = torch.tensor(nucleus_weights(frame["nucleus"]), dtype=torch.float32)
        noise = torch.tensor(self.measurement.noise_variance(frame), dtype=torch.float32)
        prior_sd = self.net.prior_sd(p.prior_scale)
        n_net = self.net.n_params
        if p.random_effect:
            codes_np, uniques = pd.factorize(frame["dataset_id"], sort=True)
            self.datasets = [str(u) for u in uniques]
            codes = torch.tensor(codes_np, dtype=torch.long)
            tau_pt = self.measurement.tau(frame)
            tau = torch.tensor(
                pd.Series(tau_pt).groupby(codes_np).mean().to_numpy(), dtype=torch.float32
            )
        n_ds = len(self.datasets) if p.random_effect else 0

        def potential(params: dict[str, torch.Tensor]) -> torch.Tensor:
            q = params["q"]
            theta = q[:n_net]
            mu, sd = self.net.outputs(theta, x)
            if n_ds:
                log_c = q[n_net:]
                mean = mu * torch.exp(log_c[codes])
                prior_c = 0.5 * torch.sum((log_c / tau) ** 2)
            else:
                mean, prior_c = mu, torch.zeros(())
            var = noise + sd**2
            nll = 0.5 * (torch.log(var) + (y - mean) ** 2 / var)
            return torch.sum(w * nll) + 0.5 * torch.sum((theta / prior_sd) ** 2) + prior_c

        return potential, n_ds

    def _initial(self, potential: Potential, n_total: int, chain: int) -> torch.Tensor:
        """Short MAP optimisation from a random start (one per chain, dispersed starts)."""
        p = self.params
        torch.manual_seed(p.seed * 1000 + chain)
        start = self.net.prior_sd(p.prior_scale) * torch.randn(self.net.n_params)
        q = torch.cat([start, torch.zeros(n_total - self.net.n_params)]).requires_grad_()
        optimiser = torch.optim.Adam([q], lr=p.init_learning_rate)
        for _ in range(p.init_steps):
            optimiser.zero_grad()
            loss = potential({"q": q})
            loss.backward()
            optimiser.step()
        return q.detach()

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Sample ``num_chains`` chains of the posterior given the training rows."""
        p = self.params
        frame = table.frame.iloc[rows]
        self.scaler.fit(frame)
        potential, n_ds = self._potential(frame)
        n_total = self.net.n_params + n_ds
        chains, divergences = [], 0
        for chain in range(p.num_chains):
            q0 = self._initial(potential, n_total, chain)
            pyro.set_rng_seed(p.seed * 1000 + chain)
            kernel = NUTS(
                potential_fn=potential,
                adapt_step_size=True,
                adapt_mass_matrix=True,
                full_mass=False,
                max_tree_depth=p.max_tree_depth,
            )
            mcmc = MCMC(
                kernel,
                num_samples=p.samples,
                warmup_steps=p.warmup,
                initial_params={"q": q0},
                num_chains=1,
                disable_progbar=True,
            )
            mcmc.run()
            chains.append(mcmc.get_samples()["q"].detach())
            div = mcmc.diagnostics().get("divergences", {})
            n_div = sum(len(v) for v in div.values()) if isinstance(div, dict) else 0
            divergences += n_div
            log.debug("NUTS chain {}: {} draws, {} divergences", chain, p.samples, n_div)
        self.draws = torch.stack(chains)
        self.divergences = divergences
        self.n_datasets = n_ds

    def _predict_draws(self, frame: pd.DataFrame) -> tuple[FloatArray, FloatArray]:
        """(chains, samples, n) arrays of mu and s for every draw."""
        assert self.draws is not None  # noqa: S101 - fit first
        x = torch.tensor(self.scaler.transform(frame), dtype=torch.float32)
        n_chains, n_samples, _ = self.draws.shape
        mu = np.empty((n_chains, n_samples, len(frame)))
        sd = np.empty_like(mu)
        with torch.no_grad():
            for c in range(n_chains):
                for s in range(n_samples):
                    m, v = self.net.outputs(self.draws[c, s, : self.net.n_params], x)
                    mu[c, s], sd[c, s] = m.numpy(), v.numpy()
        below = frame["energy_mev"].to_numpy() < frame["target_s_n"].to_numpy()
        mu[..., below], sd[..., below] = 0.0, 0.0
        return mu, sd

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Posterior predictive mixture; also computes the function-space diagnostics."""
        if self.draws is None:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        mu, sd = self._predict_draws(frame)
        p = self.params
        rng = np.random.default_rng(p.seed)
        probe = np.flatnonzero(mu[0, 0] > 0)
        if len(probe) > p.n_probe:
            probe = np.sort(rng.choice(probe, size=p.n_probe, replace=False))
        quantities = [mu[..., probe]]
        if self.n_datasets:
            quantities.append(self.draws[..., self.net.n_params :].numpy().astype(np.float64))
        self.report = diagnostics(np.concatenate(quantities, axis=2), self.divergences)
        self.report["n_probe"] = len(probe)
        log.info(
            "NUTS diagnostics: max R-hat {:.4f}, min ESS bulk {:.0f} / tail {:.0f}, "
            "{} divergences -> {}",
            self.report["max_rhat"],
            self.report["min_ess_bulk"],
            self.report["min_ess_tail"],
            self.report["divergences"],
            "accepted" if self.report["accepted"] else "REJECTED",
        )
        n_chains, n_samples = mu.shape[:2]
        flat_mu = mu.reshape(n_chains * n_samples, -1)
        flat_sd = sd.reshape(n_chains * n_samples, -1)
        keep = np.linspace(0, len(flat_mu) - 1, min(p.keep_draws, len(flat_mu))).astype(int)
        out = mixture(flat_mu[keep], flat_sd[keep])
        out["nuts_accepted"] = self.report["accepted"]
        return out

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Prediction columns (as the ensemble's) for ``rows`` of the table."""
        return self.predict_frame(table.frame.iloc[rows])

    def save(self, directory: Path) -> None:
        """Save ``nuts.json`` (settings, diagnostics) and the draws (``draws.pt``)."""
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "params": asdict(self.params),
            "columns": list(self.columns),
            "n_network_params": self.net.n_params,
            "datasets": self.datasets,
            "diagnostics": self.report,
        }
        (directory / "nuts.json").write_text(json.dumps(meta, indent=2) + "\n")
        if self.draws is not None:
            torch.save(self.draws, directory / "draws.pt")
