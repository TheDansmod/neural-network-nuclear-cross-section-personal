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

"""Phase 4 comparison methods: MC-dropout and the hand-written last-layer Laplace."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from nn_nuclear_xs.models.synthetic import FEATURES, SyntheticSpec, synthetic_table
from nn_nuclear_xs.models.uq import UQParams
from nn_nuclear_xs.models.uq_compare import (
    PRIOR_PRECISION_GRID,
    LastLayerLaplaceBBNN,
    MCDropoutBBNN,
    glm_variance,
    last_layer_precision,
    log_evidence,
)

SMALL = UQParams(
    hidden=[32, 32], dropout=0.1, learning_rate=1e-2, max_epochs=400, patience=100, seed=3
)


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """One thread per test (tiny networks; keeps the machine usable during runs)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(previous)


# ---- cross-check against laplace-torch (fixed noise, identity link) ---------------------


def _toy_regression() -> tuple[nn.Sequential, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    x = torch.linspace(-2, 2, 60)[:, None]
    y = torch.sin(2 * x[:, 0]) + 0.1 * torch.randn(60)
    model = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(500):
        optimiser.zero_grad()
        loss = ((model(x)[:, 0] - y) ** 2).mean()
        loss.backward()
        optimiser.step()
    return model, x, y


def _ours(model: nn.Sequential, x: torch.Tensor, sigma: float, lam: float) -> torch.Tensor:
    with torch.no_grad():
        phi = torch.cat([model[:-1](x), torch.ones(len(x), 1)], dim=1)
    ggn = last_layer_precision(phi, torch.full((len(x),), sigma**2), torch.ones(len(x)))
    return torch.linalg.inv(ggn.double() + lam * torch.eye(len(ggn), dtype=torch.float64))


def test_last_layer_laplace_matches_laplace_torch() -> None:
    """Our GGN, posterior and GLM predictive equal laplace-torch's (fixed noise, linear head)."""
    laplace = pytest.importorskip("laplace")
    model, x, y = _toy_regression()
    sigma, lam = 0.1, 2.0
    la = laplace.Laplace(
        model,
        "regression",
        subset_of_weights="last_layer",
        hessian_structure="full",
        sigma_noise=sigma,
        prior_precision=lam,
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y[:, None]), batch_size=20
    )
    la.fit(loader)
    x_new = torch.linspace(-4, 4, 25)[:, None]
    _, f_var = la(x_new, pred_type="glm")
    cov = _ours(model, x, sigma, lam)
    with torch.no_grad():
        phi_new = torch.cat([model[:-1](x_new), torch.ones(len(x_new), 1)], dim=1)
    ours = glm_variance(phi_new.double(), cov)
    # laplace-torch works in float32: agreement to ~1e-4 relative is rounding
    np.testing.assert_allclose(ours.numpy(), f_var.reshape(-1).double().numpy(), rtol=1e-3)
    # the evidence's lambda-dependence equals laplace-torch's log marginal likelihood
    with torch.no_grad():
        phi = torch.cat([model[:-1](x), torch.ones(len(x), 1)], dim=1)
    ggn = last_layer_precision(phi, torch.full((len(x),), sigma**2), torch.ones(len(x)))
    head = model[-1]
    assert isinstance(head, nn.Linear)
    theta = torch.cat([head.weight[0], head.bias]).detach()
    lams = np.array([0.1, 1.0, 10.0])
    ours_lml = log_evidence(ggn, theta, lams)
    theirs = np.array(
        [float(la.log_marginal_likelihood(prior_precision=torch.tensor(v))) for v in lams]
    )
    np.testing.assert_allclose(np.diff(ours_lml), np.diff(theirs), rtol=2e-3)  # float32 log det


def test_log_evidence_has_its_maximum_at_the_analytic_optimum() -> None:
    """1-D check: GGN g, theta t: d/dlam = -t^2/2 + 1/(2 lam) - 1/(2 (g + lam)) = 0."""
    g, t = 4.0, 0.5
    evidence = log_evidence(torch.tensor([[g]]), torch.tensor([t]), PRIOR_PRECISION_GRID)
    lam = PRIOR_PRECISION_GRID[int(np.argmax(evidence))]
    # analytic: lam^2 t^2 + lam g t^2 - g = 0
    expected = (-g * t**2 + np.sqrt(g**2 * t**4 + 4 * t**2 * g)) / (2 * t**2)
    assert lam == pytest.approx(expected, rel=0.06)  # grid spacing 10^(1/20) = 12 %


# ---- the two models on synthetic data ---------------------------------------------------


@pytest.fixture(scope="module")
def synthetic() -> object:
    """Synthetic table (45 nuclei, 3 data sets each) from models.synthetic."""
    table, _ = synthetic_table(SyntheticSpec())
    return table


def test_mc_dropout_is_reproducible_and_zero_below_threshold(synthetic, tmp_path: Path) -> None:  # noqa: ANN001
    """Same seed -> same mixture; T = 1 has no epistemic part; s, mu = 0 below S_n."""
    table = synthetic
    rows = np.arange(len(table.frame), dtype=np.int64)
    first = MCDropoutBBNN(SMALL, FEATURES, n_samples=20)
    first.fit(table, rows)
    a = first.predict(table, rows[:200])
    b = first.predict(table, rows[:200])
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
    assert (a["pred_sd_epistemic"] > 0).mean() > 0.9
    below = table.frame.head(5).assign(energy_mev=lambda f: f["target_s_n"] - 1.0)
    assert np.all(first.predict_frame(below).to_numpy() == 0.0)
    single = MCDropoutBBNN(SMALL, FEATURES, n_samples=1)
    single.net = first.net
    assert np.all(single.predict(table, rows[:50])["pred_sd_epistemic"] == 0.0)
    first.save(tmp_path / "m")
    assert (tmp_path / "m" / "mc_dropout.json").exists()
    with pytest.raises(ValueError, match="dropout > 0"):
        MCDropoutBBNN(replace(SMALL, dropout=0.0), FEATURES)


def test_laplace_epistemic_grows_away_from_data_and_with_fewer_effective_points(
    synthetic,  # noqa: ANN001
    tmp_path: Path,
) -> None:
    """Epistemic sd is larger outside the training masses; point weighting is narrower."""
    table = synthetic
    frame = table.frame
    inside = frame["a"].between(130, 180).to_numpy()
    rows = np.flatnonzero(inside).astype(np.int64)
    nucleus = LastLayerLaplaceBBNN(replace(SMALL, dropout=0.0), FEATURES)
    nucleus.fit(table, rows)
    pred_in = nucleus.predict_frame(frame[inside])
    pred_out = nucleus.predict_frame(frame[~inside])
    assert nucleus.state is not None
    assert PRIOR_PRECISION_GRID[0] < nucleus.state.prior_precision < PRIOR_PRECISION_GRID[-1]
    rel_in = np.median(pred_in["pred_sd_epistemic"] / pred_in["pred_mb"].clip(lower=1))
    rel_out = np.median(pred_out["pred_sd_epistemic"] / pred_out["pred_mb"].clip(lower=1))
    assert rel_out > rel_in
    point = LastLayerLaplaceBBNN(replace(SMALL, dropout=0.0), FEATURES, "point")
    point.fit(table, rows)
    pred_point = point.predict_frame(frame[inside])
    assert np.median(pred_point["pred_sd_epistemic"]) < np.median(pred_in["pred_sd_epistemic"])
    nucleus.save(tmp_path / "l")
    assert {"laplace.json", "laplace_covariance.pt", "weights.pt"} <= {
        f.name for f in (tmp_path / "l").iterdir()
    }


def test_predictive_band_combines_seeds_by_total_variance() -> None:
    """Two seeds, hand-checked: means 10 and 14, sd 3 and 5 -> var (9 + 25)/2 + 4 = 21."""
    import pandas as pd

    from nn_nuclear_xs.models.predict import predictive_band

    a = pd.DataFrame({"pred_mb": [10.0], "pred_sd": [3.0], "pred_sd_model": [2.0]})
    b = pd.DataFrame({"pred_mb": [14.0], "pred_sd": [5.0], "pred_sd_model": [4.0]})
    band = predictive_band([a, b])
    np.testing.assert_allclose(band["pred_sd_mb"], [np.sqrt(21.0)])
    np.testing.assert_allclose(band["pred_sd_model_mb"], [np.sqrt(10.0)])
    np.testing.assert_allclose(band["pred_sd_epistemic_mb"], [np.sqrt(11.0)])
