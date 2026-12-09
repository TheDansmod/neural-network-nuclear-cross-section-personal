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

"""T4.4: the NUTS reference and its enforced diagnostics."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from nn_nuclear_xs.models.nuts import NUTSBNN, NUTSParams, diagnostics
from nn_nuclear_xs.models.synthetic import FEATURES, SyntheticSpec, synthetic_table


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """One thread per test."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(previous)


def test_diagnostics_accept_well_mixed_chains_and_reject_failures() -> None:
    """T4.4: R-hat, bulk/tail ESS, divergences and the chain count are all enforced."""
    rng = np.random.default_rng(0)
    good = rng.normal(size=(4, 600, 5))
    assert diagnostics(good, divergences=0)["accepted"]
    shifted = good.copy()
    shifted[0] += 1.0  # one chain in another mode
    report = diagnostics(shifted, divergences=0)
    assert report["max_rhat"] > 1.01
    assert not report["accepted"]
    assert not diagnostics(good, divergences=1)["accepted"]
    assert not diagnostics(good[:2], divergences=0)["accepted"]  # < 4 chains
    sticky = np.repeat(rng.normal(size=(4, 30, 5)), 20, axis=1)  # autocorrelated: low ESS
    report = diagnostics(sticky, divergences=0)
    assert report["min_ess_bulk"] < 400
    assert not report["accepted"]


def test_network_size_is_limited_to_the_plan() -> None:
    """Plan 4.1: at most 2 hidden layers of at most 32 units."""
    with pytest.raises(ValueError, match="2 x 32"):
        NUTSParams(hidden=[32, 32, 32])
    with pytest.raises(ValueError, match="2 x 32"):
        NUTSParams(hidden=[64])
    with pytest.raises(ValueError, match="unknown NUTS parameter"):
        NUTSParams.from_dict({"n_members": 3})


@pytest.mark.slow
def test_nuts_runs_end_to_end_on_a_small_problem(tmp_path: Path) -> None:
    """A tiny run: predictions have the ensemble's columns, 0 below S_n; files are saved."""
    table, _ = synthetic_table(SyntheticSpec(masses=(130.0, 140.0, 150.0, 160.0)))
    rows = np.arange(len(table.frame), dtype=np.int64)
    params = NUTSParams(
        hidden=[8], num_chains=2, warmup=40, samples=40, max_tree_depth=5, init_steps=200
    )
    model = NUTSBNN(params, FEATURES)
    model.fit(table, rows)
    assert model.draws is not None
    assert model.draws.shape[:2] == (2, 40)
    pred = model.predict(table, rows[:30])
    assert {"pred_mb", "pred_sd", "pred_sd_epistemic", "pred_sd_model"} <= set(pred.columns)
    assert (pred["pred_mb"] > 0).all()
    assert not model.report["accepted"]  # 2 chains are never enough
    below = table.frame.head(3).assign(energy_mev=lambda f: f["target_s_n"] - 1.0)
    assert np.all(model.predict_frame(below)["pred_mb"] == 0.0)
    model.save(tmp_path / "n")
    assert {"nuts.json", "draws.pt"} <= {f.name for f in (tmp_path / "n").iterdir()}
