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

"""Reproducible random state (plan Phase 0, test T0.10)."""

import random
from collections.abc import Iterator

import numpy as np
import pytest
import torch

from nn_nuclear_xs.utils.seeding import seed_everything


@pytest.fixture(autouse=True)
def _restore_torch_state() -> Iterator[None]:
    """Seeding changes process-wide torch settings; put them back for other tests."""
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


def _train_tiny_network(seed: int) -> dict[str, torch.Tensor]:
    """Train a 2-layer MLP with dropout and shuffled mini-batches for a few epochs.

    Every source of randomness in a real training run is present: weight
    initialisation, data generation, shuffling and dropout masks.
    """
    seed_everything(seed)
    x = torch.randn(64, 4)
    y = x.sum(dim=1, keepdim=True) + 0.1 * torch.randn(64, 1)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 16), torch.nn.SiLU(), torch.nn.Dropout(0.2), torch.nn.Linear(16, 1)
    )
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(5):
        for batch in torch.randperm(64).split(16):
            optimiser.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x[batch]), y[batch])
            loss.backward()
            optimiser.step()
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def test_same_seed_gives_bit_identical_weights() -> None:
    """Two trainings with one seed agree exactly; another seed differs."""
    first = _train_tiny_network(7)
    second = _train_tiny_network(7)
    other = _train_tiny_network(8)
    assert all(torch.equal(first[k], second[k]) for k in first)
    assert not all(torch.equal(first[k], other[k]) for k in first)


def test_python_and_numpy_are_seeded() -> None:
    """The standard library and NumPy's global generator repeat after reseeding."""
    seed_everything(123)
    a = (random.random(), np.random.rand())  # noqa: NPY002, S311 - testing the global state
    seed_everything(123)
    b = (random.random(), np.random.rand())  # noqa: NPY002, S311
    assert a == b


def test_seed_state_is_reported() -> None:
    """The returned state records what was set (for the run record)."""
    state = seed_everything(5, torch_threads=1)
    assert state.seed == 5
    assert state.torch_threads == 1
    assert state.deterministic_torch is True
    assert torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_out_of_range_seed_is_rejected(seed: int) -> None:
    """NumPy's legacy seed must lie in [0, 2**32)."""
    with pytest.raises(ValueError, match="seed must be"):
        seed_everything(seed)
