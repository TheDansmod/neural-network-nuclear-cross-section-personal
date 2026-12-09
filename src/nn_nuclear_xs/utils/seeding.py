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

"""Reproducible random state for every library that draws random numbers.

A model result is only reproducible when *all* of these are fixed:

* Python's ``random`` module (shuffles in utility code);
* NumPy's global generator (legacy ``np.random.*`` calls, e.g. in older libraries);
* PyTorch's CPU generator (weight initialisation, dropout masks, data shuffling);
* PyTorch's choice of algorithms: some kernels are non-deterministic unless
  ``torch.use_deterministic_algorithms(True)`` is set;
* the number of threads: floating-point sums are not associative, so a reduction split
  over a different number of threads can differ in the last bits.

New code should prefer explicit generators (``np.random.default_rng(seed)``,
``torch.Generator().manual_seed(seed)``) passed down as arguments; :func:`seed_everything`
covers code that uses the global state.
"""

import os
import random
from dataclasses import dataclass

import numpy as np
from loguru import logger as log

# PYTHONHASHSEED only takes effect for a new interpreter; it is recorded so that a run
# record shows whether hashing was randomised (it affects the iteration order of sets).
_HASH_SEED_ENV = "PYTHONHASHSEED"


@dataclass(frozen=True)
class SeedState:
    """What :func:`seed_everything` set, for the run record."""

    seed: int
    torch_threads: int | None
    deterministic_torch: bool
    python_hash_seed: str | None


def seed_everything(
    seed: int, *, deterministic_torch: bool = True, torch_threads: int | None = 1
) -> SeedState:
    """Seed ``random``, NumPy and (if installed) PyTorch with ``seed``.

    Args:
        seed: a non-negative integer below 2**32 (NumPy's limit for the legacy seed).
        deterministic_torch: make PyTorch raise on non-deterministic kernels instead of
            silently using them.
        torch_threads: number of intra-op CPU threads (``None`` leaves PyTorch's default).
            One thread is the safe choice for bit-identical results; more threads are
            faster but can change results in the last bits.

    Returns:
        The settings that were applied (store them in the run record).

    """
    max_seed = 2**32
    if not 0 <= seed < max_seed:
        msg = f"seed must be in [0, 2**32), got {seed}"
        raise ValueError(msg)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds the legacy global state used by libraries
    try:
        import torch  # noqa: PLC0415 - optional and slow to import; only when seeding
    except ImportError:  # pragma: no cover - torch is a dependency, kept for safety
        log.warning("PyTorch not installed; only random and NumPy were seeded")
        threads = None
        deterministic_torch = False
    else:
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(deterministic_torch)
        if torch_threads is not None:
            torch.set_num_threads(torch_threads)
        threads = torch.get_num_threads()
    state = SeedState(
        seed=seed,
        torch_threads=threads,
        deterministic_torch=deterministic_torch,
        python_hash_seed=os.environ.get(_HASH_SEED_ENV),
    )
    log.debug(
        "Seeded random, numpy and torch with {} (torch threads={}, deterministic={}, "
        "PYTHONHASHSEED={})",
        seed,
        state.torch_threads,
        state.deterministic_torch,
        state.python_hash_seed,
    )
    return state
