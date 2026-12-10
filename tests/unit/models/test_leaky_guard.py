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

"""The leaky-variant guard follows the TALYS variant definitions (independent review, issue 3)."""

import pytest

from nn_nuclear_xs.models.talys_baseline import LEAKY_VARIANTS, is_leaky
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.sources.talys import VARIANTS, deck_text


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.name)
def test_leaky_exactly_when_the_deck_does_not_set_psfglobal_y(variant) -> None:  # noqa: ANN001
    """A variant is refused as a base exactly when its deck lacks ``psfglobal y``."""
    deck = deck_text(Nuclide(62, 150), variant)
    data_independent = any(line.split()[:2] == ["psfglobal", "y"] for line in deck.splitlines())
    assert is_leaky(variant.name) is (not data_independent)
    assert (variant.name in LEAKY_VARIANTS) is (not data_independent)


def test_unknown_variant_is_refused() -> None:
    """A name that is not a defined variant (e.g. a future ldmodel 8) is treated as leaky."""
    assert is_leaky("ld8")
    assert not is_leaky("global")
