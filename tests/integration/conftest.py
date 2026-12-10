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

"""Integration tests skip (not fail) when their inputs are absent (independent review, issue 4).

Tests marked ``data`` need ``nnxs all`` (the built tables); tests marked ``talys`` need the
TALYS executable (checked in their own module). Report-regeneration tests also need the
authors' complete ``runs/`` and check for it themselves.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILT = (
    ROOT / "data" / "processed" / "bbnn_points.parquet",
    ROOT / "data" / "processed" / "targets.parquet",
    ROOT / "data" / "interim" / "nuclides.parquet",
)


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip a ``data`` test when the built data are missing."""
    if item.get_closest_marker("data") and not all(p.is_file() for p in BUILT):
        pytest.skip("built data absent: run `uv run nnxs all` first")
