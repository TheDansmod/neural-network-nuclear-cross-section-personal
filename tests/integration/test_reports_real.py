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

"""The committed reports regenerate from the run directories (plan Phase 6, items 3 and 8).

Needs the built data and the local ``runs/`` (markers ``data`` and ``slow``; skipped when the
runs are absent). Only sections that do not depend on runs added later are compared line by
line: the out-of-bag selection, the nucleus k-fold gate, and the k-fold calibration rows.
"""

from pathlib import Path

import pytest

from nn_nuclear_xs.evaluation.phase5_report import CANDIDATES, PENALTY_LADDER, write_phase5_report
from nn_nuclear_xs.evaluation.report import RunIndex
from nn_nuclear_xs.evaluation.uq_report import write_uq_report

pytestmark = [pytest.mark.data, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"


def _section(text: str, start: str, stop: str) -> list[str]:
    """Table rows between the heading ``start`` and the next heading ``stop``."""
    lines = text.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith(start))
    j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith(stop))
    return [line for line in lines[i:j] if line.startswith(("| `", "**"))]


def _complete(*names: str, seeds: int = 5) -> bool:
    """The authors' nucleus k-fold runs of these models, all seeds, are present."""
    if not RUNS.is_dir():
        return False
    index = RunIndex.scan(RUNS)
    return all(len(index.get(n, "nucleus_kfold")) >= seeds for n in names)


@pytest.fixture(scope="module")
def phase5(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The Phase 5 report regenerated into a temporary directory."""
    needed = (*PENALTY_LADDER, *(c.name for c in CANDIDATES), "talys_global")
    if not ((REPORTS / "model_comparison.md").is_file() and _complete(*needed)):
        pytest.skip("the authors' runs/ are absent (not part of the repository)")
    out = tmp_path_factory.mktemp("p5") / "model_comparison.md"
    return write_phase5_report(RUNS, out).read_text()


def test_phase5_selection_and_kfold_gate_regenerate(phase5: str) -> None:
    """Steps A and B and the nucleus k-fold gate table match the committed report exactly."""
    committed = (REPORTS / "model_comparison.md").read_text()
    for start, stop in (
        ("## 1a.", "## 1b."),
        ("## 1b.", "## 2."),
        ("### nucleus_kfold", "### element_out"),
    ):
        assert _section(phase5, start, stop) == _section(committed, start, stop), start
    assert "**Chosen: `residual_talys_global_nopen`.**" in phase5
    assert "**Chosen base: `residual_talys_global`.**" in phase5
    assert "- `residual_talys_global` (chosen), nucleus_kfold: PASS" in phase5


def test_phase5_noise_floor_section_present(phase5: str) -> None:
    """Section 8 (plan 5C, C1) is generated, with the LCS-only comparison."""
    assert "## 8. The data's noise floor" in phase5
    assert "laser-Compton (LCS) points only" in phase5


def test_uq_report_kfold_rows_regenerate(tmp_path: Path) -> None:
    """The Phase 4 ensemble's nucleus k-fold calibration rows match the committed report."""
    if not ((REPORTS / "uq_calibration.md").is_file() and _complete("bbnn_ensemble")):
        pytest.skip("the authors' runs/ are absent (not part of the repository)")
    text = write_uq_report(RUNS, tmp_path / "uq_calibration.md").read_text()
    committed = (REPORTS / "uq_calibration.md").read_text()

    def kfold_rows(t: str) -> list[str]:
        return [x for x in t.splitlines() if x.startswith("| ensemble | nucleus_kfold |")]

    assert kfold_rows(text)
    assert kfold_rows(text) == kfold_rows(committed)
