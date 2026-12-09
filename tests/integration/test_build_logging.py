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

"""A full build into a temporary directory: logs, counts and reproducibility.

Plan Phase 0, tests T0.6 (every stage logs start/end; logged counts equal the manifest)
and T0.7 (every drop reason is logged with a count; the counts add up), plus the
reproducibility check that the rebuilt tables are byte-identical to ``data/processed``.
Needs the fetched raw data (``nnxs fetch``); takes about ten seconds.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from loguru import logger

from nn_nuclear_xs import pipeline
from nn_nuclear_xs.config.data import DataConfig, DataPaths

if TYPE_CHECKING:
    from loguru import Record

pytestmark = [pytest.mark.data, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
STAGES = (
    "build",
    "build.exfor",
    "build.nuclides",
    "build.selection",
    "build.features",
    "build.reports",
)


@dataclass(frozen=True)
class BuildRun:
    """Where a temporary build wrote its tables, and what it logged."""

    processed: Path
    records: list["Record"]


@pytest.fixture(scope="module")
def build_run(tmp_path_factory: pytest.TempPathFactory) -> BuildRun:
    """Run the real build once, reading data/raw and writing to a temporary directory."""
    if not (RAW / "exfor_json").is_dir():
        pytest.skip("raw data not fetched (run `nnxs fetch`)")
    out = tmp_path_factory.mktemp("build")
    paths = DataPaths(
        root=ROOT / "data",
        raw=RAW,
        interim=out / "interim",
        processed=out / "processed",
        reports=out / "processed" / "reports",
        lock_file=ROOT / "data" / "sources.lock.json",
    )
    records: list[Record] = []
    handler = logger.add(lambda m: records.append(m.record), level="DEBUG")
    try:
        pipeline.build(DataConfig(paths=paths))
    finally:
        logger.remove(handler)
    return BuildRun(processed=paths.processed, records=records)


def _infos(run: BuildRun) -> list["Record"]:
    return [r for r in run.records if r["level"].name == "INFO"]


def test_every_stage_logs_start_and_end(build_run: BuildRun) -> None:
    """T0.6: one 'Started' and one 'Finished' record per stage, with the stage bound."""
    for stage in STAGES:
        started = [r for r in _infos(build_run) if r["message"] == f"Started {stage}"]
        finished = [
            r for r in _infos(build_run) if r["message"].startswith(f"Finished {stage} in ")
        ]
        assert len(started) == 1, stage
        assert len(finished) == 1, stage
        assert started[0]["extra"]["stage"] == stage


def test_logged_counts_equal_the_manifest(build_run: BuildRun) -> None:
    """T0.6: the counts in 'Build complete' are those written to manifest.json."""
    manifest = json.loads((build_run.processed / "manifest.json").read_text(encoding="utf-8"))
    (complete,) = [r for r in _infos(build_run) if r["message"].startswith("Build complete")]
    for key, value in manifest["counts"].items():
        assert f"'{key}': {value}" in complete["message"]


def test_drop_reasons_are_logged_and_add_up(build_run: BuildRun) -> None:
    """T0.7: the INFO reason table lists every reason; counts sum to the extracted points."""
    infos = [r["message"] for r in _infos(build_run)]
    start = next(i for i, m in enumerate(infos) if m.startswith("Drop reasons ("))
    total = int(re.sub(r"\D", "", infos[start].split("(")[1]))
    counts: dict[str, int] = {}
    for line in infos[start + 1 :]:
        match = re.match(r"^\s+([\d,]+)\s{2}(.+)$", line)
        if match is None:
            break
        counts[match[2]] = int(match[1].replace(",", ""))
    assert sum(counts.values()) == total
    manifest = json.loads((build_run.processed / "manifest.json").read_text(encoding="utf-8"))
    assert counts["(kept)"] == manifest["counts"]["points_kept"]
    assert "below S_n threshold" in counts


def test_schema_checks_are_reported_as_success(build_run: BuildRun) -> None:
    """Both pandera schema checks end with a SUCCESS record."""
    successes = [r["message"] for r in build_run.records if r["level"].name == "SUCCESS"]
    assert any(m.startswith("Schema of the (gamma,n) points holds") for m in successes)
    assert any(m.startswith("Schema of the BB-NN table holds") for m in successes)


def test_no_unexpected_warnings(build_run: BuildRun) -> None:
    """The pinned inputs are complete: a clean build logs no WARNING or ERROR."""
    bad = [r["message"] for r in build_run.records if r["level"].no >= logger.level("WARNING").no]
    assert bad == []


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_rebuild_is_byte_identical_to_data_processed(build_run: BuildRun) -> None:
    """Reproducibility: every table and report equals the one in data/processed.

    A failure means either the code changed the outputs (intended? then run
    ``nnxs build``) or the build is no longer deterministic.
    """
    if not (PROCESSED / "manifest.json").is_file():
        pytest.skip("data/processed not built")
    tables = sorted(p.relative_to(build_run.processed) for p in build_run.processed.rglob("*"))
    compared = [
        t for t in tables if (build_run.processed / t).is_file() and t.name != "manifest.json"
    ]
    assert compared, "nothing was built"
    differing = [str(t) for t in compared if _sha(build_run.processed / t) != _sha(PROCESSED / t)]
    assert differing == []
