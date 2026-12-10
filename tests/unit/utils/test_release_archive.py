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

"""The release archive: what goes in, what never does, and that it restores exactly."""

import json
import zipfile
from pathlib import Path

import pytest

from nn_nuclear_xs.utils.release_archive import (
    INFO_NAME,
    MANIFEST_NAME,
    iter_group_files,
    make_release_archives,
    sha256,
)


def touch(root: Path, rel: str, text: str = "x") -> None:
    """Create a file (and its directories) with some content."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A fake repository with files in and outside the groups."""
    for rel in (
        "data/raw/ripl4/masses.dat",
        "data/processed/points.parquet",
        "data/danish_thoughts.md",  # personal notes: never
        "docs/sources/thesis.pdf",  # never
        "talys_runs/global/Sm-149/talys.out",
        "talys_runs/global/Sm-149/__pycache__/x.pyc",  # cache: never
        "runs/20261208T000000Z_bbnn_core_s1/predictions.parquet",
        "runs/20261208T000000Z_bbnn_core_s1/plots/nuclei/62-149.png",
        "runs/20261208T000000Z_bbnn_core_s1/model/fold0/weights.pt",
        "talys_inputs/ld3/Sm-149/talys.inp",
        "logs/nn_nuclear_xs.log",
    ):
        touch(tmp_path, rel, text=f"content of {rel}")
    return tmp_path


def rels(root: Path, group: str, *, with_plots: bool = False) -> set[str]:
    """Relative paths of a group's files."""
    return {
        p.relative_to(root).as_posix()
        for p in iter_group_files(root, group, with_plots=with_plots)
    }


def test_groups_select_the_right_files(repo: Path) -> None:
    """Data excludes personal notes; caches never; plots only on request."""
    assert rels(repo, "data") == {"data/raw/ripl4/masses.dat", "data/processed/points.parquet"}
    assert rels(repo, "talys") == {"talys_runs/global/Sm-149/talys.out"}
    runs = rels(repo, "runs")
    assert not any("/plots/" in r for r in runs)
    assert "runs/20261208T000000Z_bbnn_core_s1/model/fold0/weights.pt" in runs
    assert any("/plots/" in r for r in rels(repo, "runs", with_plots=True))
    with pytest.raises(KeyError, match="unknown group"):
        list(iter_group_files(repo, "thesis"))


def test_archive_restores_exactly_and_lists_every_file(repo: Path, tmp_path: Path) -> None:
    """Default groups: no PDFs, no notes, no legacy; manifest checksums match; unzip restores."""
    (out,) = make_release_archives(repo, tmp_path / "dist")
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        manifest = archive.read(MANIFEST_NAME).decode().splitlines()[1:]
        info = json.loads(archive.read(INFO_NAME))
        archive.extractall(tmp_path / "restored")
    assert "docs/sources/thesis.pdf" not in names
    assert "data/danish_thoughts.md" not in names
    assert not any(n.startswith("talys_inputs/") for n in names)  # legacy is opt-in
    listed = {line.split("\t")[0]: line.split("\t")[3] for line in manifest}
    assert set(listed) == names - {MANIFEST_NAME, INFO_NAME}
    for rel, digest in listed.items():
        assert sha256(tmp_path / "restored" / rel) == digest == sha256(repo / rel)
    assert info["n_files"] == len(listed)
    assert set(info["groups"]) == {"data", "talys", "runs", "predictions", "logs"}


def test_per_group_writes_one_archive_each(repo: Path, tmp_path: Path) -> None:
    """--per-group: one zip per group, named after it."""
    outs = make_release_archives(repo, tmp_path / "dist", ["data", "legacy"], per_group=True)
    assert [o.name.rsplit("-", 1)[1] for o in outs] == ["data.zip", "legacy.zip"]
    with zipfile.ZipFile(outs[1]) as archive:
        assert "talys_inputs/ld3/Sm-149/talys.inp" in archive.namelist()
