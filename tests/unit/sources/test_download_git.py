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

"""Git is confined to the data checkout and never reaches the project repository above it."""

import shutil
import subprocess
from pathlib import Path

import pytest

from nn_nuclear_xs.sources.download import GitError, _git

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


GIT = shutil.which("git") or "git"


def _plain_git(*args: str, cwd: Path) -> str:
    """Run git without the confinement (as a user would)."""
    return subprocess.run(  # noqa: S603 - fixed executable, test-controlled arguments
        [GIT, *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def nested(tmp_path: Path) -> tuple[Path, Path]:
    """An outer repository with a nested checkout whose .git lost its refs/ directory."""
    outer = tmp_path / "project"
    outer.mkdir()
    _plain_git("init", "-q", cwd=outer)
    _plain_git("remote", "add", "origin", "git@example.org:me/project.git", cwd=outer)
    inner = outer / "data" / "raw" / "exfor_json"
    inner.mkdir(parents=True)
    _plain_git("init", "-q", cwd=inner)
    shutil.rmtree(inner / ".git" / "refs")  # what a tool that prunes empty folders does
    return outer, inner


def test_git_in_damaged_checkout_fails_instead_of_using_the_outer_repo(
    nested: tuple[Path, Path],
) -> None:
    """Without the ceiling, git would find the outer repository and change its remote."""
    outer, inner = nested
    with pytest.raises(GitError):
        _git("remote", "set-url", "origin", "https://example.org/exfor.git", cwd=inner)
    assert _plain_git("remote", "get-url", "origin", cwd=outer) == "git@example.org:me/project.git"


def test_reinitialising_repairs_the_checkout(nested: tuple[Path, Path]) -> None:
    """Running git init in place restores refs/, after which git works inside the checkout only."""
    outer, inner = nested
    _git("init", "-q", cwd=inner)
    assert Path(_git("rev-parse", "--show-toplevel", cwd=inner)).resolve() == inner.resolve()
    _git("remote", "add", "origin", "https://example.org/exfor.git", cwd=inner)
    assert _plain_git("remote", "get-url", "origin", cwd=outer) == "git@example.org:me/project.git"
