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

"""Lock-file verification and the D1M+QRPA table reader (no network access)."""

import hashlib
from pathlib import Path

import pytest

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.sources.download import ChecksumMismatchError, LockFile, download_file
from nn_nuclear_xs.sources.ripl import parse_d1m_block_text, ripl4_file_list


def test_lock_records_then_verifies(tmp_path: Path) -> None:
    """A new file is recorded; the same content verifies; changed content fails."""
    data = tmp_path / "f.dat"
    data.write_bytes(b"abc")
    lock = LockFile(tmp_path / "lock.json")
    lock.verify_or_record("f", data)
    assert lock.entries["f"] == hashlib.sha256(b"abc").hexdigest()
    lock.save()

    reloaded = LockFile(tmp_path / "lock.json")
    reloaded.verify_or_record("f", data)
    data.write_bytes(b"tampered")
    with pytest.raises(ChecksumMismatchError):
        reloaded.verify_or_record("f", data)


def test_download_uses_verified_cache(tmp_path: Path) -> None:
    """An existing file is verified against the lock and no download is attempted."""
    dest = tmp_path / "cached.dat"
    dest.write_bytes(b"content")
    lock = LockFile(tmp_path / "lock.json")
    lock.entries["k"] = hashlib.sha256(b"content").hexdigest()
    url = "http://invalid.invalid/never-contacted"
    assert download_file(url, dest, lock=lock, key="k", timeout_s=1.0) == dest


def test_parse_d1m_block_text() -> None:
    """Per-nucleus blocks; the U = 0 column is the ground-state strength."""
    text = (
        " Z=  62 A= 148 E1 PSF in MeV-3 from D1M+QRPA: 01/01/2019\n"
        "   E[MeV]   U=000MeV    U=002MeV\n"
        "    0.100   1.000E-09   2.000E-09\n"
        "    0.200   3.000E-09   4.000E-09\n"
        " Z=  62 A= 149 E1 PSF in MeV-3 from D1M+QRPA: 01/01/2019\n"
        "   E[MeV]   U=000MeV    U=002MeV\n"
        "    0.100   5.000E-09   6.000E-09\n"
    )
    tables = parse_d1m_block_text(text)
    assert sorted(tables) == [148, 149]
    energy, f_e1 = tables[148]
    assert energy.tolist() == [0.1, 0.2]
    assert f_e1.tolist() == [1e-9, 3e-9]


def test_ripl_file_list_covers_scope() -> None:
    """One level-density table per element in scope, plus the fixed files."""
    config = DataConfig()
    files = ripl4_file_list(config)
    n_z = config.scope.z_max - config.scope.z_min + 1
    assert len(files) == len(config.ripl4.files) + n_z
    assert "densities/total/bskg3-comb/z062.tab" in files
