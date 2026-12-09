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

"""Independent cross-check of our EXFOR extraction against IAEA ``exfortables_py``.

``exfortables_py`` is produced by the IAEA's ``exforparser`` from the same EXFOR JSON, with
its own unit conversion and column selection. For every data set we keep that also
exists there, energies and cross sections are compared point by point. Agreement checks
our heading/pointer/unit handling without needing the 2 GB EXFOR master file.
"""

import re

import numpy as np
import pandas as pd
import requests
from loguru import logger as log

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.sources.download import LockFile, download_file

_ID_RE = re.compile(r"-([0-9A-Z]{5})-(\d{3})-(\d+)-\d{4}\.txt$")
_UNIT_TO_MB = {"(B)": 1.0e3, "(MB)": 1.0, "(MICRO-B)": 1.0e-3}


def _exfortables_index(config: DataConfig) -> dict[str, str]:
    """``{dataset_id: path}`` of the photon-induced cross-section files at the pinned commit."""
    api = "https://api.github.com/repos/IAEA-NDS/exfortables_py/git/trees"
    log.info("Listing exfortables_py files at commit {}", config.exfortables.commit[:12])
    root = requests.get(f"{api}/{config.exfortables.commit}", timeout=config.http_timeout_s)
    root.raise_for_status()
    g_sha = next(item["sha"] for item in root.json()["tree"] if item["path"] == "g")
    tree = requests.get(f"{api}/{g_sha}?recursive=1", timeout=config.http_timeout_s)
    tree.raise_for_status()
    body = tree.json()
    if body.get("truncated"):
        msg = "exfortables_py tree listing truncated"
        raise RuntimeError(msg)
    index = {}
    for item in body["tree"]:
        path = "g/" + item["path"]
        match = _ID_RE.search(path)
        if item["type"] == "blob" and "/xs/" in path and match:
            index[f"{match[1]}-{match[2]}-{match[3]}"] = path
    log.debug("exfortables_py lists {} photon-induced cross-section files", len(index))
    return index


def _read_table(path: str, text: str) -> pd.DataFrame:
    """Read one exfortables_py table: energy (MeV) and cross section converted to mb."""
    header = [line for line in text.splitlines() if line.startswith("#")]
    unit_line = header[-1].upper() if header else ""
    factor = next(
        (f for unit, f in _UNIT_TO_MB.items() if f"DATA{unit}" in unit_line.replace(" ", "")), None
    )
    if factor is None:
        msg = f"unknown data unit in {path}: {unit_line}"
        raise ValueError(msg)
    values = np.loadtxt(text.splitlines(), comments="#", ndmin=2)
    return pd.DataFrame({"energy_mev": values[:, 0], "sigma_mb": values[:, 2] * factor})


def _compare(ours: pd.DataFrame, theirs: pd.DataFrame) -> tuple[int, float]:
    """Compare the sorted cross sections at each energy (repeated energies are allowed).

    Returns the number of our points matched to one of theirs and the largest relative
    difference. Points we dropped (below threshold, ...) are simply not compared.
    """
    theirs_by_e = {
        e: sorted(g["sigma_mb"]) for e, g in theirs.groupby(theirs["energy_mev"].round(4))
    }
    n_matched, max_diff = 0, 0.0
    for e, grp in ours.groupby(ours["energy_mev"].round(4)):
        ref = theirs_by_e.get(e)
        if ref is None:
            continue
        mine = sorted(grp["sigma_mb"])
        # our subset of an energy's values must each equal one of theirs
        for value in mine:
            diffs = [abs(value - r) / max(abs(r), 1e-9) for r in ref]
            max_diff = max(max_diff, min(diffs))
            n_matched += 1
    return n_matched, max_diff


def cross_check_exfortables(
    points: pd.DataFrame, config: DataConfig, lock: LockFile
) -> pd.DataFrame:
    """Compare our kept points with exfortables_py for every data set present in both.

    Returns one row per compared data set with the number of matched points and the
    maximum relative difference of the cross section.
    """
    index = _exfortables_index(config)
    common = sorted(set(points["dataset_id"]) & set(index))
    log.info(
        "{} of {} kept data sets are also in exfortables_py",
        len(common),
        points["dataset_id"].nunique(),
    )
    rows = []
    for dataset_id in common:
        rel = index[dataset_id]
        url = f"{config.exfortables.raw_base_url}/{config.exfortables.commit}/{rel}"
        dest = config.paths.exfortables_dir / rel
        download_file(
            url, dest, lock=lock, key=f"exfortables/{rel}", timeout_s=config.http_timeout_s
        )
        theirs = _read_table(rel, dest.read_text(encoding="utf-8"))
        ours = points[points["dataset_id"] == dataset_id]
        n_matched, max_diff = _compare(ours, theirs)
        log.debug(
            "{}: {} of our {} points matched (their table has {}), max relative difference {:.1e}",
            dataset_id,
            n_matched,
            len(ours),
            len(theirs),
            max_diff,
        )
        rows.append(
            {
                "dataset_id": dataset_id,
                "n_ours": len(ours),
                "n_matched": n_matched,
                "max_rel_diff": max_diff,
                "file": rel,
            }
        )
    return pd.DataFrame(rows)
