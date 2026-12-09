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

"""One-off completeness check of the exfor_json extraction against an EXFOR master file.

Usage: ``uv run python -m nn_nuclear_xs.exploration.exfor_master_crosscheck <master.txt>``

Scans the REACTION codes of a full EXFOR master file (e.g. the 2.2 GB ``exfor-2025.txt``)
for photoneutron subentries on targets in scope and reports any that are missing from
the extracted ``data/interim/exfor_photoneutron_points.parquet``. Only needed when the
pinned EXFOR snapshot is changed; the regular pipeline does not need the master file.
"""

import re
import sys
from pathlib import Path

import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.app_config import cfg

_LEAF = re.compile(
    r"\((\d+)-([A-Z]+)-(\d+)(-[A-Z0-9]+)?\(G,([^)]*)\)([^,()]*),([^,()]*),([^,()]*)"
)


def scan_master(path: Path) -> pd.DataFrame:
    """Photoneutron subentries (entry, subentry, Z, A, process, SF4, SF5, SF6) of a master file."""
    rows, subentry, code, in_reaction = [], "", "", False

    def flush() -> None:
        for m in _LEAF.finditer(code):
            z, _sym, a, _iso, process, sf4, sf5, sf6 = m.groups()
            rows.append((subentry, int(z), int(a), process, sf4.strip(), sf5.strip(), sf6.strip()))

    log.info("Scanning EXFOR master file {} for photoneutron REACTION codes", path)
    with path.open(encoding="ascii", errors="replace") as fh:
        for line in fh:
            key, body = line[:11], line[11:66]
            if in_reaction and key.strip() == "":
                code += body.strip()
                continue
            if in_reaction:
                flush()
                in_reaction = False
            if key.startswith("SUBENT"):
                subentry = line[11:22].strip()
            elif key.startswith("REACTION"):
                in_reaction, code = True, body.strip()
    frame = pd.DataFrame(rows, columns=["subent", "z", "a", "process", "sf4", "sf5", "sf6"])
    frame["entry"] = frame["subent"].str[:5]
    frame["subentry"] = frame["subent"].str[5:8]
    log.info("Found {} photon-induced reaction leaves in {}", len(frame), path)
    return frame


def main(master: str) -> None:
    """Report relevant master-file subentries that the extraction does not contain."""
    scope = cfg.data.scope
    master_rows = scan_master(Path(master))
    relevant = master_rows[
        master_rows["z"].between(scope.z_min, scope.z_max)
        & (master_rows["a"] > 0)
        & (master_rows["sf6"] == "SIG")
        & (
            master_rows["process"].isin(["N", "N+P", "2N", "SN"])
            | ((master_rows["process"] == "X") & (master_rows["sf4"] == "0-NN-1"))
        )
    ]
    extracted = pd.read_parquet(cfg.data.paths.interim / "exfor_photoneutron_points.parquet")
    census = pd.read_parquet(cfg.data.paths.interim / "exfor_reaction_census.parquet")
    have_entries = set(extracted["entry"])
    census_subs = set(census["dataset_id"].str[:9])  # entry-subentry
    rel_subs = set(relevant["entry"] + "-" + relevant["subentry"])
    log.info(
        "Relevant entries in master: {}; with extracted points: {}",
        relevant["entry"].nunique(),
        len(set(relevant["entry"]) & have_entries),
    )
    missing = sorted(rel_subs - census_subs)
    log.info(
        "Relevant subentries in master: {}; absent from the exfor_json census: {}",
        len(rel_subs),
        len(missing),
    )
    for sub in missing[:50]:
        log.warning("  missing from the extraction: {}", sub)
    if not missing:
        log.success("Every relevant master-file subentry is extracted or rejected with a reason")


if __name__ == "__main__":
    from nn_nuclear_xs.config.logs import log_config_from_env
    from nn_nuclear_xs.utils.logger_setup import setup_logging

    setup_logging(log_config_from_env(cfg.log_config))
    main(sys.argv[1])
