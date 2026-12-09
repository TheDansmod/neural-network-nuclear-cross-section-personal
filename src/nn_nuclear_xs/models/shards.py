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

"""Merge shard runs into normal runs: ``nnxs merge-shards <shards_root>``.

A cross-validation run can be split over machines with ``nnxs train --shard I/N``: shard
I fits every N-th outer fold and writes a *shard run* (``shard.json``,
``shard_predictions.parquet``, ``model/<fold>/``, ``config.toml``, ``provenance.json``,
``run.log``). This module finds the shard runs under a directory (any depth, e.g. the
unpacked CI artifacts), groups them by identical ``config.toml``, checks that each group
is a complete and consistent set, and writes one ordinary run per group:

* predictions in the unsharded order (folds in ``all_folds`` order, rows within a fold as
  predicted), so ``predictions.parquet`` equals that of an unsharded run;
* ``model/<fold>/`` copied from the shard that fitted the fold (out-of-bag and member
  files included, which the calibration report reads);
* ``provenance.json`` of shard 0 plus a ``shards`` list (directory, host platform, creation
  time of each shard);
* ``run.log``: the shard logs one after another;
* then the usual evaluation (metrics, plots).

Refused: incomplete sets, two shards with the same index, folds missing or duplicated,
different ``all_folds`` lists, or different code (git commit) or data (manifest SHA-256)
between shards.
"""

import hashlib
import json
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.models.run_record import create_run_dir, load_run_config
from nn_nuclear_xs.models.training import SHARD_FILE, SHARD_PREDICTIONS, evaluate

# provenance keys that must agree between the shards of one run
MUST_AGREE = ("git_commit", "data_manifest_sha256", "seed")


class ShardError(ValueError):
    """A set of shard runs cannot be merged."""


@dataclass(frozen=True)
class Shard:
    """One shard run directory and its records."""

    path: Path
    index: int
    count: int
    folds: tuple[str, ...]
    all_folds: tuple[str, ...]
    provenance: dict[str, Any]

    @classmethod
    def read(cls, path: Path) -> "Shard":
        """Read a shard run directory."""
        record = json.loads((path / SHARD_FILE).read_text())
        prov_path = path / "provenance.json"
        prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
        return cls(
            path,
            int(record["index"]),
            int(record["count"]),
            tuple(record["folds"]),
            tuple(record["all_folds"]),
            prov,
        )


def find_shards(root: Path) -> dict[str, list[Shard]]:
    """Shard runs under ``root`` grouped by the SHA-256 of their ``config.toml``."""
    groups: dict[str, list[Shard]] = defaultdict(list)
    for record in sorted(root.rglob(SHARD_FILE)):
        run_dir = record.parent
        key = hashlib.sha256((run_dir / "config.toml").read_bytes()).hexdigest()
        groups[key].append(Shard.read(run_dir))
    log.info(
        "Found {} shard runs in {} groups under {}",
        sum(map(len, groups.values())),
        len(groups),
        root,
    )
    return dict(groups)


def check_shards(shards: list[Shard]) -> None:
    """Raise ShardError unless ``shards`` form one complete, consistent set."""
    first = shards[0]
    where = first.path.name
    counts = {s.count for s in shards}
    if len(counts) != 1:
        msg = f"{where}: shards disagree on N: {sorted(counts)}"
        raise ShardError(msg)
    indices = sorted(s.index for s in shards)
    if indices != list(range(first.count)):
        msg = f"{where}: need shards 0..{first.count - 1} once each, found {indices}"
        raise ShardError(msg)
    if any(s.all_folds != first.all_folds for s in shards):
        msg = f"{where}: shards disagree on the list of folds"
        raise ShardError(msg)
    fitted = [f for s in shards for f in s.folds]
    if sorted(fitted) != sorted(first.all_folds) or len(set(fitted)) != len(fitted):
        msg = f"{where}: folds fitted {sorted(fitted)} != all folds {sorted(first.all_folds)}"
        raise ShardError(msg)
    for key in MUST_AGREE:
        values = {json.dumps(s.provenance.get(key)) for s in shards}
        if len(values) != 1:
            msg = f"{where}: shards disagree on {key}: {sorted(values)}"
            raise ShardError(msg)


def merge_group(shards: list[Shard], runs_root: Path) -> Path:
    """Merge one complete set of shards into a new run directory; return it."""
    check_shards(shards)
    shards = sorted(shards, key=lambda s: s.index)
    config = load_run_config(shards[0].path / "config.toml")
    run_dir = create_run_dir(config, runs_root)
    owner = {fold: s for s in shards for fold in s.folds}
    parts = {s.index: pd.read_parquet(s.path / SHARD_PREDICTIONS) for s in shards}
    blocks = []
    for fold in shards[0].all_folds:
        part = parts[owner[fold].index]
        blocks.append(part[part["fold"] == fold])
        shutil.copytree(owner[fold].path / "model" / fold, run_dir / "model" / fold)
    predictions = pd.concat(blocks, ignore_index=True)
    predictions.to_parquet(run_dir / "predictions.parquet")
    prov = dict(shards[0].provenance)
    prov["shards"] = [
        {
            "index": s.index,
            "directory": s.path.name,
            "folds": list(s.folds),
            "created_utc": s.provenance.get("created_utc"),
            "platform": s.provenance.get("platform"),
        }
        for s in shards
    ]
    (run_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    with (run_dir / "run.log").open("w", encoding="utf-8") as out:
        for s in shards:
            out.write(f"===== shard {s.index}/{s.count}: {s.path.name} =====\n")
            log_path = s.path / "run.log"
            out.write(log_path.read_text(encoding="utf-8") if log_path.is_file() else "")
    log.info(
        "Merged {} shards of {} ({} folds, {} predictions) into {}",
        len(shards),
        config.name,
        len(shards[0].all_folds),
        len(predictions),
        run_dir,
    )
    evaluate(run_dir)
    return run_dir


def merge_shards(
    shards_root: Path, runs_root: Path = Path("runs"), *, partial: bool = False
) -> list[Path]:
    """Merge every complete group of shard runs under ``shards_root``.

    Every group is checked before anything is written; by default one bad group stops
    the merge. With ``partial`` the good groups are merged, the bad ones are logged, and
    ShardError is raised at the end (so a CI job still fails visibly).
    """
    groups = find_shards(shards_root)
    if not groups:
        msg = f"no shard runs ({SHARD_FILE}) under {shards_root}"
        raise ShardError(msg)
    good, bad = [], []
    for shards in groups.values():
        try:
            check_shards(shards)
            good.append(shards)
        except ShardError as exc:
            if not partial:
                raise
            log.error("Not merged: {}", exc)
            bad.append(str(exc))
    merged = [merge_group(shards, runs_root) for shards in good]
    if bad:
        msg = f"merged {len(merged)} runs; {len(bad)} incomplete or inconsistent: {bad}"
        raise ShardError(msg)
    return merged
