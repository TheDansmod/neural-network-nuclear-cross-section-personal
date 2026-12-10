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

"""Zip the useful content that git does not track, for a GitHub release asset.

Everything below is git-ignored because it is fetched or generated, but some of it takes
hours to regenerate (the TALYS batch took ~14 h, the nested tuning ~6 h). The archive
keeps paths relative to the repository root, so ``unzip <file> -d <repo>`` restores it.

**Groups** (:data:`GROUPS`); the default set is everything except ``legacy``:

* ``data``: ``data/raw`` (fetched EXFOR, RIPL-4, ...), ``data/interim``, ``data/processed``
  (built tables and reports). Fetching needs network access and the IAEA servers.
* ``talys``: ``talys_runs/``, the TALYS-2.2 decks and outputs (~14 h on 6 cores).
* ``runs``: ``runs/``, every cross-validation run (predictions, metrics, models, logs).
  Plots are left out unless ``with_plots``: ``nnxs evaluate <run>`` redraws them.
* ``predictions``: ``predictions/``, the final grid predictions and their checks.
* ``logs``: ``logs/``, the logs of the runs (what ran when, with which result).
* ``legacy`` (opt-in): ``talys_inputs/``, the 2026-11-29 decks and outputs that predate
  the Phase 1 fixes (the ld3/ld4/ld6 runs there never ran; plan D1).

**Never included:** virtual environments and caches, ``docs/sources/`` (the thesis,
the manuals and the papers are kept out of git on purpose; a public release would publish
them),
and ``data/danish_thoughts.md`` (personal notes). These are outside every group.

Inside the archive, ``RELEASE_MANIFEST.tsv`` lists every file with its size and
SHA-256, and ``RELEASE_INFO.json`` records the git commit, the groups and the totals.
GitHub limits a release asset to 2 GiB; an archive above that is reported, and
``per_group`` writes one archive per group instead.
"""

import hashlib
import json
import subprocess
import zipfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger as log

from nn_nuclear_xs.utils.logging_helpers import format_count


@dataclass(frozen=True)
class Group:
    """Directories archived together, and why they are worth keeping."""

    paths: tuple[str, ...]
    reason: str


GROUPS: dict[str, Group] = {
    "data": Group(
        ("data/raw", "data/interim", "data/processed"),
        "fetched sources and built tables (nnxs fetch / nnxs build)",
    ),
    "talys": Group(("talys_runs",), "TALYS-2.2 decks and outputs (~14 h on 6 cores)"),
    "runs": Group(("runs",), "cross-validation runs (hours each; tuning ~6 h)"),
    "predictions": Group(("predictions",), "final grid predictions and checks"),
    "logs": Group(("logs",), "logs of the runs"),
    "legacy": Group(("talys_inputs",), "pre-Phase-1 TALYS decks and outputs (2026-11-29)"),
}
DEFAULT_GROUPS: tuple[str, ...] = ("data", "talys", "runs", "predictions", "logs")
# GitHub's limit for one release asset
MAX_ASSET_BYTES = 2 * 1024**3
EXCLUDED_DIRS = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".hypothesis", ".venv"})
EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})
# already compressed: stored, not deflated again (saves time, not space)
STORED_SUFFIXES = frozenset({".parquet", ".pt", ".png", ".zip", ".gz", ".xz", ".zst", ".npz"})
MANIFEST_NAME = "RELEASE_MANIFEST.tsv"
INFO_NAME = "RELEASE_INFO.json"


def iter_group_files(root: Path, group: str, *, with_plots: bool = False) -> Iterator[Path]:
    """Files of ``group`` under ``root`` (sorted; caches and, for runs, plots excluded)."""
    if group not in GROUPS:
        msg = f"unknown group {group!r}; choose from {sorted(GROUPS)}"
        raise KeyError(msg)
    for rel in GROUPS[group].paths:
        base = root / rel
        if not base.exists():
            log.warning("{}: {} does not exist, skipped", group, rel)
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            parts = path.relative_to(root).parts
            if EXCLUDED_DIRS & set(parts) or path.suffix in EXCLUDED_SUFFIXES:
                continue
            if group == "runs" and not with_plots and "plots" in parts[2:]:
                continue
            yield path


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def git_state(root: Path) -> dict[str, str | bool]:
    """Commit, branch and whether the tracked files have uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603 - fixed git arguments
            ["git", "-C", str(root), *args],  # noqa: S607 - git from PATH
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "branch": "unknown", "dirty": True}


def write_archive(
    root: Path, out: Path, groups: Sequence[str], *, with_plots: bool = False
) -> dict[str, object]:
    """Write one zip of ``groups``; returns the info that is also stored inside it."""
    files = [(g, p) for g in groups for p in iter_group_files(root, g, with_plots=with_plots)]
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = ["path\tgroup\tbytes\tsha256"]
    total = 0
    log.info("Archiving {} files ({}) into {}", format_count(len(files)), ", ".join(groups), out)
    with zipfile.ZipFile(out, "w", allowZip64=True) as archive:
        for i, (group, path) in enumerate(files, start=1):
            rel = path.relative_to(root).as_posix()
            size = path.stat().st_size
            method = zipfile.ZIP_STORED if path.suffix in STORED_SUFFIXES else zipfile.ZIP_DEFLATED
            archive.write(path, rel, compress_type=method, compresslevel=6)
            manifest.append(f"{rel}\t{group}\t{size}\t{sha256(path)}")
            total += size
            if i % 5000 == 0:
                log.info("  {} of {} files", format_count(i), format_count(len(files)))
        info: dict[str, object] = {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git": git_state(root),
            "groups": {g: GROUPS[g].reason for g in groups},
            "with_plots": with_plots,
            "n_files": len(files),
            "uncompressed_bytes": total,
            "restore": "unzip -o <this file> -d <repository root>",
        }
        archive.writestr(MANIFEST_NAME, "\n".join(manifest) + "\n")
        archive.writestr(INFO_NAME, json.dumps(info, indent=2) + "\n")
    size = out.stat().st_size
    info["archive_bytes"] = size
    log.success(
        "Wrote {}: {} files, {:.2f} GiB -> {:.2f} GiB",
        out,
        format_count(len(files)),
        total / 1024**3,
        size / 1024**3,
    )
    if size > MAX_ASSET_BYTES:
        log.warning(
            "{} is {:.2f} GiB, above GitHub's 2 GiB limit per release asset: use --per-group "
            "or fewer groups",
            out.name,
            size / 1024**3,
        )
    return info


def make_release_archives(
    root: Path,
    out_dir: Path,
    groups: Iterable[str] = DEFAULT_GROUPS,
    *,
    with_plots: bool = False,
    per_group: bool = False,
) -> list[Path]:
    """Write ``nnxs-artifacts-<date>-<commit>[-<group>].zip`` into ``out_dir``."""
    chosen = list(dict.fromkeys(groups))
    unknown = sorted(set(chosen) - set(GROUPS))
    if unknown:
        msg = f"unknown group(s) {unknown}; choose from {sorted(GROUPS)}"
        raise KeyError(msg)
    commit = str(git_state(root)["commit"])[:7]
    stem = f"nnxs-artifacts-{datetime.now(UTC):%Y%m%d}-{commit}"
    if not per_group:
        out = out_dir / f"{stem}.zip"
        write_archive(root, out, chosen, with_plots=with_plots)
        return [out]
    outs = []
    for group in chosen:
        out = out_dir / f"{stem}-{group}.zip"
        write_archive(root, out, [group], with_plots=with_plots)
        outs.append(out)
    return outs
