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

"""Zip the git-ignored but useful content (data, TALYS runs, CV runs, ...) for a release.

What goes in and what never does: see ``nn_nuclear_xs.utils.release_archive``.

Examples::

    uv run python scripts/make_release_archive.py                 # default groups -> dist/
    uv run python scripts/make_release_archive.py --per-group     # one zip per group
    uv run python scripts/make_release_archive.py --groups data,talys --with-plots
    uv run python scripts/make_release_archive.py --list          # sizes only, no zip

Restore: ``unzip -o dist/nnxs-artifacts-<date>-<commit>.zip -d .`` at the repository root.
Upload: ``gh release create <tag> dist/nnxs-artifacts-*.zip`` (each file must be < 2 GiB).
"""

import argparse
from pathlib import Path

from nn_nuclear_xs.utils.release_archive import (
    DEFAULT_GROUPS,
    GROUPS,
    iter_group_files,
    make_release_archives,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Parse the options and write the archive(s), or list the group sizes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--groups",
        default=",".join(DEFAULT_GROUPS),
        help=f"comma-separated, from {', '.join(GROUPS)} (default: {','.join(DEFAULT_GROUPS)})",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist", help="default: dist/")
    parser.add_argument("--with-plots", action="store_true", help="include runs/*/plots")
    parser.add_argument("--per-group", action="store_true", help="one zip per group")
    parser.add_argument("--list", action="store_true", help="print group sizes and exit")
    args = parser.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if args.list:
        for group in groups:
            files = list(iter_group_files(ROOT, group, with_plots=args.with_plots))
            size = sum(f.stat().st_size for f in files)
            gib = size / 1024**3
            print(f"{group:12s} {len(files):8d} files {gib:8.2f} GiB  {GROUPS[group].reason}")
        return
    for path in make_release_archives(
        ROOT, args.out_dir, groups, with_plots=args.with_plots, per_group=args.per_group
    ):
        print(path)


if __name__ == "__main__":
    main()
