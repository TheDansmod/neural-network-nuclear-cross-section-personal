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

"""Reproducible retrieval of pinned external files.

* ``download_file`` fetches one file over HTTPS and checks its SHA-256 against the
  committed lock file ``data/sources.lock.json`` (recording it on first download).
* ``sparse_git_checkout`` materialises selected directories of a git repository at an
  exact commit without downloading the rest of the repository.
"""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import requests
from loguru import logger as log

_CHUNK = 1 << 20


# danish doubt: shift these to a dedicated error module / file
# (answer: reasonable once there are more error types; tracked for the Phase 6 clean-up)
class ChecksumMismatchError(RuntimeError):
    """A file does not match the checksum recorded in the lock file."""


def sha256sum(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


class LockFile:
    """Mapping of relative path -> SHA-256, persisted as sorted JSON."""

    def __init__(self, path: Path) -> None:
        """Load the lock file (an absent file is an empty lock)."""
        self.path = path
        self.entries: dict[str, str] = (
            json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        )
        if not path.is_file():
            log.warning("Lock file {} not found: every checksum will be recorded anew", path)
        log.debug("Loaded {} checksums from {}", len(self.entries), path)

    def verify_or_record(self, key: str, file_path: Path) -> None:
        """Check ``file_path`` against the lock; record its hash if the key is new."""
        digest = sha256sum(file_path)
        expected = self.entries.get(key)
        if expected is None:
            # a new source: its checksum becomes part of the (committed) lock file
            log.info("Recording checksum for new source {}", key)
            self.entries[key] = digest
        elif expected != digest:
            msg = f"Checksum mismatch for {key}: expected {expected}, got {digest}"
            log.error("{} ({}); the source changed or the download is corrupt", msg, file_path)
            raise ChecksumMismatchError(msg)
        else:
            log.trace("Checksum verified for {} ({}...)", key, digest[:12])

    def save(self) -> None:
        """Write the lock file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(dict(sorted(self.entries.items())), indent=2) + "\n"
        self.path.write_text(text, encoding="utf-8")
        log.debug("Saved {} checksums to {}", len(self.entries), self.path)


def download_file(url: str, dest: Path, *, lock: LockFile, key: str, timeout_s: float) -> Path:
    """Download ``url`` to ``dest`` unless an identical (lock-verified) copy exists."""
    if dest.is_file():
        # cached: still verified, so a modified local copy is detected
        lock.verify_or_record(key, dest)
        log.debug("Using cached {}", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    # download to a temporary name and rename only after verification, so an interrupted
    # or corrupt download never looks like a valid cached file
    tmp = dest.with_name(dest.name + ".part")
    log.info("Downloading {}", url)
    n_bytes = 0
    try:
        with requests.get(url, stream=True, timeout=timeout_s) as response:
            response.raise_for_status()
            with tmp.open("wb") as fh:
                for block in response.iter_content(_CHUNK):
                    fh.write(block)
                    n_bytes += len(block)
        lock.verify_or_record(key, tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    log.debug("Saved {} ({:.1f} MB)", dest, n_bytes / 1e6)
    return dest


# danish doubt: shift these to a dedicated error module / file
# (answer: see ChecksumMismatchError above)
class GitError(RuntimeError):
    """A git command failed."""


def _git(*args: str, cwd: Path, probe: bool = False) -> str:
    """Run git in ``cwd``, confined to the repository at ``cwd`` itself.

    ``safe.directory`` is set for this one invocation only, because file systems that
    report a different owner (e.g. NTFS mounts) make git refuse to work in a new
    repository. The user's git configuration is not modified.

    ``GIT_CEILING_DIRECTORIES`` stops git's upward search at ``cwd``: if ``cwd/.git`` is
    missing or damaged (e.g. its empty ``refs/`` directory was pruned), git must fail
    instead of finding the *project's* repository above ``data/raw/`` and changing its
    remote or sparse-checkout settings (this happened once, 2026-12-10).

    ``probe=True``: a failure is expected and handled by the caller, so it is logged at
    DEBUG instead of ERROR (the exception is raised either way).
    """
    git = shutil.which("git")
    if git is None:
        msg = "git is required to fetch the EXFOR data"
        raise RuntimeError(msg)
    cmd = [git, "-c", f"safe.directory={cwd.resolve()}", *args]
    log.debug("Running git {} in {}", " ".join(args), cwd)
    env = os.environ | {"GIT_CEILING_DIRECTORIES": str(cwd.resolve().parent)}
    result = subprocess.run(  # noqa: S603 - fixed git executable, arguments built here
        cmd, cwd=cwd, env=env, check=False, capture_output=True, text=True
    )
    if result.returncode != 0:
        msg = f"git {' '.join(args)} failed in {cwd}: {result.stderr.strip()}"
        log.log("DEBUG" if probe else "ERROR", msg)
        raise GitError(msg)
    log.trace("git output: {}", result.stdout.strip())
    return result.stdout.strip()


def sparse_git_checkout(repo_url: str, commit: str, patterns: list[str], dest: Path) -> Path:
    """Check out only the paths matching ``patterns`` of ``repo_url`` at ``commit``.

    ``patterns`` are gitignore-style sparse-checkout patterns (e.g. ``/json/G*/``). A
    blob-less, depth-1 fetch of the exact commit followed by a single checkout transfers
    only the matching files (batched). Re-running is a no-op when ``dest`` already holds
    that commit.
    """
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".git").is_dir():
        try:
            head = _git("rev-parse", "HEAD", cwd=dest, probe=True)
        except GitError:
            # an interrupted earlier run, or a damaged .git (e.g. refs/ pruned): re-initialise
            # in place (keeps the objects already fetched) and fetch again
            log.warning("{} is not a valid git checkout; re-initialising it", dest)
            _git("init", "-q", cwd=dest)
            head = ""
        if head == commit:
            log.debug("{} already at {}", dest, commit[:12])
            return dest
        log.info("Updating {} to {}", dest, commit[:12])
    else:
        _git("init", "-q", cwd=dest)
    remotes = _git("remote", cwd=dest).split()
    _git("remote", "set-url" if "origin" in remotes else "add", "origin", repo_url, cwd=dest)
    _git("sparse-checkout", "set", "--no-cone", *patterns, cwd=dest)
    log.info("Fetching {} @ {} (patterns {})", repo_url, commit[:12], patterns)
    _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit, cwd=dest)
    _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
    head = _git("rev-parse", "HEAD", cwd=dest)
    if head != commit:
        msg = f"Checked out {head}, expected {commit}"
        log.error(msg)
        raise RuntimeError(msg)
    log.success("{} checked out at the pinned commit {}", dest, commit[:12])
    return dest
