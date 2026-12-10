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

"""Run configuration (TOML) and the run record: everything needed to reproduce a result.

A run directory ``runs/<UTC timestamp>_<name>/`` contains:

=========================  ====================================================
``config.toml``            the resolved configuration (round-trips exactly)
``provenance.json``        git commit and dirty flag, checksums of the data and
                           TALYS manifests, seeds, Python and package versions
``run.log``                the full DEBUG log of the run
``predictions.parquet``    out-of-fold predictions, one row per (fold, point)
``metrics_per_nucleus.csv``  metrics per (nucleus, window)
``metrics_summary.csv``    medians/means over nuclei with bootstrap intervals
``plots/``                 standard plots
``model/``                 fitted model(s) (format chosen by the model)
=========================  ====================================================

Configs are frozen dataclasses. Unknown keys and wrong types are rejected on load, so a
typo cannot silently fall back to a default.
"""

import hashlib
import json
import platform
import shutil
import subprocess
import tomllib
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

from loguru import logger as log

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.models.data import FEATURE_SETS, POINT_FILTERS
from nn_nuclear_xs.models.splits import SCHEMES

RUNS_DIR = Path("runs")
REQUIRED_FILES = (
    "config.toml",
    "provenance.json",
    "run.log",
    "predictions.parquet",
    "metrics_per_nucleus.csv",
    "metrics_summary.csv",
)


class RunConfigError(ValueError):
    """An invalid run configuration."""


@dataclass(frozen=True)
class DataSelection:
    """Which points and features a model sees."""

    feature_set: str = "core"
    point_filter: str = "all"
    allow_leaky: bool = False
    # recompute the facility normalisation without each fold's test nuclei (plan 2.2).
    # Default True: `nnxs normalisation-check` (2026-12-08) found that removing a fold's
    # test nuclei moves applied factors by up to 16 % in every nucleus k-fold fold, so the
    # stored targets carry information from held-out nuclei.
    fold_normalisation: bool = True
    # Which target nuclei to train and evaluate on, by proton number. The default keeps
    # everything that was built (Z = 40-83, config/data.Scope). Narrow it here (e.g.
    # lanthanides only: 57-71). To go *beyond* the built range, widen
    # config/data.Scope (z_min, z_max) and run `nnxs fetch && nnxs build` first. The
    # physics limits of that scope: below Z ~ 40 (gamma,p) competes noticeably with
    # (gamma,n) (lower Coulomb barrier), and above Z = 83 photofission competes; the
    # (gamma,n) target definition and features assume neither matters.
    z_min: int = 0
    z_max: int = 200
    # Ablations (plan 3.2). ``train_filter``: a point filter applied to the *training*
    # rows of each fold only (e.g. "no_brems"), so the model is still scored on every
    # held-out point of ``point_filter`` and stays comparable with the reference.
    # ``train_on_raw``: train on the published, un-normalised cross sections
    # (facility normalisation off); the held-out targets stay normalised.
    train_filter: str = ""
    train_on_raw: bool = False


@dataclass(frozen=True)
class SplitConfig:
    """Outer cross-validation scheme (see models/splits.py)."""

    scheme: str = "nucleus_kfold"
    k: int = 5


@dataclass(frozen=True)
class ModelConfig:
    """Model kind and its parameters (interpreted by the model)."""

    kind: str = "smlo_sys"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationConfig:
    """Metric and plot settings."""

    n_boot: int = 10_000
    min_significance: float = 2.0
    plots: bool = True


@dataclass(frozen=True)
class RunConfig:
    """A complete, validated run configuration."""

    name: str
    seed: int = 0
    data: DataSelection = field(default_factory=DataSelection)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        """Check the names against the registries (fail early)."""
        checks = [
            (self.data.feature_set in FEATURE_SETS, f"feature_set {self.data.feature_set!r}"),
            (self.data.point_filter in POINT_FILTERS, f"point_filter {self.data.point_filter!r}"),
            (
                self.data.train_filter in {"", *POINT_FILTERS},
                f"train_filter {self.data.train_filter!r}",
            ),
            (self.split.scheme in SCHEMES, f"split scheme {self.split.scheme!r}"),
            (self.split.k >= 2, f"k = {self.split.k} (need at least 2)"),  # noqa: PLR2004
            (self.data.z_min <= self.data.z_max, f"z range {self.data.z_min}-{self.data.z_max}"),
            (self.evaluation.n_boot >= 100, f"n_boot = {self.evaluation.n_boot}"),  # noqa: PLR2004
            (bool(self.name) and "/" not in self.name, f"name {self.name!r}"),
        ]
        bad = [what for ok, what in checks if not ok]
        if bad:
            msg = f"invalid run configuration: {', '.join(bad)}"
            raise RunConfigError(msg)


_SECTIONS: dict[str, type] = {
    "data": DataSelection,
    "split": SplitConfig,
    "model": ModelConfig,
    "evaluation": EvaluationConfig,
}


def _typed(cls: Any, values: dict[str, Any], where: str) -> Any:  # noqa: ANN401
    """Build a section dataclass, rejecting unknown keys and wrong scalar types."""
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        msg = f"unknown key(s) in [{where}]: {unknown}"
        raise RunConfigError(msg)
    defaults = cls()
    for key, value in values.items():
        expected = type(getattr(defaults, key))
        if expected is float and isinstance(value, int) and not isinstance(value, bool):
            values[key] = float(value)
        elif not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
            msg = f"[{where}] {key} = {value!r}: expected {expected.__name__}"
            raise RunConfigError(msg)
    return cls(**values)


def run_config_from_dict(raw: dict[str, Any]) -> RunConfig:
    """Validate a parsed TOML document into a :class:`RunConfig`."""
    top = {k: v for k, v in raw.items() if k not in _SECTIONS}
    unknown = sorted(set(top) - {"name", "seed"})
    if unknown:
        msg = f"unknown top-level key(s): {unknown}"
        raise RunConfigError(msg)
    if not isinstance(top.get("name"), str):
        msg = "name (a string) is required"
        raise RunConfigError(msg)
    seed = top.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        msg = f"seed = {seed!r}: expected int"
        raise RunConfigError(msg)
    sections = {key: _typed(cls, dict(raw.get(key, {})), key) for key, cls in _SECTIONS.items()}
    return RunConfig(name=top["name"], seed=seed, **sections)


def load_run_config(path: Path) -> RunConfig:
    """Read and validate a run configuration file."""
    with path.open("rb") as fh:
        return run_config_from_dict(tomllib.load(fh))


def _toml_value(value: Any) -> str:  # noqa: ANN401 - TOML scalars and lists
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # a JSON string is a valid TOML basic string
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    msg = f"cannot write {value!r} to TOML"
    raise TypeError(msg)


def dump_toml(config: RunConfig) -> str:
    """Write a :class:`RunConfig` as TOML (sections; ``model.params`` as a sub-table)."""
    data = asdict(config)
    lines = [f"name = {_toml_value(data['name'])}", f"seed = {_toml_value(data['seed'])}"]
    for section in _SECTIONS:
        values = data[section]
        nested = {k: v for k, v in values.items() if isinstance(v, dict)}
        lines += ["", f"[{section}]"]
        lines += [f"{k} = {_toml_value(v)}" for k, v in values.items() if k not in nested]
        for key, table in nested.items():
            lines += ["", f"[{section}.{key}]"]
            lines += [f"{k} = {_toml_value(v)}" for k, v in table.items()]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    trust = f"safe.directory={Path.cwd().resolve()}"  # read-only; see pipeline._git_revision
    result = subprocess.run(  # noqa: S603 - fixed executable, arguments built here
        [git, "-c", trust, *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def provenance(
    config: RunConfig, data_config: DataConfig, seed_state: dict[str, Any]
) -> dict[str, Any]:
    """Everything that identifies the inputs and the code of a run."""
    manifest = data_config.paths.processed / "manifest.json"
    talys_manifest = data_config.paths.processed / "talys" / "talys_manifest.json"
    status = _git("status", "--porcelain")
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "data_manifest_sha256": _sha256(manifest),
        "data_counts": json.loads(manifest.read_text())["counts"] if manifest.is_file() else None,
        "talys_manifest_sha256": _sha256(talys_manifest),
        "seed": config.seed,
        "seed_state": seed_state,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": dict(sorted({d.metadata["Name"]: d.version for d in distributions()}.items())),
    }


def create_run_dir(config: RunConfig, root: Path = RUNS_DIR, label: str | None = None) -> Path:
    """Make ``<root>/<UTC timestamp>_<name>[_<label>]/`` and write ``config.toml`` into it.

    ``label`` only changes the directory name (e.g. ``shard0of4``), not the config.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = f"{stamp}_{config.name}" + (f"_{label}" if label else "")
    run_dir = root / base
    suffix = 1
    while run_dir.exists():  # two runs in the same second
        run_dir = root / f"{base}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    (run_dir / "config.toml").write_text(dump_toml(config), encoding="utf-8")
    log.info("Run directory {}", run_dir)
    return run_dir


def missing_files(run_dir: Path) -> list[str]:
    """List the required files that a run directory lacks (empty when complete)."""
    return [name for name in REQUIRED_FILES if not (run_dir / name).is_file()]
