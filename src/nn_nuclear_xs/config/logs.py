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

"""Logging configuration (no side effects at import time).

The configuration is an immutable dataclass. Where its values come from, in order of
precedence (highest first):

1. command-line options (``nnxs --log-level DEBUG ...``, ``-v``/``-q``), applied in
   :mod:`nn_nuclear_xs.cli` with :meth:`LogConfig.with_overrides`;
2. environment variables (``NNXS_LOG_*``, see :func:`log_config_from_env`);
3. the defaults below.

The meaning of each level in this project is documented in ``docs/logging.md``:
TRACE (per point/row), DEBUG (per nucleus/data set decisions with numbers), INFO (stage
start/end, counts, key decisions), SUCCESS (a stage finished *and* its checks passed),
WARNING (recoverable anomaly or fallback), ERROR (about to fail).
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

# Levels known to loguru, from most to least verbose. The numbers are loguru's own
# severities (TRACE=5, DEBUG=10, INFO=20, SUCCESS=25, WARNING=30, ERROR=40, CRITICAL=50).
LOG_LEVELS: tuple[str, ...] = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")
LEVEL_NUMBERS: dict[str, int] = {
    "TRACE": 5,
    "DEBUG": 10,
    "INFO": 20,
    "SUCCESS": 25,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}

# Levels that -v/-q step through, starting from INFO (SUCCESS and CRITICAL are skipped:
# "-q" should hide progress but keep warnings, which SUCCESS would not do).
VERBOSITY_LADDER: tuple[str, ...] = ("TRACE", "DEBUG", "INFO", "WARNING", "ERROR")

# Environment variables read by log_config_from_env.
ENV_CONSOLE_LEVEL = "NNXS_LOG_LEVEL"
ENV_FILE_LEVEL = "NNXS_LOG_FILE_LEVEL"
ENV_MODULE_FILTER = "NNXS_LOG_FILTER"
ENV_JSON = "NNXS_LOG_JSON"
ENV_LOG_DIR = "NNXS_LOG_DIR"
ENV_LIBRARY_LEVEL = "NNXS_LOG_LIBRARY_LEVEL"

_TRUE_STRINGS = frozenset({"1", "true", "yes", "y", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "n", "off", ""})


class LogConfigError(ValueError):
    """An invalid logging setting (unknown level name, malformed module filter, ...)."""


def normalise_level(level: str) -> str:
    """Return the upper-case loguru level name, or raise :class:`LogConfigError`.

    Accepts any capitalisation (``"debug"`` -> ``"DEBUG"``) and the common alias
    ``"WARN"`` for ``"WARNING"``.
    """
    name = level.strip().upper()
    if name == "WARN":
        name = "WARNING"
    if name not in LEVEL_NUMBERS:
        msg = f"unknown log level {level!r}; choose one of {', '.join(LOG_LEVELS)}"
        raise LogConfigError(msg)
    return name


def level_from_verbosity(verbose: int, quiet: int, base: str = "INFO") -> str:
    """Level obtained by stepping ``verbose`` places down and ``quiet`` places up from ``base``.

    ``-v`` -> DEBUG, ``-vv`` -> TRACE, ``-q`` -> WARNING, ``-qq`` -> ERROR (from INFO).
    Steps beyond either end of the ladder stop at that end.
    """
    start = VERBOSITY_LADDER.index(normalise_level(base))
    index = min(max(start - verbose + quiet, 0), len(VERBOSITY_LADDER) - 1)
    return VERBOSITY_LADDER[index]


def parse_module_levels(spec: str) -> tuple[tuple[str, str], ...]:
    """Parse ``"pkg.mod=LEVEL,other=LEVEL"`` into ``(("pkg.mod", "LEVEL"), ...)``.

    Module names are dotted Python module paths; a record matches a module when its
    logger name equals it or starts with it followed by a dot (loguru's rule). Empty
    items are ignored, so trailing commas are harmless.
    """
    items: list[tuple[str, str]] = []
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            continue
        module, sep, level = item.partition("=")
        if not sep or not module.strip():
            msg = f"malformed module log level {item!r}; expected 'module=LEVEL'"
            raise LogConfigError(msg)
        items.append((module.strip(), normalise_level(level)))
    return tuple(items)


def _parse_bool(value: str, name: str) -> bool:
    text = value.strip().lower()
    if text in _TRUE_STRINGS:
        return True
    if text in _FALSE_STRINGS:
        return False
    msg = f"{name}={value!r} is not a boolean (use 1/0, true/false, yes/no)"
    raise LogConfigError(msg)


@dataclass(frozen=True)
class LogConfig:
    """Config for the loguru logs. Folders are created by ``setup_logging``, never here.

    Attributes:
        log_dir: directory of the log files.
        log_file_name: human-readable log file (inside ``log_dir``).
        json_file_name: machine-readable JSON-lines log (inside ``log_dir``), written only
            when ``json`` is true.
        console_level: minimum level printed to the terminal.
        file_level: minimum level written to the log file(s); independent of the console,
            so the file can keep DEBUG detail while the terminal shows INFO.
        json: also write one JSON object per record (``loguru``'s ``serialize=True``).
        module_levels: per-module overrides, e.g. ``(("nn_nuclear_xs.physics", "WARNING"),)``.
            They apply to the console and the files, and can raise or lower the level.
        library_level: level for third-party libraries that use the standard ``logging``
            module (optuna, matplotlib, urllib3, ...), which is routed through loguru.

    """

    log_dir: Path = Path("logs")
    log_file_name: str = "nn_nuclear_xs.log"
    json_file_name: str = "nn_nuclear_xs.jsonl"
    console_level: str = "INFO"
    file_level: str = "DEBUG"
    json: bool = False
    module_levels: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    library_level: str = "WARNING"

    def __post_init__(self) -> None:
        """Normalise and validate the level names (fail early, with a clear message)."""
        # frozen dataclass: object.__setattr__ is the documented way to normalise fields
        object.__setattr__(self, "console_level", normalise_level(self.console_level))
        object.__setattr__(self, "file_level", normalise_level(self.file_level))
        object.__setattr__(self, "library_level", normalise_level(self.library_level))
        object.__setattr__(
            self,
            "module_levels",
            tuple((module, normalise_level(level)) for module, level in self.module_levels),
        )

    @property
    def human_readable_log_file(self) -> Path:
        """Path of the human-readable log file."""
        return self.log_dir / self.log_file_name

    @property
    def json_log_file(self) -> Path:
        """Path of the JSON-lines log file."""
        return self.log_dir / self.json_file_name

    def with_overrides(  # noqa: PLR0913 - keyword-only, one argument per field
        self,
        *,
        console_level: str | None = None,
        file_level: str | None = None,
        json: bool | None = None,
        module_levels: tuple[tuple[str, str], ...] | None = None,
        log_dir: Path | None = None,
        library_level: str | None = None,
    ) -> "LogConfig":
        """Return a copy with every argument that is not ``None`` replaced."""
        changes: dict[str, object] = {
            "console_level": console_level,
            "file_level": file_level,
            "json": json,
            "module_levels": module_levels,
            "log_dir": log_dir,
            "library_level": library_level,
        }
        return replace(self, **{k: v for k, v in changes.items() if v is not None})


def log_config_from_env(base: LogConfig, env: Mapping[str, str] | None = None) -> LogConfig:
    """Apply the ``NNXS_LOG_*`` environment variables on top of ``base``.

    ===========================  =============================================
    ``NNXS_LOG_LEVEL``           console level (e.g. ``DEBUG``)
    ``NNXS_LOG_FILE_LEVEL``      file level
    ``NNXS_LOG_FILTER``          per-module levels, ``mod=LEVEL,mod2=LEVEL``
    ``NNXS_LOG_JSON``            ``1`` to also write the JSON-lines log
    ``NNXS_LOG_DIR``             directory of the log files
    ``NNXS_LOG_LIBRARY_LEVEL``   level of third-party ``logging`` output
    ===========================  =============================================

    ``env`` defaults to ``os.environ``; tests pass a plain dict.
    """
    source = os.environ if env is None else env

    def get(name: str) -> str | None:
        value = source.get(name)
        return value if value is not None and value.strip() != "" else None

    filter_spec = get(ENV_MODULE_FILTER)
    json_flag = get(ENV_JSON)
    log_dir = get(ENV_LOG_DIR)
    return base.with_overrides(
        console_level=get(ENV_CONSOLE_LEVEL),
        file_level=get(ENV_FILE_LEVEL),
        json=_parse_bool(json_flag, ENV_JSON) if json_flag is not None else None,
        module_levels=parse_module_levels(filter_spec) if filter_spec is not None else None,
        log_dir=Path(log_dir) if log_dir is not None else None,
        library_level=get(ENV_LIBRARY_LEVEL),
    )
