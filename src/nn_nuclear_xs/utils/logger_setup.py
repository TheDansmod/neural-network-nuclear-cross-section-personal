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

"""Set up loguru sinks: a rich console, a human-readable file and an optional JSON file.

Nothing happens at import time. :func:`setup_logging` is called once by the CLI (and
by the test configuration); calling it again replaces the sinks it added before, so
records are never duplicated.

How a record travels:

* project code logs with ``from loguru import logger as log`` and ``log.info(...)``;
* third-party libraries that use the standard ``logging`` module are routed into loguru
  by :class:`InterceptHandler`, at ``LogConfig.library_level`` and above;
* every sink applies the configured minimum level and the per-module overrides
  (``LogConfig.module_levels``) through a loguru *filter dict*.

Context added with ``log.contextualize(stage=..., nucleus=...)`` (see
:mod:`nn_nuclear_xs.utils.logging_helpers`) is shown in square brackets in the console
and the text file, and as fields of ``record.extra`` in the JSON file.
"""

import contextlib
import logging
import site
import sys
from typing import TYPE_CHECKING, Any

from loguru import logger
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.traceback import Traceback

from nn_nuclear_xs.config.logs import LEVEL_NUMBERS, LogConfig

if TYPE_CHECKING:
    from loguru import Message, Record

# Third-party loggers that are set explicitly to ``LogConfig.library_level`` (all other
# standard-library loggers inherit the root level, which is set to the same value).
LIBRARY_LOGGERS: tuple[str, ...] = (
    "matplotlib",
    "optuna",
    "torch",
    "urllib3",
    "requests",
    "pandera",
    "riplpy",
    "filelock",
    "fsspec",
)

# Width of the console when stdout is not a terminal (e.g. redirected to a file or CI):
# rich would otherwise wrap at 80 columns, which breaks long messages into fragments.
NON_TTY_CONSOLE_WIDTH = 160

# Limits for local variables shown in rich tracebacks, so a DataFrame or array in a
# failing frame does not flood the terminal.
TRACEBACK_LOCALS_MAX_LENGTH = 10
TRACEBACK_LOCALS_MAX_STRING = 120

# Handler ids added by setup_logging; removed again on the next call (idempotency).
_HANDLER_IDS: list[int] = []

# Format of the human-readable file. ``extra[_ctx]`` is filled by _context_patch below.
_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | "
    "{extra[_ctx]}{message}\n{exception}"
)


class InterceptHandler(logging.Handler):
    """Forward records of the standard ``logging`` module to loguru.

    Libraries such as optuna or urllib3 log through ``logging``; without this handler
    their messages would bypass our sinks (and our files).
    """

    def emit(self, record: logging.LogRecord) -> None:
        """Re-emit ``record`` through loguru, preserving its level and call site."""
        level: str | int
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # walk back to the frame that called logging, so loguru reports the library's
        # module/function/line rather than this handler
        frame, depth = logging.currentframe(), 0
        while frame and (depth == 0 or frame.f_code.co_filename == logging.__file__):
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def _context_string(extra: dict[str, Any]) -> str:
    """``"[fold=2 stage=build] "`` from the bound context ('' when there is none).

    Keys starting with an underscore are internal and not shown.
    """
    items = [f"{key}={value}" for key, value in sorted(extra.items()) if not key.startswith("_")]
    return f"[{' '.join(items)}] " if items else ""


def _context_patch(record: "Record") -> None:
    """Patcher run once per record: store the rendered context in ``extra['_ctx']``."""
    record["extra"]["_ctx"] = _context_string(record["extra"])


def _filter_spec(level: str, config: LogConfig) -> tuple[int, dict[str | None, str | int]]:
    """Minimum level number for a sink and the loguru filter dict implementing overrides.

    A loguru sink drops records below its own ``level`` *before* the filter runs, so the
    sink level must be the lowest level that any module override asks for; the filter
    dict then applies the default level (key ``""``) and the overrides per module.
    """
    levels = [level, *(module_level for _, module_level in config.module_levels)]
    minimum = min(LEVEL_NUMBERS[name] for name in levels)
    spec: dict[str | None, str | int] = {"": level}
    spec.update(dict(config.module_levels))
    return minimum, spec


def add_console_logging(config: LogConfig) -> int:
    """Add the rich console sink (stdout); returns its loguru handler id."""
    width = None if sys.stdout.isatty() else NON_TTY_CONSOLE_WIDTH
    # file=None: rich resolves sys.stdout at write time, so pytest's capture works
    console = Console(stderr=False, width=width)
    rich_handler = RichHandler(
        console=console,
        rich_tracebacks=True,
        tracebacks_show_locals=True,
        show_time=True,
        show_level=True,
        show_path=True,
        markup=True,
    )

    def rich_sink(message: "Message") -> None:
        record = message.record
        loguru_exc = record["exception"]
        # The message itself is escaped: square brackets in data (lists, the context
        # prefix) must not be interpreted as rich markup. Only the function name is styled.
        text = (
            f"[blue]{escape(record['function'])}[/blue] {escape(record['extra'].get('_ctx', ''))}"
        )
        text += escape(record["message"])
        log_record = logging.LogRecord(
            name=record["name"] or "",
            level=record["level"].no,
            pathname=record["file"].path,
            lineno=record["line"],
            msg=text,
            args=(),
            exc_info=None,
        )
        # loguru-only levels (TRACE, SUCCESS) are unknown to `logging`; set the name directly
        log_record.levelname = record["level"].name
        rich_handler.emit(log_record)

        # render the traceback separately, with limited locals
        if loguru_exc and loguru_exc.type and loguru_exc.value:
            traceback = Traceback.from_exception(
                loguru_exc.type,
                loguru_exc.value,
                loguru_exc.traceback,
                show_locals=True,
                width=console.width,
                locals_max_length=TRACEBACK_LOCALS_MAX_LENGTH,
                locals_max_string=TRACEBACK_LOCALS_MAX_STRING,
                suppress=site.getsitepackages(),  # hide frames inside installed packages
            )
            console.print(traceback)

    minimum, spec = _filter_spec(config.console_level, config)
    return logger.add(
        rich_sink,
        level=minimum,
        filter=spec,
        diagnose=False,  # rich renders the traceback
        backtrace=False,
        enqueue=False,
        format="{message}",  # rich adds time/level/path columns itself
        colorize=False,
    )


def add_file_logs(config: LogConfig) -> list[int]:
    """Add the human-readable file sink (and the JSON-lines sink if enabled)."""
    config.log_dir.mkdir(parents=True, exist_ok=True)
    minimum, spec = _filter_spec(config.file_level, config)
    ids = [
        logger.add(
            sink=config.human_readable_log_file,
            level=minimum,
            filter=spec,
            format=_FILE_FORMAT,
            colorize=False,
            serialize=False,
            backtrace=True,
            diagnose=True,  # variable values in tracebacks: useful when a build fails
            enqueue=False,  # synchronous: the file is complete when a command returns
            encoding="utf-8",
        )
    ]
    if config.json:
        ids.append(
            logger.add(
                sink=config.json_log_file,
                level=minimum,
                filter=spec,
                serialize=True,  # one JSON object per line, context in record.extra
                backtrace=False,
                diagnose=False,
                enqueue=False,
                encoding="utf-8",
            )
        )
    return ids


def set_library_log_levels(level: str) -> None:
    """Route the standard ``logging`` module into loguru at ``level`` and above."""
    numeric = LEVEL_NUMBERS[level]
    logging.basicConfig(handlers=[InterceptHandler()], level=numeric, force=True)
    for name in LIBRARY_LOGGERS:
        logging.getLogger(name).setLevel(numeric)


def reset_logging() -> None:
    """Remove the sinks added by :func:`setup_logging` (leaves foreign sinks alone)."""
    while _HANDLER_IDS:
        with contextlib.suppress(ValueError):  # already removed elsewhere
            logger.remove(_HANDLER_IDS.pop())


def setup_logging(config: LogConfig | None = None, *, console: bool = True) -> list[int]:
    """Configure all sinks from ``config`` (defaults: ``LogConfig()``).

    Args:
        config: the logging configuration; the CLI passes one that already includes the
            environment variables and command-line options.
        console: add the terminal sink (tests may switch it off).

    Returns:
        The loguru handler ids that were added.

    """
    config = config or LogConfig()
    # loguru starts with one stderr handler (id 0); remove it so output is not doubled.
    # It is already gone if setup_logging ran before (e.g. in tests).
    with contextlib.suppress(ValueError):
        logger.remove(0)
    reset_logging()

    logger.configure(patcher=_context_patch)
    if console:
        _HANDLER_IDS.append(add_console_logging(config))
    _HANDLER_IDS.extend(add_file_logs(config))
    set_library_log_levels(config.library_level)

    logger.debug(
        "Logging configured: console={} file={} ({}) json={} module overrides={} libraries={}",
        config.console_level if console else "off",
        config.file_level,
        config.human_readable_log_file,
        config.json_log_file if config.json else "off",
        dict(config.module_levels) or "none",
        config.library_level,
    )
    return list(_HANDLER_IDS)
