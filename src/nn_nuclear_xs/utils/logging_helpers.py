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

"""Small helpers that keep log messages uniform across the pipeline.

* :func:`log_stage` marks the start and end of a named step, with elapsed time and peak
  memory, and puts ``stage=<name>`` into every record logged inside it;
* :func:`log_df_summary` describes a table (rows, columns, missing values, ranges);
* :func:`log_counts_transition` reports how many items a filtering step kept;
* :func:`format_count` writes integers with thousands separators.

They only log; they never change data.
"""

import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import pandas as pd
from loguru import logger as log


def format_count(n: int) -> str:
    """``14561`` -> ``"14,561"`` (easier to read in logs)."""
    return f"{n:,}"


def peak_memory_mb() -> float | None:
    """Peak resident memory of this process in MB (``None`` where unavailable, e.g. Windows).

    ``ru_maxrss`` is in kilobytes on Linux and in bytes on macOS.
    """
    try:
        import resource  # noqa: PLC0415 - POSIX only; imported lazily for Windows
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0 * 1024.0) if sys.platform == "darwin" else peak / 1024.0


@contextmanager
def log_stage(name: str, **context: object) -> Iterator[None]:
    """Log the start and end of a step and bind ``stage=name`` (plus ``context``).

    Example::

        with log_stage("build.selection"):
            ...  # every record in here carries [stage=build.selection]

    On an exception the failure is logged at ERROR (with the elapsed time) and the
    exception is re-raised unchanged; the traceback itself is logged by the caller.
    """
    start = time.perf_counter()
    # depth=2 attributes the records to the caller of the ``with`` statement, not to this
    # generator: the frames in between are this function and contextlib's __enter__/__exit__
    caller = log.opt(depth=2)
    with log.contextualize(stage=name, **context):
        caller.info("Started {}", name)
        try:
            yield
        except Exception:
            caller.error("Failed {} after {:.2f} s", name, time.perf_counter() - start)
            raise
        memory = peak_memory_mb()
        caller.info(
            "Finished {} in {:.2f} s{}",
            name,
            time.perf_counter() - start,
            f" (peak memory {memory:.0f} MB)" if memory is not None else "",
        )


def log_df_summary(
    frame: pd.DataFrame,
    name: str,
    *,
    level: str = "DEBUG",
    key_columns: Sequence[str] = (),
) -> None:
    """Log rows, columns and missing values of ``frame``; ranges of ``key_columns``.

    Nothing is computed when ``level`` is filtered out (the message is built lazily).
    """

    def describe() -> str:
        missing = int(frame.isna().sum().sum())
        parts = [
            (
                f"{name}: {format_count(len(frame))} rows x {frame.shape[1]} columns, "
                f"{format_count(missing)} missing values"
            )
        ]
        for column in key_columns:
            if column not in frame.columns:
                parts.append(f"{column}: absent")
                continue
            series = frame[column]
            if pd.api.types.is_numeric_dtype(series) and series.notna().any():
                parts.append(f"{column} in [{series.min():.4g}, {series.max():.4g}]")
            else:
                parts.append(f"{column}: {series.nunique()} distinct")
        return "; ".join(parts)

    log.opt(lazy=True, depth=1).log(level, "{}", describe)


def log_counts_transition(
    before: int, after: int, what: str, reason: str, *, level: str = "INFO"
) -> None:
    """Log ``"<reason>: 63,643 -> 14,561 <what> (removed 49,082)"``."""
    log.opt(depth=1).log(
        level,
        "{}: {} -> {} {} (removed {})",
        reason,
        format_count(before),
        format_count(after),
        what,
        format_count(before - after),
    )
