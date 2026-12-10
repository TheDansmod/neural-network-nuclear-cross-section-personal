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

"""Generic pytest fixtures, shared by unit and integration tests.

Logging during the test session uses the project defaults (console INFO, file DEBUG in
``logs/``), so a failing test's captured output looks like a real run. Tests that
reconfigure logging use the ``restore_logging`` fixture to put this back afterwards.
"""

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from loguru import logger

from nn_nuclear_xs.config.logs import LogConfig
from nn_nuclear_xs.utils.logger_setup import setup_logging

if TYPE_CHECKING:
    from loguru import Record

# the test session logs to a temporary directory, not the project's logs/ (Phase 6 logging audit)
TEST_LOG_CONFIG = LogConfig(log_dir=Path(tempfile.mkdtemp(prefix="nnxs-test-logs-")))
setup_logging(TEST_LOG_CONFIG)


@pytest.fixture
def log_records() -> Iterator[list["Record"]]:
    """Capture every loguru record (TRACE and above) emitted during the test.

    Each item is loguru's record dict: ``record["level"].name``, ``record["message"]``,
    ``record["extra"]`` (bound context), ``record["name"]`` (module), ...
    """
    records: list[Record] = []
    handler_id = logger.add(lambda message: records.append(message.record), level="TRACE")
    yield records
    logger.remove(handler_id)


@pytest.fixture
def restore_logging() -> Iterator[None]:
    """Re-apply the session's logging set-up after a test that changed it."""
    yield
    setup_logging(TEST_LOG_CONFIG)
