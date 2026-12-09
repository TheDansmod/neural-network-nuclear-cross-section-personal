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

"""Logging configuration: level names, verbosity steps, module filters, environment, CLI."""

from pathlib import Path

import pytest

from nn_nuclear_xs.cli import _parser, resolve_log_config
from nn_nuclear_xs.config.logs import (
    LogConfig,
    LogConfigError,
    level_from_verbosity,
    log_config_from_env,
    normalise_level,
    parse_module_levels,
)


@pytest.mark.parametrize(
    ("given", "expected"),
    [("debug", "DEBUG"), (" Info ", "INFO"), ("warn", "WARNING"), ("TRACE", "TRACE")],
)
def test_normalise_level(given: str, expected: str) -> None:
    """Level names are case-insensitive; WARN is an alias of WARNING."""
    assert normalise_level(given) == expected


def test_unknown_level_is_rejected_with_the_valid_choices() -> None:
    """A typo fails early and the message lists the valid levels."""
    with pytest.raises(LogConfigError, match="TRACE, DEBUG, INFO"):
        normalise_level("verbose")


@pytest.mark.parametrize(
    ("verbose", "quiet", "base", "expected"),
    [
        (0, 0, "INFO", "INFO"),
        (1, 0, "INFO", "DEBUG"),
        (2, 0, "INFO", "TRACE"),
        (5, 0, "INFO", "TRACE"),  # stops at the most verbose level
        (0, 1, "INFO", "WARNING"),
        (0, 2, "INFO", "ERROR"),
        (0, 9, "INFO", "ERROR"),  # stops at the quietest level
        (1, 0, "WARNING", "INFO"),  # steps from the configured level, not from INFO
    ],
)
def test_level_from_verbosity(verbose: int, quiet: int, base: str, expected: str) -> None:
    """-v and -q step along TRACE < DEBUG < INFO < WARNING < ERROR."""
    assert level_from_verbosity(verbose, quiet, base) == expected


def test_parse_module_levels() -> None:
    """Module filters parse into (module, LEVEL) pairs; empty items are ignored."""
    spec = "nn_nuclear_xs.physics=warning, nn_nuclear_xs.sources=DEBUG,"
    assert parse_module_levels(spec) == (
        ("nn_nuclear_xs.physics", "WARNING"),
        ("nn_nuclear_xs.sources", "DEBUG"),
    )


@pytest.mark.parametrize("spec", ["nn_nuclear_xs.physics", "=DEBUG", "a=NOPE"])
def test_malformed_module_levels_are_rejected(spec: str) -> None:
    """Missing '=', missing module or unknown level all raise."""
    with pytest.raises(LogConfigError):
        parse_module_levels(spec)


def test_log_config_defaults_and_normalisation() -> None:
    """Defaults: console INFO, file DEBUG; levels given in lower case are normalised."""
    default = LogConfig()
    assert (default.console_level, default.file_level, default.json) == ("INFO", "DEBUG", False)
    config = LogConfig(console_level="debug", module_levels=(("x", "warn"),))
    assert config.console_level == "DEBUG"
    assert config.module_levels == (("x", "WARNING"),)
    with pytest.raises(LogConfigError):
        LogConfig(file_level="loud")


def test_environment_overrides_defaults() -> None:
    """Every NNXS_LOG_* variable is applied; empty values are ignored."""
    env = {
        "NNXS_LOG_LEVEL": "warning",
        "NNXS_LOG_FILE_LEVEL": "TRACE",
        "NNXS_LOG_FILTER": "nn_nuclear_xs.physics=ERROR",
        "NNXS_LOG_JSON": "yes",
        "NNXS_LOG_DIR": "elsewhere",
        "NNXS_LOG_LIBRARY_LEVEL": "",
    }
    config = log_config_from_env(LogConfig(), env)
    assert config.console_level == "WARNING"
    assert config.file_level == "TRACE"
    assert config.module_levels == (("nn_nuclear_xs.physics", "ERROR"),)
    assert config.json is True
    assert config.log_dir == Path("elsewhere")
    assert config.library_level == "WARNING"  # empty variable -> default kept


def test_environment_with_invalid_boolean_is_rejected() -> None:
    """NNXS_LOG_JSON must be a recognisable boolean."""
    with pytest.raises(LogConfigError, match="NNXS_LOG_JSON"):
        log_config_from_env(LogConfig(), {"NNXS_LOG_JSON": "maybe"})


@pytest.mark.parametrize(
    ("argv", "env", "expected_console"),
    [
        (["build"], {}, "INFO"),
        (["build"], {"NNXS_LOG_LEVEL": "ERROR"}, "ERROR"),
        (["--log-level", "DEBUG", "build"], {"NNXS_LOG_LEVEL": "ERROR"}, "DEBUG"),  # CLI wins
        (["build", "--log-level", "trace"], {}, "TRACE"),  # option after the command
        (["-v", "build"], {}, "DEBUG"),
        (["build", "-vv"], {}, "TRACE"),
        (["-q", "build"], {}, "WARNING"),
        (["-v", "build"], {"NNXS_LOG_LEVEL": "WARNING"}, "INFO"),  # -v steps from env level
    ],
)
def test_cli_precedence(argv: list[str], env: dict[str, str], expected_console: str) -> None:
    """Command line > environment > defaults, wherever the options are placed."""
    args = _parser().parse_args(argv)
    assert resolve_log_config(args, LogConfig(), env).console_level == expected_console


def test_cli_file_level_filter_json_and_dir() -> None:
    """The remaining logging options reach the configuration."""
    argv = [
        "build",
        "--log-file-level",
        "info",
        "--log-filter",
        "nn_nuclear_xs.sources=TRACE",
        "--log-json",
        "--log-dir",
        "somewhere",
    ]
    config = resolve_log_config(_parser().parse_args(argv), LogConfig(), {})
    assert config.file_level == "INFO"
    assert config.module_levels == (("nn_nuclear_xs.sources", "TRACE"),)
    assert config.json is True
    assert config.log_dir == Path("somewhere")


def test_cli_rejects_level_and_verbosity_together() -> None:
    """--log-level and -v/-q are mutually exclusive (argparse exits with status 2)."""
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(["--log-level", "INFO", "-v", "build"])
    assert exc.value.code == 2
