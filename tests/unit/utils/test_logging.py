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

"""Logging set-up, helpers and CLI behaviour (plan Phase 0, tests T0.1-T0.9)."""

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
from loguru import logger

from nn_nuclear_xs import cli, pipeline
from nn_nuclear_xs.config.logs import LogConfig
from nn_nuclear_xs.datasets.photoneutron import log_reason_counts
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.physics.thresholds import separation_energies
from nn_nuclear_xs.sources.download import LockFile
from nn_nuclear_xs.utils.logger_setup import setup_logging
from nn_nuclear_xs.utils.logging_helpers import (
    format_count,
    log_counts_transition,
    log_df_summary,
    log_stage,
    peak_memory_mb,
)

if TYPE_CHECKING:
    from loguru import Record

Records = list["Record"]


def _messages(records: Records, level: str | None = None) -> list[str]:
    return [r["message"] for r in records if level is None or r["level"].name == level]


def _file_config(tmp_path: Path, **kwargs: Any) -> LogConfig:  # noqa: ANN401 - test helper
    return LogConfig(log_dir=tmp_path, **kwargs)


# ---- T0.1: the capture fixture itself ------------------------------------------------------


def test_log_records_fixture_captures_all_levels(log_records: Records) -> None:
    """The fixture sees TRACE to ERROR, with level names and messages."""
    logger.trace("t")
    logger.success("s")
    logger.error("e")
    assert [(r["level"].name, r["message"]) for r in log_records] == [
        ("TRACE", "t"),
        ("SUCCESS", "s"),
        ("ERROR", "e"),
    ]


# ---- T0.4: no side effects at import -----------------------------------------------------------


def test_importing_the_package_adds_no_handler_and_creates_no_directory(tmp_path: Path) -> None:
    """Importing every module leaves loguru's default handler alone and writes nothing."""
    code = (
        "import importlib, pkgutil, warnings\n"
        "warnings.simplefilter('ignore')\n"
        "import nn_nuclear_xs\n"
        "from loguru import logger\n"
        "before = len(logger._core.handlers)\n"
        "for m in pkgutil.walk_packages(nn_nuclear_xs.__path__, 'nn_nuclear_xs.'):\n"
        "    importlib.import_module(m.name)\n"
        "print(before, len(logger._core.handlers))\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["1", "1"]  # only loguru's own default stderr handler
    assert list(tmp_path.iterdir()) == []  # no logs/ or data/ created


# ---- T0.5 and sink behaviour ------------------------------------------------------------------


@pytest.mark.usefixtures("restore_logging")
def test_setup_is_idempotent(tmp_path: Path) -> None:
    """Calling setup_logging twice does not duplicate lines in the file."""
    config = _file_config(tmp_path)
    setup_logging(config, console=False)
    setup_logging(config, console=False)
    logger.info("exactly once")
    text = config.human_readable_log_file.read_text(encoding="utf-8")
    assert text.count("exactly once") == 1


@pytest.mark.usefixtures("restore_logging")
def test_file_level_is_independent_of_console(tmp_path: Path) -> None:
    """The file keeps its own level: here INFO, so DEBUG is not written."""
    config = _file_config(tmp_path, file_level="INFO", console_level="TRACE")
    setup_logging(config, console=False)
    logger.debug("hidden detail")
    logger.info("visible progress")
    text = config.human_readable_log_file.read_text(encoding="utf-8")
    assert "visible progress" in text
    assert "hidden detail" not in text


@pytest.mark.usefixtures("restore_logging")
def test_module_filter_silences_one_package_only(tmp_path: Path) -> None:
    """T0.3: physics=ERROR hides physics TRACE records but not those of sources."""
    config = _file_config(
        tmp_path, file_level="TRACE", module_levels=(("nn_nuclear_xs.physics", "ERROR"),)
    )
    setup_logging(config, console=False)
    separation_energies({}, Nuclide(62, 149))  # logs "No mass excess" at TRACE (physics)
    LockFile(tmp_path / "absent.json")  # logs at DEBUG/WARNING (sources)
    text = config.human_readable_log_file.read_text(encoding="utf-8")
    assert "No mass excess" not in text
    assert "Loaded 0 checksums" in text

    # without the filter the physics record is written
    unfiltered = _file_config(tmp_path / "b", file_level="TRACE")
    setup_logging(unfiltered, console=False)
    separation_energies({}, Nuclide(62, 149))
    assert "No mass excess" in unfiltered.human_readable_log_file.read_text(encoding="utf-8")


@pytest.mark.usefixtures("restore_logging")
def test_module_filter_can_lower_the_level_for_one_package(tmp_path: Path) -> None:
    """sources=DEBUG adds DEBUG detail of sources even though the file level is WARNING."""
    config = _file_config(
        tmp_path, file_level="WARNING", module_levels=(("nn_nuclear_xs.sources", "DEBUG"),)
    )
    setup_logging(config, console=False)
    LockFile(tmp_path / "absent.json")
    logger.info("info from the test module")
    text = config.human_readable_log_file.read_text(encoding="utf-8")
    assert "Loaded 0 checksums" in text
    assert "info from the test module" not in text


@pytest.mark.usefixtures("restore_logging")
def test_json_log_carries_context(tmp_path: Path) -> None:
    """T0.8: JSON lines parse and carry the bound stage; the text file shows it too."""
    config = _file_config(tmp_path, json=True)
    setup_logging(config, console=False)
    with log_stage("demo", fold=3):
        logger.info("inside")
    lines = config.json_log_file.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line)["record"] for line in lines]
    inside = next(r for r in records if r["message"] == "inside")
    assert inside["extra"]["stage"] == "demo"
    assert inside["extra"]["fold"] == 3
    text = config.human_readable_log_file.read_text(encoding="utf-8")
    assert "[fold=3 stage=demo] inside" in text


@pytest.mark.usefixtures("restore_logging")
def test_standard_logging_of_libraries_is_routed_at_library_level(tmp_path: Path) -> None:
    """Library records from `logging` reach the file at WARNING and above only."""
    config = _file_config(tmp_path)
    setup_logging(config, console=False)
    logging.getLogger("optuna").info("library chatter")
    logging.getLogger("optuna").warning("library warning")
    text = config.human_readable_log_file.read_text(encoding="utf-8")
    assert "library warning" in text
    assert "library chatter" not in text


@pytest.mark.usefixtures("restore_logging")
def test_console_prints_brackets_literally(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Square brackets in data are not taken as rich markup (they used to vanish)."""
    setup_logging(_file_config(tmp_path, console_level="INFO"))
    logger.info("list [1, 2] and [bold]not bold[/bold]")
    out = capsys.readouterr().out
    assert "[1, 2]" in out
    assert "[bold]not bold[/bold]" in out


# ---- helpers ------------------------------------------------------------------------------------


def test_log_stage_reports_start_end_and_context(log_records: Records) -> None:
    """Start and end at INFO, elapsed time, stage bound to inner records, caller as source."""
    with log_stage("unit.stage", nucleus="Sm-149"):
        logger.debug("work")
    infos = _messages(log_records, "INFO")
    assert infos[0] == "Started unit.stage"
    assert infos[1].startswith("Finished unit.stage in ")
    work = next(r for r in log_records if r["message"] == "work")
    public = {k: v for k, v in work["extra"].items() if not k.startswith("_")}  # _ctx: rendered
    assert public == {"stage": "unit.stage", "nucleus": "Sm-149"}
    # the stage records point at this test function, not at the helper
    assert log_records[0]["function"] == "test_log_stage_reports_start_end_and_context"


def test_log_stage_logs_failure_and_reraises(log_records: Records) -> None:
    """An exception is logged at ERROR with the stage name and propagates unchanged."""
    msg = "boom"
    with pytest.raises(ValueError, match="boom"), log_stage("unit.fail"):
        raise ValueError(msg)
    errors = _messages(log_records, "ERROR")
    assert len(errors) == 1
    assert errors[0].startswith("Failed unit.fail after ")


def test_log_df_summary(log_records: Records) -> None:
    """Rows, columns, missing values and ranges of the key columns."""
    frame = pd.DataFrame({"e": [1.0, 2.5, None], "label": ["a", "b", "a"]})
    log_df_summary(frame, "demo", key_columns=("e", "label", "absent"))
    (message,) = _messages(log_records, "DEBUG")
    assert message.startswith("demo: 3 rows x 2 columns, 1 missing values")
    assert "e in [1, 2.5]" in message
    assert "label: 2 distinct" in message
    assert "absent: absent" in message


def test_log_df_summary_is_lazy_when_level_is_filtered() -> None:
    """At a level no sink accepts (TRACE here), the summary is never computed."""

    class Exploding(pd.DataFrame):
        def isna(self) -> pd.DataFrame:
            raise AssertionError

    log_df_summary(Exploding({"x": [1]}), "never", level="TRACE")  # must not raise


def test_count_helpers(log_records: Records) -> None:
    """Thousands separators and the before/after message."""
    assert format_count(1234567) == "1,234,567"
    log_counts_transition(63643, 14561, "points", "selection")
    assert _messages(log_records) == ["selection: 63,643 -> 14,561 points (removed 49,082)"]


def test_peak_memory_is_positive_on_posix() -> None:
    """Peak memory is reported in MB (None only where `resource` is missing)."""
    peak = peak_memory_mb()
    assert peak is None or peak > 1.0


def test_reason_counts_add_up(log_records: Records) -> None:
    """T0.7 (unit): every reason is logged once with its count; counts sum to the total."""
    reasons = pd.Series(["", "below S_n threshold", "", "above maximum energy", "", ""])
    log_reason_counts(reasons, level="INFO", title="Drop reasons")
    lines = _messages(log_records, "INFO")
    assert lines[0] == "Drop reasons (6 points):"
    counts = {line.split(maxsplit=1)[1]: int(line.split()[0]) for line in lines[1:]}
    assert counts == {"(kept)": 4, "below S_n threshold": 1, "above maximum energy": 1}
    assert sum(counts.values()) == len(reasons)


# ---- T0.2 / T0.9: the command line --------------------------------------------------------------


@pytest.mark.usefixtures("restore_logging")
def test_cli_level_controls_console(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """T0.2: WARNING hides INFO; -v shows DEBUG; the CLI flag beats the environment."""
    common = ["--log-dir", str(tmp_path)]
    assert cli.main(["--log-level", "WARNING", "misc", *common], env={}) == 0
    assert "Nothing to explore" not in capsys.readouterr().out

    assert cli.main(["-v", "misc", *common], env={}) == 0
    out = capsys.readouterr().out
    assert "Nothing to explore" in out
    assert "Logging configured" in out  # a DEBUG record

    env = {"NNXS_LOG_LEVEL": "ERROR"}
    assert cli.main(["misc", *common], env=env) == 0
    assert "Nothing to explore" not in capsys.readouterr().out
    assert cli.main(["--log-level", "INFO", "misc", *common], env=env) == 0
    assert "Nothing to explore" in capsys.readouterr().out


@pytest.mark.usefixtures("restore_logging")
def test_cli_invalid_environment_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A malformed NNXS_LOG_FILTER exits with status 2 and a message on stderr."""
    status = cli.main(["misc", "--log-dir", str(tmp_path)], env={"NNXS_LOG_FILTER": "nonsense"})
    assert status == 2
    assert "expected 'module=LEVEL'" in capsys.readouterr().err


@pytest.mark.usefixtures("restore_logging")
def test_cli_failure_logs_stage_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_records: Records
) -> None:
    """T0.9: a failing stage logs ERROR with its name; the command exits with status 1."""

    def broken(_config: object) -> None:
        msg = "simulated parse failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(pipeline, "_build_exfor", broken)
    # the log_records sink survives main()'s set-up: setup_logging only replaces its own sinks
    status = cli.main(["build", "--log-dir", str(tmp_path), "-q"], env={})
    assert status == 1
    errors = [r for r in log_records if r["level"].name == "ERROR"]
    assert any(
        r["message"].startswith("Failed build.exfor") and r["extra"]["stage"] == "build.exfor"
        for r in errors
    )
    assert any(r["message"] == "Command build failed" for r in errors)
