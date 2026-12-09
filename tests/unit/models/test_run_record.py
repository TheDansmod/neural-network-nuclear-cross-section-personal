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

"""Run configuration and record (T2.6); normalisation leakage check (T2.7)."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.datasets.photoneutron import compute_normalisation
from nn_nuclear_xs.models.normalisation_check import (
    fold_normalisation_report,
    fold_normalised_points,
    reproduces_build,
)
from nn_nuclear_xs.models.run_record import (
    REQUIRED_FILES,
    RunConfig,
    RunConfigError,
    create_run_dir,
    dump_toml,
    load_run_config,
    missing_files,
    run_config_from_dict,
)
from nn_nuclear_xs.models.splits import Fold

CONFIGS = Path(__file__).resolve().parents[3] / "configs"

# ---- T2.6 ---------------------------------------------------------------------------------


def test_config_round_trips(tmp_path: Path) -> None:
    """Writing and reading a config gives the same object, including model parameters."""
    raw = {
        "name": "demo",
        "seed": 3,
        "data": {"feature_set": "core+micro", "point_filter": "no_brems"},
        "split": {"scheme": "element_out", "k": 3},
        "model": {"kind": "smlo_sys", "params": {"width": 64, "lr": 1e-3, "act": "silu"}},
        "evaluation": {"n_boot": 500, "min_significance": 2, "plots": False},
    }
    config = run_config_from_dict(raw)
    assert config.evaluation.min_significance == 2.0  # int accepted for a float
    path = tmp_path / "c.toml"
    path.write_text(dump_toml(config))
    assert load_run_config(path) == config
    assert tomllib.loads(dump_toml(config))["model"]["params"]["act"] == "silu"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"name": "x", "data": {"featureset": "core"}}, "unknown key"),
        ({"name": "x", "lr": 0.1}, "unknown top-level"),
        ({"name": "x", "split": {"k": "5"}}, "expected int"),
        ({"name": "x", "seed": True}, "expected int"),
        ({"name": "x", "data": {"feature_set": "everything"}}, "feature_set"),
        ({"name": "x", "split": {"scheme": "random"}}, "split scheme"),
        ({"name": "a/b"}, "name"),
        ({"seed": 1}, "name"),
    ],
)
def test_invalid_configs_are_rejected(raw: dict[str, object], message: str) -> None:
    """Typos and wrong types fail on load instead of falling back to defaults."""
    with pytest.raises(RunConfigError, match=message):
        run_config_from_dict(raw)


def test_shipped_configs_are_valid() -> None:
    """Every run config loads; fold normalisation is on (leakage found in Phase 2).

    Leaky features are allowed only for the diagnostic thesis replica (plan 3.1), never
    for a model that is reported. ``configs/reports/`` holds report specs, not runs.
    """
    files = sorted(p for p in CONFIGS.rglob("*.toml") if "reports" not in p.parts)
    assert files
    for path in files:
        config = load_run_config(path)
        assert config.data.fold_normalisation, path.name
        if config.data.allow_leaky:
            assert config.model.kind == "thesis_mlp", path.name


def test_run_dir_and_completeness(tmp_path: Path) -> None:
    """The run directory starts with its config; completeness lists what is missing."""
    config = RunConfig(name="demo")
    first = create_run_dir(config, tmp_path)
    second = create_run_dir(config, tmp_path)  # same second: a distinct directory
    assert first != second
    assert load_run_config(first / "config.toml") == config
    assert set(missing_files(first)) == set(REQUIRED_FILES) - {"config.toml"}
    for name in REQUIRED_FILES:
        (first / name).touch()
    assert missing_files(first) == []


# ---- T2.7 ---------------------------------------------------------------------------------


def _dataset(
    nucleus: tuple[int, int], entry: str, group: str, source: str, value: float
) -> pd.DataFrame:
    z, a = nucleus
    e = np.linspace(10.0, 14.0, 5)
    return pd.DataFrame(
        {
            "z": z,
            "a": a,
            "nucleus": f"{z}-{a}",
            "dataset_id": f"{entry}-002-0",
            "entry": entry,
            "norm_group": group,
            "source_class": source,
            "energy_mev": e,
            "sigma_mb": value,
            "d_sigma_mb": 0.02 * value,
            "norm_factor": 1.0,
            "norm_factor_rel_unc": 0.0,
            "norm_status": "",
            "sigma_norm_mb": value,
            "d_sigma_norm_mb": 0.02 * value,
        }
    )


@pytest.fixture
def two_nuclei() -> pd.DataFrame:
    """Group G measured three times against LCS: ratios 1.1 (A), 1.2 and 1.3 (both B)."""
    a, b = (62, 148), (62, 150)
    return pd.concat(
        [
            _dataset(a, "L0001", "(LCS)|LCS", "LCS", 100.0),
            _dataset(b, "L0002", "(LCS)|LCS", "LCS", 100.0),
            _dataset(a, "M0001", "(G)|BREMS", "BREMS", 110.0),
            _dataset(b, "M0002", "(G)|BREMS", "BREMS", 120.0),
            _dataset(b, "M0003", "(G)|BREMS", "BREMS", 130.0),
        ],
        ignore_index=True,
    )


def _fold(test: str) -> Fold:
    return Fold(
        f"without_{test}", np.array([], dtype=np.int64), np.array([], dtype=np.int64), (test,)
    )


def test_reproduces_build(two_nuclei: pd.DataFrame) -> None:
    """The recomputation equals the stored factors, and a changed table is detected."""
    config = DataConfig()
    stored = compute_normalisation(two_nuclei, config).group_factors
    assert reproduces_build(two_nuclei, stored, config)
    assert not reproduces_build(two_nuclei, stored.assign(factor=stored["factor"] * 1.01), config)


def test_report_flags_changed_and_switched_factors(two_nuclei: pd.DataFrame) -> None:
    """T2.7: both kinds of change are flagged.

    Removing A shifts G's factor by -3.9 % (> 1 %); removing B leaves one experiment, so
    the factor is no longer applied.
    """
    report = fold_normalisation_report(
        two_nuclei, [_fold("62-148"), _fold("62-150")], DataConfig()
    ).set_index(["fold", "norm_group"])
    full = 1 / 1.2
    assert report.loc[("without_62-148", "(G)|BREMS"), "factor_full"] == pytest.approx(full)
    expected = np.exp(-(np.log(1.2) + np.log(1.3)) / 2) / full - 1
    assert report.loc[("without_62-148", "(G)|BREMS"), "rel_change"] == pytest.approx(expected)
    assert report.loc[("without_62-148", "(G)|BREMS"), "flagged"]
    switched = report.loc[("without_62-150", "(G)|BREMS")]
    assert switched["usable_full"]
    assert not switched["usable_fold"]
    assert switched["flagged"]


def test_fold_normalised_points_use_fold_factors(two_nuclei: pd.DataFrame) -> None:
    """Without nucleus B, G is not applied: its points keep their measured values."""
    out = fold_normalised_points(two_nuclei, _fold("62-150"), DataConfig())
    g = out[out["norm_group"] == "(G)|BREMS"]
    assert (g["norm_status"] == "unnormalised").all()
    assert np.allclose(g["sigma_norm_mb"], g["sigma_mb"])
    lcs = out[out["source_class"] == "LCS"]
    assert (lcs["norm_status"] == "reference").all()
