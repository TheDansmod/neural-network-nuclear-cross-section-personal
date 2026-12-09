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

"""Sharded cross-validation: shard selection and merging (models.shards)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.models import shards as shards_mod
from nn_nuclear_xs.models.shards import ShardError, find_shards, merge_shards
from nn_nuclear_xs.models.splits import Fold
from nn_nuclear_xs.models.training import (
    SHARD_FILE,
    SHARD_PREDICTIONS,
    parse_shard,
    select_shard,
)

ROOT = Path(__file__).resolve().parents[3]
FOLDS = [f"fold{i}" for i in range(5)]


def test_parse_shard() -> None:
    """I/N with 0 <= I < N; anything else is rejected."""
    assert parse_shard("0/4") == (0, 4)
    assert parse_shard("3/4") == (3, 4)
    for bad in ("4/4", "-1/3", "1", "a/b", "1/0"):
        with pytest.raises(ValueError, match="shard"):
            parse_shard(bad)


def test_select_shard_is_a_round_robin_partition() -> None:
    """Every fold lands in exactly one shard; an empty shard is an error."""
    empty = np.array([], dtype=np.int64)
    folds = [Fold(name, empty, empty, ()) for name in FOLDS]
    picked = [f.name for i in range(3) for f in select_shard(folds, i, 3)]
    assert sorted(picked) == sorted(FOLDS)
    assert [f.name for f in select_shard(folds, 1, 3)] == ["fold1", "fold4"]
    with pytest.raises(ValueError, match="empty"):
        select_shard(folds, 5, 6)


def _write_shard(
    root: Path,
    index: int,
    count: int,
    folds: list[str],
    *,
    commit: str = "abc",
    config: str = "bbnn_ensemble",
) -> Path:
    run = root / f"run_{config}_shard{index}of{count}"
    run.mkdir(parents=True)
    shutil.copy(ROOT / "configs" / f"{config}.toml", run / "config.toml")
    (run / SHARD_FILE).write_text(
        json.dumps({"index": index, "count": count, "folds": folds, "all_folds": FOLDS})
    )
    prov = {"git_commit": commit, "data_manifest_sha256": "d", "seed": 1, "platform": "p"}
    (run / "provenance.json").write_text(json.dumps(prov))
    (run / "run.log").write_text(f"log of shard {index}\n")
    rows = [
        {"fold": f, "nucleus": f"n{f}{j}", "pred_mb": float(10 * FOLDS.index(f) + j)}
        for f in folds
        for j in range(3)
    ]
    pd.DataFrame(rows).to_parquet(run / SHARD_PREDICTIONS)
    for f in folds:
        (run / "model" / f).mkdir(parents=True)
        (run / "model" / f / "marker.txt").write_text(f)
    return run


@pytest.fixture
def no_evaluate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the evaluation (it needs real prediction columns; tested on real data)."""
    monkeypatch.setattr(shards_mod, "evaluate", lambda _run_dir: None)


def test_merge_restores_unsharded_order_and_files(tmp_path: Path, no_evaluate: None) -> None:  # noqa: ARG001
    """Predictions in all_folds order, model dirs copied, provenance lists the shards."""
    _write_shard(tmp_path / "s", 1, 2, ["fold1", "fold3"])
    _write_shard(tmp_path / "s", 0, 2, ["fold0", "fold2", "fold4"])
    (run_dir,) = merge_shards(tmp_path / "s", tmp_path / "runs")
    pred = pd.read_parquet(run_dir / "predictions.parquet")
    assert list(dict.fromkeys(pred["fold"])) == FOLDS
    assert pred["pred_mb"].tolist() == [10 * i + j for i in range(5) for j in range(3)]
    assert sorted(p.name for p in (run_dir / "model").iterdir()) == FOLDS
    assert (run_dir / "model" / "fold3" / "marker.txt").read_text() == "fold3"
    prov = json.loads((run_dir / "provenance.json").read_text())
    assert [s["index"] for s in prov["shards"]] == [0, 1]
    log_text = (run_dir / "run.log").read_text()
    assert log_text.index("log of shard 0") < log_text.index("log of shard 1")
    assert (run_dir / "config.toml").is_file()


@pytest.mark.parametrize(
    ("shards", "message"),
    [
        ([(0, 2, ["fold0", "fold2", "fold4"])], "need shards 0..1"),
        ([(0, 2, ["fold0", "fold2"]), (1, 2, ["fold1", "fold3"])], "folds fitted"),
        ([(0, 2, ["fold0", "fold1", "fold2", "fold4"]), (1, 2, ["fold1", "fold3"])], "folds"),
    ],
)
def test_incomplete_sets_are_refused(
    tmp_path: Path, shards: list[tuple[int, int, list[str]]], message: str
) -> None:
    """A missing shard, a missing fold or a fold fitted twice stops the merge."""
    for index, count, folds in shards:
        _write_shard(tmp_path / "s", index, count, folds)
    with pytest.raises(ShardError, match=message):
        merge_shards(tmp_path / "s", tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_shards_of_different_code_are_refused(tmp_path: Path) -> None:
    """Shards made from different git commits are not merged."""
    _write_shard(tmp_path / "s", 0, 2, ["fold0", "fold2", "fold4"], commit="abc")
    _write_shard(tmp_path / "s", 1, 2, ["fold1", "fold3"], commit="def")
    with pytest.raises(ShardError, match="git_commit"):
        merge_shards(tmp_path / "s", tmp_path / "runs")


def test_groups_by_config_and_partial_merge(tmp_path: Path, no_evaluate: None) -> None:  # noqa: ARG001
    """Two configs form two groups; with partial, the complete one is still merged."""
    _write_shard(tmp_path / "s", 0, 2, ["fold0", "fold2", "fold4"])
    _write_shard(tmp_path / "s", 1, 2, ["fold1", "fold3"])
    _write_shard(tmp_path / "s", 0, 2, ["fold0", "fold2", "fold4"], config="bbnn_laplace")
    assert len(find_shards(tmp_path / "s")) == 2
    with pytest.raises(ShardError, match="merged 1 runs; 1 incomplete"):
        merge_shards(tmp_path / "s", tmp_path / "runs", partial=True)
    assert len(list((tmp_path / "runs").iterdir())) == 1


def test_no_shards_is_an_error(tmp_path: Path) -> None:
    """An empty directory is reported, not silently accepted."""
    (tmp_path / "s").mkdir()
    with pytest.raises(ShardError, match="no shard runs"):
        merge_shards(tmp_path / "s", tmp_path / "runs")
