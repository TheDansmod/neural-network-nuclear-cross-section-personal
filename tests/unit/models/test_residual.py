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

"""Phase 5.1 residual (error-correction) model: plan T5.1, T5.3, T5.7 and the bases.

T5.2 (log-linear interpolation of the TALYS base) is in test_talys_baseline.py.
"""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from nn_nuclear_xs.models.data import TrainingTable
from nn_nuclear_xs.models.residual import (
    BASE_COLUMN,
    PredictionsBase,
    ResidualEnsemble,
    ResidualMember,
    ResidualParams,
    StackedBase,
    export_base_predictions,
)
from nn_nuclear_xs.models.run_record import load_run_config
from nn_nuclear_xs.models.synthetic import FEATURES, SyntheticSpec, synthetic_table
from nn_nuclear_xs.models.training import make_model

SMALL = ResidualParams(
    hidden=[32, 32],
    dropout=0.0,
    learning_rate=1e-2,
    max_epochs=1500,
    patience=150,
    n_members=3,
    seed=1,
    base="talys:global",
)
ROOT = Path(__file__).parents[3]


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """One thread per test (tiny networks)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(previous)


def rows(n: int) -> np.ndarray:
    """All row positions of a table with n rows."""
    return np.arange(n, dtype=np.int64)


def with_base(table: TrainingTable, factor: float) -> TrainingTable:
    """Synthetic table whose base is the true sigma divided by ``factor``."""
    frame = table.frame.assign(**{BASE_COLUMN: table.frame["sigma_true_mb"] / factor})
    return TrainingTable(frame, table.feature_set, table.point_filter)


# ---- parameters ---------------------------------------------------------------------------


def test_params_are_validated() -> None:
    """Bad bases, negative penalties and a one-fold cross-fit are refused; unknown keys too."""
    with pytest.raises(ValueError, match="base must be"):
        ResidualParams(base="talys")
    with pytest.raises(ValueError, match="base must be"):
        ResidualParams(base="magic:x")
    with pytest.raises(ValueError, match=">= 0"):
        ResidualParams(residual_penalty=-1.0)
    with pytest.raises(ValueError, match="stack_k"):
        ResidualParams(stack_k=1)
    with pytest.raises(ValueError, match="unknown residual"):
        ResidualParams.from_dict({"bogus": 1})


def test_leaky_talys_base_is_refused() -> None:
    """The psfglobal n variants read experimental GDR fits: never a base (plan A.2-5)."""
    from nn_nuclear_xs.models.residual import PhysicsBase

    with pytest.raises(ValueError, match="leaky"):
        PhysicsBase("talys", "default")


# ---- T5.1: g = 0 reproduces the base ----------------------------------------------------


def test_zero_correction_reproduces_the_base_exactly() -> None:
    """T5.1: with the correction output set to 0, mu equals the (floored) base, 0 below S_n."""
    table = with_base(synthetic_table(SyntheticSpec(masses=(130.0, 150.0, 170.0)))[0], 1.0)
    member = ResidualMember(replace(SMALL, max_epochs=5, patience=5), FEATURES)
    member.fit(table, rows(len(table.frame)))
    assert member.network is not None
    last = list(member.network.children())[-1]
    assert isinstance(last, torch.nn.Linear)
    with torch.no_grad():
        last.weight[0].zero_()
        last.bias[0].zero_()
    frame = table.frame
    mu, sd = member.predict_frame(frame)
    expected = np.fmax(frame[BASE_COLUMN].to_numpy(), SMALL.base_floor_mb)
    np.testing.assert_allclose(mu, expected, rtol=1e-6)
    assert np.all(sd > 0)
    below = frame.head(4).assign(energy_mev=lambda f: f["target_s_n"] - 0.5)
    mu_below, sd_below = member.predict_frame(below)
    assert np.all(mu_below == 0.0)
    assert np.all(sd_below == 0.0)


def test_correction_is_bounded() -> None:
    """G is soft-clipped to |g| < max_log_correction."""
    member = ResidualMember(replace(SMALL, max_log_correction=2.0), FEATURES)
    h = torch.tensor([-1e3, -1.0, 0.0, 1.0, 1e3])
    g = member.correction(h)
    assert torch.all(g.abs() < 2.0 + 1e-6)
    assert g[2] == 0.0


# ---- the correction learns a known bias; T5.3 fallback ----------------------------------


@pytest.fixture(scope="module")
def biased() -> tuple[ResidualEnsemble, ResidualEnsemble]:
    """Ensembles on data 1.25 x the base (g_true = ln 1.25), without and with the NCP."""
    torch.set_num_threads(1)
    table = with_base(synthetic_table(SyntheticSpec(tau=0.03, prior_tau=0.05))[0], 1.25)
    plain = ResidualEnsemble(SMALL, FEATURES)
    plain.fit(table, rows(len(table.frame)))
    ncp = ResidualEnsemble(replace(SMALL, ncp_weight=1.0, ncp_noise=1.0), FEATURES)
    ncp.fit(table, rows(len(table.frame)))
    return plain, ncp


@pytest.mark.slow
def test_correction_learns_a_systematic_bias(
    biased: tuple[ResidualEnsemble, ResidualEnsemble],
) -> None:
    """Inside the training range the mixture is ~1.25 x base for new nuclei."""
    plain, _ = biased
    test = with_base(synthetic_table(SyntheticSpec(masses=(131.0, 151.0, 171.0), seed=7))[0], 1.25)
    pred = plain.predict_frame(test.frame)
    ratio = pred["pred_mb"].to_numpy() / test.frame[BASE_COLUMN].to_numpy()
    assert np.median(ratio) == pytest.approx(1.25, abs=0.05)


@pytest.mark.slow
def test_noise_contrastive_prior_falls_back_to_the_base_far_away(
    biased: tuple[ResidualEnsemble, ResidualEnsemble],
) -> None:
    """T5.3: far outside the training inputs, the NCP pulls g towards 0 (sigma -> base).

    Trained on A = 110-198; probed at A = 400 (x ~ 6 sd outside in A). Without the NCP the
    network extrapolates freely; with it |g| is small there while the in-range correction
    stays.
    """
    plain, ncp = biased

    def median_abs_g(ensemble: ResidualEnsemble, a: float) -> float:
        frame = with_base(synthetic_table(SyntheticSpec(masses=(a,), seed=3))[0], 1.0).frame
        members = [m for m in ensemble.members if isinstance(m, ResidualMember)]
        member_g = [m.log_correction(frame) for m in members]
        return float(np.median(np.abs(np.mean(member_g, axis=0))))

    inside = median_abs_g(ncp, 150.0)
    far = median_abs_g(ncp, 400.0)
    assert inside == pytest.approx(np.log(1.25), abs=0.08)
    assert far < 0.5 * inside
    assert far < median_abs_g(plain, 400.0) or median_abs_g(plain, 400.0) < 0.5 * inside


# ---- bases --------------------------------------------------------------------------------


class _NucleusMean:
    """A 'model' that memorises the mean sigma of each training nucleus."""

    def __init__(self) -> None:
        self.means: dict[str, float] = {}
        self.overall = 0.0

    def fit(self, table: TrainingTable, rows: np.ndarray) -> None:
        sub = table.frame.iloc[rows]
        self.means = sub.groupby("nucleus")["sigma_norm_mb"].mean().to_dict()
        self.overall = float(sub["sigma_norm_mb"].mean())

    def predict(self, table: TrainingTable, rows: np.ndarray) -> pd.DataFrame:
        nuclei = table.frame["nucleus"].iloc[rows]
        return pd.DataFrame({"pred_mb": [self.means.get(n, self.overall) for n in nuclei]})


def test_stacked_base_is_cross_fitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A memorising base never predicts a training nucleus from a model that saw it."""
    table, _ = synthetic_table(SyntheticSpec(masses=tuple(float(a) for a in range(120, 180, 6))))
    base = StackedBase(ROOT / "configs" / "gbt_core.toml", k=3, seed=1)
    monkeypatch.setattr(base, "_view", lambda t: t)
    monkeypatch.setattr(base, "_new_model", lambda _t: _NucleusMean())
    kept, values = base.training_base(table, rows(len(table.frame)))
    assert len(kept) == len(table.frame)
    own_means = table.frame.groupby("nucleus")["sigma_norm_mb"].transform("mean").to_numpy()
    assert not np.any(np.isclose(values, own_means))  # out-of-fold, not memorised
    test_base = base.test_base(table, rows(5))
    np.testing.assert_allclose(test_base, own_means[:5])  # the refit on all rows


def test_predictions_base_matches_fold_and_drops_rows_never_out_of_bag(tmp_path: Path) -> None:
    """Exported runs: the fold is found from the training nuclei; OOB for train, test for test."""
    table, _ = synthetic_table(SyntheticSpec(masses=(120.0, 130.0, 140.0, 150.0)))
    frame = table.frame.assign(row=np.arange(len(table.frame)))
    table = TrainingTable(frame, table.feature_set, table.point_filter)
    nuclei = sorted(frame["nucleus"].unique())
    run = tmp_path / "run"
    for i, held in enumerate(nuclei[:2]):
        fold_dir = run / "model" / f"f{i}"
        fold_dir.mkdir(parents=True)
        train = frame[frame["nucleus"] != held]
        oob = train[train["nucleus"] != nuclei[3]]  # nucleus 3 never out of bag
        oob.assign(pred_mb=oob["row"] * 1.0).to_parquet(fold_dir / "oob_predictions.parquet")
    test = frame[frame["nucleus"].isin(nuclei[:2])]
    test.assign(
        pred_mb=-test["row"] * 1.0, fold=np.where(test["nucleus"] == nuclei[0], "f0", "f1")
    ).to_parquet(run / "predictions.parquet")
    export = tmp_path / "base.parquet"
    export_base_predictions({("nucleus_kfold", 1): run}, export)
    base = PredictionsBase(export, seed=1)
    train_rows = np.flatnonzero(frame["nucleus"] != nuclei[1])
    kept, values = base.training_base(table, train_rows)
    assert base.fold == ("nucleus_kfold", "f1")
    assert set(frame["nucleus"].iloc[kept]) == set(nuclei) - {nuclei[1], nuclei[3]}
    np.testing.assert_allclose(values, frame["row"].iloc[kept].to_numpy())
    test_rows = np.flatnonzero(frame["nucleus"] == nuclei[1])
    np.testing.assert_allclose(base.test_base(table, test_rows), -frame["row"].iloc[test_rows])


# ---- shipped configurations ---------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "residual_talys_global",
        "residual_analytic",
        "residual_gbt",
        "residual_ensemble",
        "ablations/residual_talys_global_core",
        "ablations/residual_talys_global_ncp",
        "ablations/residual_talys_global_nopen",
        "ablations/residual_talys_global_lam1",
        "ablations/residual_talys_global_lam01",
        "ablations/residual_talys_global_beta05",
    ],
)
def test_shipped_residual_configs_parse(name: str) -> None:
    """Every residual config has valid parameters, 10 members and a non-leaky base."""
    config = load_run_config(ROOT / "configs" / f"{name}.toml")
    params = ResidualParams.from_dict({**config.model.params, "seed": config.seed})
    assert config.model.kind == "residual_ensemble"
    assert params.n_members == 10
    assert params.base.split(":")[1] not in {"default", "ld2", "ld3"}


@pytest.mark.data
def test_shipped_talys_residual_builds_on_real_data() -> None:
    """configs/residual_talys_global.toml -> a ResidualModel with the TALYS base (needs data)."""
    pytest.importorskip("pyarrow")
    talys = ROOT / "data" / "processed" / "talys" / "talys_xs.parquet"
    if not talys.is_file():
        pytest.skip("TALYS table not parsed")
    config = load_run_config(ROOT / "configs" / "residual_talys_global.toml")
    table, _ = synthetic_table(SyntheticSpec(masses=(120.0,)))
    model = make_model(config, table)
    assert type(model).__name__ == "ResidualModel"
