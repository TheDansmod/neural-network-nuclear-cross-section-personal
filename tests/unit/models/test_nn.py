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

"""The Phase 3 models on toy data: BB-NN (T3.1-T3.7), tuning (T3.6), GBT, thesis MLP."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from nn_nuclear_xs.models.data import FeatureSet, TrainingTable, drop_feature_groups
from nn_nuclear_xs.models.gbt import GBTModel, GBTParams
from nn_nuclear_xs.models.hpo import ThesisReplica, TunedBBNN, score
from nn_nuclear_xs.models.nn import (
    BBNNModel,
    BBNNParams,
    ThesisMLP,
    ThesisParams,
    balanced_chi2,
    nucleus_weights,
    resolve_device,
    split_validation_nuclei,
)

TOY_COLUMNS = ("energy_mev", "e_minus_sn", "target_a", "target_s_n")


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """Run each test on one thread: these toy networks are far faster without threading."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(previous)


def lorentzian_mb(energy: np.ndarray, a: int) -> np.ndarray:
    """A GDR-like toy cross section: 300 mb Lorentzian at the Berman-Fultz centroid."""
    e0 = 31.2 * a ** (-1 / 3) + 20.6 * a ** (-1 / 6)
    width = 4.5
    return 300.0 * energy**2 * width**2 / ((energy**2 - e0**2) ** 2 + energy**2 * width**2)


def toy_table(n_nuclei: int = 12, n_points: int = 30, seed: int = 0) -> TrainingTable:
    """Nuclei A = 130, 134, ... with Lorentzian data from S_n to 22 MeV (5 % errors)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_nuclei):
        a = 130 + 4 * i
        s_n = 8.0 - 0.02 * (a - 140)
        energy = np.linspace(s_n + 0.1, 22.0, n_points)
        sigma = lorentzian_mb(energy, a)
        dy = 0.05 * sigma + 1.0
        rows.append(
            pd.DataFrame(
                {
                    "nucleus": f"60-{a}",
                    "z": 60,
                    "a": a,
                    "energy_mev": energy,
                    "target_s_n": s_n,
                    "e_minus_sn": energy - s_n,
                    "target_a": float(a),
                    "sigma_norm_mb": sigma + rng.normal(0.0, 0.2 * dy),
                    "dy": dy,
                }
            )
        )
    frame = pd.concat(rows, ignore_index=True)
    return TrainingTable(frame, FeatureSet("toy", TOY_COLUMNS), "all")


def all_rows(table: TrainingTable) -> np.ndarray:
    """Every row position of a table."""
    return np.arange(len(table.frame), dtype=np.int64)


FAST = BBNNParams(hidden=[32, 32], dropout=0.0, learning_rate=1e-2, max_epochs=300, patience=50)


# ---- T3.2 losses --------------------------------------------------------------------------------


def test_nucleus_weights_balance_nuclei() -> None:
    """Each nucleus's weights sum to 1, however many points it has."""
    w = nucleus_weights(["a", "a", "a", "b"])
    assert np.allclose(w, [1 / 3, 1 / 3, 1 / 3, 1.0])


def _chi2(mu: list[float], y: list[float], dy: list[float], nuclei: list[str]) -> float:
    return float(
        balanced_chi2(
            torch.tensor(mu, dtype=torch.float64),
            torch.tensor(y, dtype=torch.float64),
            torch.tensor(dy, dtype=torch.float64),
            torch.tensor(nucleus_weights(nuclei), dtype=torch.float64),
            rel_floor=0.0,
            abs_floor_mb=0.0,
        )
    )


def test_doubling_a_nucleus_does_not_change_its_weight() -> None:
    """T3.2: duplicating every point of a nucleus leaves the balanced chi^2 unchanged."""
    base = _chi2([1.0, 2.0, 5.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], ["a", "a", "b"])
    doubled = _chi2(
        [1.0, 2.0, 5.0, 5.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], ["a", "a", "b", "b"]
    )
    assert base == pytest.approx(doubled)
    # by hand: nucleus a: (1 + 4)/2 = 2.5; nucleus b: 25; mean over nuclei 13.75
    assert base == pytest.approx(13.75)


def test_floors_enter_the_variance() -> None:
    """T3.2: variance = dy^2 + (r y)^2 + s0^2, checked on one point."""
    value = balanced_chi2(
        torch.tensor([13.0]),
        torch.tensor([10.0]),
        torch.tensor([2.0]),
        torch.tensor([1.0]),
        rel_floor=0.1,
        abs_floor_mb=1.0,
    )
    assert float(value) == pytest.approx(9.0 / (4.0 + 1.0 + 1.0))


def test_gradient_is_finite_at_zero_cross_section() -> None:
    """T3.2: with y = 0 and dy = 0 the absolute floor keeps the loss and gradient finite."""
    logits = torch.zeros(3, requires_grad=True)
    mu = 100.0 * torch.nn.functional.softplus(logits)
    loss = balanced_chi2(
        mu,
        torch.zeros(3),
        torch.zeros(3),
        torch.ones(3),
        rel_floor=0.05,
        abs_floor_mb=1.0,
    )
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_log_mse_ablation_loss_is_balanced_and_finite() -> None:
    """The log-MSE ablation loss is finite for y = 0 and zero for a perfect prediction."""
    model = BBNNModel(replace(FAST, loss="log_mse"), TOY_COLUMNS)
    y = torch.tensor([0.0, 10.0, 100.0])
    w = torch.ones(3)
    assert float(model._loss(y.clone(), y, torch.ones(3), w)) == pytest.approx(0.0)  # noqa: SLF001
    assert torch.isfinite(model._loss(y + 5, y, torch.ones(3), w))  # noqa: SLF001


# ---- T3.1 overfit, T3.3 positivity, T3.4 threshold ----------------------------------------------


@pytest.fixture(scope="module")
def three_nuclei() -> TrainingTable:
    """Three toy nuclei."""
    return toy_table(n_nuclei=3, n_points=40)


def test_overfit_three_nuclei(three_nuclei: TrainingTable) -> None:
    """T3.1: the network and loss can fit: training chi^2/N < 1.5 on 3 nuclei."""
    rows = all_rows(three_nuclei)
    params = replace(FAST, hidden=[64, 64], max_epochs=1500, patience=1500, weight_decay=0.0)
    model = BBNNModel(params, TOY_COLUMNS)
    model.fit(three_nuclei, rows, validation_rows=rows)
    pred = model.predict_frame(three_nuclei.frame)
    frame = three_nuclei.frame
    chi2 = np.mean(((pred - frame["sigma_norm_mb"]) / frame["dy"]) ** 2)
    assert chi2 < 1.5


def test_outputs_are_positive_far_outside_the_training_range(three_nuclei: TrainingTable) -> None:
    """T3.3: softplus output: >= 0 and finite for random inputs far outside the data."""
    model = BBNNModel(replace(FAST, max_epochs=50), TOY_COLUMNS)
    model.fit(three_nuclei, all_rows(three_nuclei))
    rng = np.random.default_rng(1)
    n = 2000
    probe = pd.DataFrame(
        {
            "energy_mev": rng.uniform(-50, 200, n),
            "e_minus_sn": rng.uniform(-50, 200, n),
            "target_a": rng.uniform(-500, 1000, n),
            "target_s_n": rng.uniform(-50, 50, n),
        }
    )
    pred = model.predict_frame(probe)
    assert np.isfinite(pred).all()
    assert (pred >= 0).all()


def test_prediction_is_exactly_zero_below_threshold(three_nuclei: TrainingTable) -> None:
    """T3.4: sigma(E < S_n) = 0 exactly (mask), and the mask does not act above S_n."""
    model = BBNNModel(replace(FAST, max_epochs=50), TOY_COLUMNS)
    model.fit(three_nuclei, all_rows(three_nuclei))
    s_n = 8.0
    energy = np.array([2.0, 7.9, 7.999, 8.0, 8.05, 15.0])
    probe = pd.DataFrame(
        {"energy_mev": energy, "e_minus_sn": energy - s_n, "target_a": 140.0, "target_s_n": s_n}
    )
    pred = model.predict_frame(probe)
    assert (pred[energy < s_n] == 0.0).all()
    assert (pred[energy >= s_n] > 0.0).all()


# ---- T3.5 early stopping ------------------------------------------------------------------------


def test_early_stopping_monitors_the_validation_loss() -> None:
    """T3.5: best epoch = argmin of the *validation* loss; its weights are restored."""
    table = toy_table(n_nuclei=8, n_points=20)
    rows = all_rows(table)
    fit_rows, val_rows = split_validation_nuclei(table.frame["nucleus"], rows, seed=0)
    model = BBNNModel(replace(FAST, max_epochs=400, patience=60), TOY_COLUMNS)
    model.fit(table, fit_rows, validation_rows=val_rows)
    history = model.history
    assert history.best_epoch == int(np.argmin(history.val_loss))
    # not the training-loss minimum (the thesis bug would pick that)
    assert len(history.val_loss) == len(history.train_loss)
    restored = score_with_model_floors(model, table, val_rows)
    assert restored == pytest.approx(min(history.val_loss), rel=1e-4)


def score_with_model_floors(model: BBNNModel, table: TrainingTable, rows: np.ndarray) -> float:
    """The model's own validation loss on ``rows`` with its current weights."""
    frame = table.frame.iloc[rows]
    p = model.params
    return float(
        balanced_chi2(
            torch.tensor(model.predict_frame(frame), dtype=torch.float32),
            torch.tensor(frame["sigma_norm_mb"].to_numpy(), dtype=torch.float32),
            torch.tensor(frame["dy"].to_numpy(), dtype=torch.float32),
            torch.tensor(nucleus_weights(frame["nucleus"]), dtype=torch.float32),
            rel_floor=p.rel_floor,
            abs_floor_mb=p.abs_floor_mb,
        )
    )


def test_validation_nuclei_are_whole_nuclei() -> None:
    """Default validation split: about 20 % of the nuclei, none shared with the fitting rows."""
    table = toy_table(n_nuclei=10)
    fit_rows, val_rows = split_validation_nuclei(table.frame["nucleus"], all_rows(table), seed=3)
    nuclei = table.frame["nucleus"].to_numpy()
    assert set(nuclei[fit_rows]).isdisjoint(nuclei[val_rows])
    assert len(set(nuclei[val_rows])) == 2
    assert len(fit_rows) + len(val_rows) == len(table.frame)


# ---- T3.6 tuning never sees the outer test rows -------------------------------------------------


def test_tuning_touches_only_the_outer_training_rows() -> None:
    """T3.6: every row any trial used, and the refit, lies in the outer training rows."""
    table = toy_table(n_nuclei=12, n_points=10)
    nuclei = table.frame["nucleus"].to_numpy()
    test_nuclei = {"60-130", "60-150"}
    outer_train = np.flatnonzero(~np.isin(nuclei, list(test_nuclei))).astype(np.int64)
    outer_test = np.flatnonzero(np.isin(nuclei, list(test_nuclei))).astype(np.int64)
    tuned = TunedBBNN(replace(FAST, max_epochs=20), TOY_COLUMNS, n_trials=3, inner_k=2)
    tuned.fit(table, outer_train)
    assert tuned.seen_rows
    assert tuned.seen_rows <= set(outer_train.tolist())
    assert tuned.seen_rows.isdisjoint(outer_test.tolist())
    assert tuned.best is not None
    assert tuned.trials is not None
    assert len(tuned.trials) == 3
    pred = tuned.predict(table, outer_test)
    assert len(pred) == len(outer_test)


def test_score_uses_fixed_floors() -> None:
    """The tuning objective does not depend on a trial's own loss floor."""
    table = toy_table(n_nuclei=2, n_points=5)
    rows = all_rows(table)
    perfect = table.frame["sigma_norm_mb"].to_numpy()
    assert score(table, rows, perfect) == pytest.approx(0.0)
    assert score(table, rows, perfect * 1.1) > 0


def test_tuned_model_saves_its_choice(tmp_path: Path) -> None:
    """best_params.json and trials.csv are written next to the refitted model."""
    table = toy_table(n_nuclei=8, n_points=8)
    tuned = TunedBBNN(replace(FAST, max_epochs=10), TOY_COLUMNS, n_trials=2, inner_k=2)
    tuned.fit(table, all_rows(table))
    tuned.save(tmp_path)
    for name in ("best_params.json", "trials.csv", "model.json", "weights.pt"):
        assert (tmp_path / name).is_file()


# ---- T3.7 reproducibility -----------------------------------------------------------------------


def test_same_seed_gives_identical_predictions() -> None:
    """T3.7: two fits with the same seed predict bit-identically; another seed differs."""
    table = toy_table(n_nuclei=6, n_points=15)
    rows = all_rows(table)
    params = replace(FAST, max_epochs=60, dropout=0.1)
    preds = []
    for seed in (5, 5, 6):
        model = BBNNModel(replace(params, seed=seed), TOY_COLUMNS)
        model.fit(table, rows)
        preds.append(model.predict_frame(table.frame))
    assert np.array_equal(preds[0], preds[1])
    assert not np.array_equal(preds[0], preds[2])


# ---- parameters, device, saving -----------------------------------------------------------------


def test_unknown_bbnn_parameter_is_rejected() -> None:
    """A typo in [model.params] is an error, not a silent default."""
    with pytest.raises(ValueError, match="unknown BB-NN"):
        BBNNParams.from_dict({"hiden": [32]})
    params = BBNNParams.from_dict({"hidden": [16], "n_trials": 3, "drop_groups": ["identity"]})
    assert params.hidden == [16]


def test_device_resolution() -> None:
    """Auto falls back to the CPU; cuda without CUDA support is a clear error."""
    if torch.cuda.is_available():  # pragma: no cover - CPU wheels in this project
        pytest.skip("CUDA available")
    assert resolve_device("auto").type == "cpu"
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


def test_predict_before_fit_raises() -> None:
    """Every model refuses to predict before it is fitted."""
    table = toy_table(n_nuclei=2, n_points=3)
    rows = all_rows(table)
    for model in (
        BBNNModel(FAST, TOY_COLUMNS),
        ThesisMLP(ThesisParams(), TOY_COLUMNS),
        GBTModel(GBTParams(), TOY_COLUMNS),
        TunedBBNN(FAST, TOY_COLUMNS, n_trials=1, inner_k=2),
        ThesisReplica(TOY_COLUMNS, n_trials=1, seed=0),
    ):
        with pytest.raises(RuntimeError, match="before fit"):
            model.predict(table, rows)


def test_bbnn_save_writes_weights_and_scaler(tmp_path: Path) -> None:
    """Saved model: weights, scaler statistics, best epoch."""
    table = toy_table(n_nuclei=4, n_points=8)
    model = BBNNModel(replace(FAST, max_epochs=10), TOY_COLUMNS)
    model.fit(table, all_rows(table))
    model.save(tmp_path)
    assert (tmp_path / "weights.pt").is_file()
    meta = pd.read_json(tmp_path / "model.json", typ="series")
    assert len(meta["scaler_mean"]) == len(TOY_COLUMNS)
    assert meta["best_epoch"] >= 0


# ---- GBT and the thesis replica -----------------------------------------------------------------


def test_gbt_fits_and_respects_the_threshold(tmp_path: Path) -> None:
    """GBT: iterations chosen on validation nuclei; predictions >= 0, and 0 below S_n."""
    table = toy_table(n_nuclei=10, n_points=20)
    model = GBTModel(GBTParams(max_iter=200, min_samples_leaf=5), TOY_COLUMNS)
    model.fit(table, all_rows(table))
    assert 1 <= model.n_iter <= 200
    pred = model.predict(table, all_rows(table))["pred_mb"].to_numpy()
    assert (pred >= 0).all()
    frame = table.frame
    ln_rms = np.sqrt(np.mean(np.log((pred + 1) / (frame["sigma_norm_mb"] + 1)) ** 2))
    assert ln_rms < 0.3
    below = table.frame.assign(energy_mev=table.frame["target_s_n"] - 0.5)
    below_table = TrainingTable(below, table.feature_set, "all")
    assert (model.predict(below_table, all_rows(table))["pred_mb"] == 0).all()
    model.save(tmp_path)
    assert (tmp_path / "model.json").is_file()
    with pytest.raises(ValueError, match="unknown GBT"):
        GBTParams.from_dict({"max_iters": 3})


def test_thesis_mlp_monitors_training_loss() -> None:
    """The replica reproduces the thesis: unbounded output, selection by training loss."""
    table = toy_table(n_nuclei=4, n_points=20)
    replica = ThesisReplica(TOY_COLUMNS, n_trials=2, seed=0)
    replica.fit(table, all_rows(table))
    assert replica.model is not None
    assert np.isfinite(replica.model.final_train_loss)
    pred = replica.predict(table, all_rows(table))["pred_mb"]
    assert np.isfinite(pred).all()


# ---- ablation groups ----------------------------------------------------------------------------


def test_drop_feature_groups() -> None:
    """Dropping a group removes exactly its columns; unknown or ineffective groups raise."""
    columns = ("target_z", "target_a", "target_s_n", "sigma_abs_smlo_deflib", "energy_mev")
    kept = drop_feature_groups(columns, ["sigma_abs"])
    assert kept == ("target_z", "target_a", "target_s_n", "energy_mev")
    assert "target_z" not in drop_feature_groups(columns, ["identity"])
    with pytest.raises(KeyError, match="unknown feature group"):
        drop_feature_groups(columns, ["nonsense"])
    with pytest.raises(ValueError, match="removes no column"):
        drop_feature_groups(("energy_mev",), ["sigma_abs"])


# ---- doc checks (plan Phase 3): PyTorch behaviour the BB-NN relies on ---------------------------


def test_adamw_weight_decay_is_decoupled() -> None:
    """AdamW (Loshchilov & Hutter 2019): theta <- theta (1 - lr wd), outside the Adam moments.

    With a zero gradient Adam's L2 decay is normalised by the moments (step = lr), while
    AdamW's is lr * wd * theta.
    """
    lr, wd = 0.1, 0.01
    decoupled = torch.nn.Parameter(torch.tensor([2.0]))
    coupled = torch.nn.Parameter(torch.tensor([2.0]))
    for param, optimiser in (
        (decoupled, torch.optim.AdamW([decoupled], lr=lr, weight_decay=wd)),
        (coupled, torch.optim.Adam([coupled], lr=lr, weight_decay=wd)),
    ):
        param.grad = torch.zeros(1)
        optimiser.step()
    assert decoupled.item() == pytest.approx(2.0 * (1 - lr * wd))
    assert coupled.item() == pytest.approx(2.0 - lr)


def test_softplus_is_stable_and_positive() -> None:
    """softplus(x) = ln(1 + e^x), linear above x = 20 (PyTorch default threshold): no overflow."""
    x = torch.tensor([-100.0, 0.0, 19.9, 20.1, 1e4])
    out = torch.nn.functional.softplus(x)
    assert torch.isfinite(out).all()
    assert (out >= 0).all()
    assert out[1].item() == pytest.approx(np.log(2.0))
    assert out[3].item() == pytest.approx(20.1)
    assert out[4].item() == pytest.approx(1e4)


def test_thesis_search_space_is_per_layer_as_in_the_thesis_code() -> None:
    """Per-layer activation and dropout (origin/main:Training_Codes/train_ld_egsm.py)."""
    import optuna

    from nn_nuclear_xs.models.hpo import suggest_thesis

    trial = optuna.trial.FixedTrial(
        {
            "num_layers": 3,
            "units_0": 64,
            "activation_0": "relu",
            "dropout_0": True,
            "drop_rate_0": 0.2,
            "units_1": 256,
            "activation_1": "silu",
            "dropout_1": False,
            "units_2": 128,
            "activation_2": "elu",
            "dropout_2": True,
            "drop_rate_2": 0.1,
            "learning_rate": 1e-3,
        }
    )
    params = suggest_thesis(trial, seed=0)
    assert params.hidden == [64, 256, 128]
    assert params.activation == ["relu", "silu", "elu"]
    assert params.dropout == [0.2, 0.0, 0.1]
    model = ThesisMLP(params, TOY_COLUMNS)
    table = toy_table(n_nuclei=2, n_points=5)
    model.fit(table, all_rows(table))
    assert model.network is not None
    assert sum(isinstance(m, torch.nn.Dropout) for m in model.network) == 2


@pytest.mark.usefixtures("restore_logging")
def test_optuna_warnings_reach_our_log_after_tuning(tmp_path: Path) -> None:
    """After a tuning run, Optuna's records still propagate to the InterceptHandler."""
    import logging

    import optuna

    from nn_nuclear_xs.config.logs import LogConfig
    from nn_nuclear_xs.models.hpo import route_optuna_logging
    from nn_nuclear_xs.utils.logger_setup import setup_logging

    optuna.create_study()  # Optuna configures its logger: own handler, no propagation
    route_optuna_logging()
    config = LogConfig(log_dir=tmp_path)
    setup_logging(config, console=False)
    logging.getLogger("optuna").warning("optuna says hello")
    assert "optuna says hello" in config.human_readable_log_file.read_text(encoding="utf-8")
