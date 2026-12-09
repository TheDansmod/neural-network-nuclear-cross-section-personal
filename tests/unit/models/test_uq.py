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

"""Phase 4: heteroscedastic BB-NN, data-set random effect and deep ensemble (T4.1-T4.3)."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from nn_nuclear_xs.evaluation.calibration import calibration_summary, z_scores
from nn_nuclear_xs.models.run_record import load_run_config
from nn_nuclear_xs.models.synthetic import FEATURES, SyntheticSpec, synthetic_table
from nn_nuclear_xs.models.training import make_model
from nn_nuclear_xs.models.uq import (
    DeepEnsemble,
    HeteroscedasticBBNN,
    MeasurementModel,
    UQParams,
    member_rows,
    mixture,
    normalisation_width,
    out_of_bag_mixture,
    statistical_uncertainty,
)

SMALL = UQParams(
    hidden=[32, 32],
    dropout=0.0,
    learning_rate=1e-2,
    max_epochs=3000,
    patience=200,
    n_members=5,
    seed=1,
)


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """One thread per test: these networks are tiny, and the machine stays usable."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(previous)


def rows(n: int) -> np.ndarray:
    """All row positions of a table with n rows."""
    return np.arange(n, dtype=np.int64)


# ---- measurement model ----------------------------------------------------------------


def test_statistical_uncertainty_excludes_the_normalisation() -> None:
    """dy_stat = d_sigma x factor (10 % fallback); the factor's uncertainty is not in it."""
    frame = pd.DataFrame(
        {
            "sigma_norm_mb": [100.0, 100.0],
            "d_sigma_mb": [4.0, np.nan],
            "norm_factor": [1.25, 1.25],
            "d_sigma_norm_mb": [99.0, 99.0],  # must not be used
        }
    )
    np.testing.assert_allclose(statistical_uncertainty(frame), [5.0, 10.0])


def test_normalisation_width_by_status() -> None:
    """Reference and unnormalised use the parameters; group factors their data-set width."""
    frame = pd.DataFrame(
        {
            "norm_status": ["reference", "unnormalised", "group-factor", "group-factor"],
            "norm_dataset_rel_unc": [np.nan, np.nan, 0.12, 0.0],
        }
    )
    tau = normalisation_width(frame, tau_reference=0.03, tau_unnormalised=0.10)
    np.testing.assert_allclose(tau, [0.03, 0.10, 0.12, 0.03])  # floored at the reference
    with pytest.raises(ValueError, match="norm_dataset_rel_unc"):
        normalisation_width(
            frame.drop(columns="norm_dataset_rel_unc"), tau_reference=0.03, tau_unnormalised=0.1
        )


def test_measurement_sd_adds_the_normalisation_of_a_new_data_set() -> None:
    """sd^2 = sd_pred^2 + dy_stat^2 + (tau mu)^2 + s0^2 with the random effect."""
    frame = pd.DataFrame(
        {
            "sigma_norm_mb": [100.0],
            "d_sigma_mb": [3.0],
            "norm_factor": [1.0],
            "norm_status": ["unnormalised"],
            "dy": [50.0],
        }
    )
    with_re = MeasurementModel(True, 0.03, 0.10, 0.5).measurement_sd(frame, [200.0], [4.0])
    np.testing.assert_allclose(with_re, np.sqrt(4**2 + 3**2 + 20**2 + 0.5**2))
    without = MeasurementModel(False, 0.03, 0.10, 0.5).measurement_sd(frame, [200.0], [4.0])
    np.testing.assert_allclose(without, np.sqrt(4**2 + 50**2 + 0.5**2))


def test_params_are_validated() -> None:
    """Out-of-range values and unknown keys are errors."""
    with pytest.raises(ValueError, match="beta_nll"):
        UQParams(beta_nll=1.5)
    with pytest.raises(ValueError, match="n_members"):
        UQParams(n_members=0)
    with pytest.raises(ValueError, match="unknown UQ parameter"):
        UQParams.from_dict({"hiden": [8]})


# ---- ensemble mechanics ---------------------------------------------------------------------


def test_mixture_is_the_law_of_total_variance() -> None:
    """Total variance = mean s^2 + var mu (population variance over members)."""
    mu = np.array([[10.0, 0.0], [14.0, 0.0]])
    sd = np.array([[3.0, 1.0], [1.0, 1.0]])
    out = mixture(mu, sd)
    np.testing.assert_allclose(out["pred_mb"], [12.0, 0.0])
    np.testing.assert_allclose(out["pred_sd_model"] ** 2, [5.0, 1.0])
    np.testing.assert_allclose(out["pred_sd_epistemic"] ** 2, [4.0, 0.0])
    np.testing.assert_allclose(out["pred_sd"] ** 2, [9.0, 1.0])


def test_out_of_bag_mixture_uses_only_out_of_bag_members() -> None:
    """Hand-checked: row 0 is OOB for members 0 and 2, row 1 for none (dropped), row 2 for 1."""
    frame = pd.DataFrame({"nucleus": ["a", "b", "c"]})
    mu = np.array([[10.0, 1.0, 5.0], [99.0, 2.0, 7.0], [20.0, 3.0, 9.0]])
    sd = np.array([[1.0, 1.0, 1.0], [50.0, 1.0, 2.0], [3.0, 1.0, 1.0]])
    is_oob = np.array([[True, False, False], [False, False, True], [True, False, False]])
    out = out_of_bag_mixture(frame, mu, sd, is_oob)
    assert out["nucleus"].tolist() == ["a", "c"]
    assert out["n_oob_members"].tolist() == [2, 1]
    # row a: members 0 and 2 -> mean 15, model var (1 + 9)/2 = 5, epistemic var 25
    np.testing.assert_allclose(out.loc[0, ["pred_mb", "pred_sd"]], [15.0, np.sqrt(30.0)])
    # row c: member 1 alone -> its own mu and sd, no epistemic part
    np.testing.assert_allclose(
        out.loc[1, ["pred_mb", "pred_sd", "pred_sd_epistemic"]], [7.0, 2.0, 0.0]
    )


def test_bootstrap_over_nuclei() -> None:
    """Whole nuclei are drawn; out-of-bag nuclei validate; multiplicities are the counts."""
    nuclei = pd.Series(np.repeat([f"n{i}" for i in range(30)], 4))
    all_rows = rows(len(nuclei))
    split = member_rows(nuclei, all_rows, seed=7, bootstrap=True)
    fit_nuclei = set(nuclei.iloc[split.fit_rows])
    val_nuclei = set(nuclei.iloc[split.validation_rows])
    assert fit_nuclei.isdisjoint(val_nuclei)
    assert fit_nuclei | val_nuclei == set(nuclei)
    assert split.n_out_of_bag == len(val_nuclei) > 0
    # multiplicities: positive integers, constant within a nucleus, summing to #nuclei draws
    per_nucleus = pd.Series(split.multiplicity).groupby(nuclei.iloc[split.fit_rows].to_numpy())
    assert (per_nucleus.min() == per_nucleus.max()).all()
    assert per_nucleus.first().sum() == 30
    again = member_rows(nuclei, all_rows, seed=7, bootstrap=True)
    np.testing.assert_array_equal(split.fit_rows, again.fit_rows)
    other = member_rows(nuclei, all_rows, seed=8, bootstrap=True)
    assert not np.array_equal(split.multiplicity, other.multiplicity)


def test_multiplicity_counts_a_nucleus_twice() -> None:
    """Weight x2 equals a nucleus drawn twice, unlike duplicated rows (T3.2 balancing)."""
    table, _ = synthetic_table(SyntheticSpec(masses=(120.0, 160.0), points_per_dataset=5))
    model = HeteroscedasticBBNN(SMALL, FEATURES)
    model.scaler.fit(table.frame)
    frame = table.frame
    mult = np.where(frame["nucleus"] == "60-120", 2.0, 1.0)
    w = model._tensors(frame, mult).w.numpy()  # noqa: SLF001 - checks the weighting
    by_nucleus = pd.Series(w).groupby(frame["nucleus"].to_numpy()).sum()
    assert by_nucleus["60-120"] == pytest.approx(2 * by_nucleus["60-160"])


def test_prediction_is_zero_below_threshold_and_seeds_reproduce(tmp_path: Path) -> None:
    """Both mu and s are 0 below S_n; same seed, same predictions; save writes the record."""
    table, _ = synthetic_table(SyntheticSpec(masses=(120.0, 140.0, 160.0, 180.0, 200.0)))
    p = replace(SMALL, max_epochs=50, patience=50)
    first = HeteroscedasticBBNN(p, FEATURES)
    first.fit(table, rows(len(table.frame)))
    below = table.frame.head(3).assign(energy_mev=lambda f: f["target_s_n"] - 1.0)
    mu, sd = first.predict_frame(below)
    assert np.all(mu == 0.0)
    assert np.all(sd == 0.0)
    second = HeteroscedasticBBNN(p, FEATURES)
    second.fit(table, rows(len(table.frame)))
    pd.testing.assert_frame_equal(first.predict(table, rows(10)), second.predict(table, rows(10)))
    first.save(tmp_path / "m")
    assert {"weights.pt", "model.json", "dataset_factors.csv"} <= {
        f.name for f in (tmp_path / "m").iterdir()
    }


# ---- T4.1 and T4.3: calibration and epistemic growth on synthetic data ------------------


@pytest.fixture(scope="module")
def fitted() -> tuple[DeepEnsemble, pd.Series]:
    """A 5-member ensemble on 45 synthetic nuclei (3 data sets each); ~20 s on one core."""
    torch.set_num_threads(1)
    table, c_true = synthetic_table(SyntheticSpec())
    ensemble = DeepEnsemble(SMALL, FEATURES)
    ensemble.fit(table, rows(len(table.frame)))
    return ensemble, c_true


@pytest.mark.slow
def test_out_of_bag_rows_come_only_from_members_that_did_not_see_them(
    fitted: tuple[DeepEnsemble, pd.Series], tmp_path: Path
) -> None:
    """Each OOB row's nucleus is out of bag for exactly n_oob_members members; files saved."""
    ensemble, _ = fitted
    oob = ensemble.oob_predictions
    assert oob is not None
    assert len(oob) > 0
    assert oob["n_oob_members"].between(1, SMALL.n_members).all()
    for nucleus, n in oob.groupby("nucleus")["n_oob_members"].first().items():
        out_of_bag = [
            m for m in range(SMALL.n_members) if nucleus not in set(ensemble.members[m].fit_nuclei)
        ]
        assert len(out_of_bag) == n, nucleus
    ensemble.predict_frame(oob.head(20))
    ensemble.save(tmp_path / "ens")
    names = {f.name for f in (tmp_path / "ens").iterdir()}
    assert {"oob_predictions.parquet", "member_predictions.npz", "ensemble.json"} <= names
    with np.load(tmp_path / "ens" / "member_predictions.npz") as saved:
        assert saved["mu"].shape == (SMALL.n_members, 20)


@pytest.mark.slow
def test_synthetic_calibration(fitted: tuple[DeepEnsemble, pd.Series]) -> None:
    """T4.1: 68/95 % intervals cover 68 +- 3 / 95 +- 2 % on new nuclei; c_d recovered.

    44 held-out nuclei between the training masses, 12 new data sets each (7,920 points),
    so the coverage is measured to about +-1 % despite the per-data-set correlation.
    """
    ensemble, c_true = fitted
    masses = tuple(float(a) for a in np.arange(111, 199, 2))
    test, _ = synthetic_table(SyntheticSpec(masses=masses, datasets_per_nucleus=12, seed=99))
    pred = ensemble.predict(test, rows(len(test.frame)))
    sd = MeasurementModel.from_params(SMALL).measurement_sd(
        test.frame, pred["pred_mb"].to_numpy(), pred["pred_sd"].to_numpy()
    )
    z = z_scores(test.frame["sigma_norm_mb"], pred["pred_mb"].to_numpy(), sd)
    summary = calibration_summary(test.frame["nucleus"], z, sd).set_index("level")
    assert summary.loc[0.68, "point_coverage"] == pytest.approx(0.68, abs=0.03)
    assert summary.loc[0.95, "point_coverage"] == pytest.approx(0.95, abs=0.02)
    # the model-error output recovers the true model error
    ratio = pred["pred_sd_model"].to_numpy() / test.frame["sd_true_mb"].to_numpy()
    assert np.median(ratio) == pytest.approx(1.0, abs=0.15)
    # the fitted c_d recover the truth (members' log c averaged where in the bag)
    log_c = ensemble.dataset_factors().apply(np.log).mean(axis=1, skipna=True)
    corr = np.corrcoef(log_c, np.log(c_true[log_c.index]))[0, 1]
    assert corr > 0.9


@pytest.mark.slow
def test_epistemic_variance_grows_outside_the_training_range(
    fitted: tuple[DeepEnsemble, pd.Series],
) -> None:
    """T4.3: members disagree more at A = 260 (trained on 110-198) than at A = 150."""
    ensemble, _ = fitted

    def epistemic_rel(a: float) -> float:
        table, _ = synthetic_table(SyntheticSpec(masses=(a,), seed=5))
        pred = ensemble.predict(table, rows(len(table.frame)))
        return float(np.median(pred["pred_sd_epistemic"] / pred["pred_mb"]))

    inside, outside = epistemic_rel(150.0), epistemic_rel(260.0)
    assert outside > 2 * inside


# ---- T4.2: random-effect sanity ---------------------------------------------------------


@pytest.mark.slow
def test_a_mis_normalised_data_set_is_absorbed_by_its_factor() -> None:
    """T4.2: one data set x1.3 -> its c_d ~ 1.3 and mu for its nucleus moves << 30 %."""
    spec = SyntheticSpec(
        masses=tuple(float(a) for a in range(110, 200, 4)), tau=0.02, prior_tau=0.15
    )
    clean, _ = synthetic_table(spec)
    scaled = clean.frame.copy()
    target = "60-150/d0"
    is_target = scaled["dataset_id"] == target
    scaled.loc[is_target, "sigma_norm_mb"] *= 1.3
    shifted = replace(clean, frame=scaled)
    all_rows = rows(len(clean.frame))
    nucleus_rows = np.flatnonzero(clean.frame["nucleus"] == "60-150")
    validation = np.flatnonzero(clean.frame["nucleus"].isin(["60-130", "60-170", "60-190"]))
    fit_rows = np.setdiff1d(all_rows, validation)
    p = replace(SMALL, seed=3)
    models = {}
    for name, table in {"clean": clean, "shifted": shifted}.items():
        model = HeteroscedasticBBNN(p, FEATURES)
        model.fit(table, fit_rows, validation)
        models[name] = model
    c_ratio = (
        models["shifted"].dataset_factors()[target] / models["clean"].dataset_factors()[target]
    )
    assert c_ratio == pytest.approx(1.3, abs=0.08)
    mu_clean, _ = models["clean"].predict_frame(clean.frame.iloc[nucleus_rows])
    mu_shift, _ = models["shifted"].predict_frame(clean.frame.iloc[nucleus_rows])
    assert np.median(np.abs(mu_shift / mu_clean - 1)) < 0.05
    # without the random effect the same data set does drag the nucleus's curve
    p_off = replace(p, random_effect=False)
    off = {}
    for name, table in {"clean": clean, "shifted": shifted}.items():
        model = HeteroscedasticBBNN(p_off, FEATURES)
        model.fit(table, fit_rows, validation)
        off[name] = model.predict_frame(clean.frame.iloc[nucleus_rows])[0]
    assert np.median(np.abs(off["shifted"] / off["clean"] - 1)) > np.median(
        np.abs(mu_shift / mu_clean - 1)
    )


def test_shipped_ensemble_config_builds_the_model() -> None:
    """configs/bbnn_ensemble.toml -> a 10-member DeepEnsemble seeded by the run seed."""
    config = load_run_config(Path(__file__).parents[3] / "configs" / "bbnn_ensemble.toml")
    table, _ = synthetic_table(SyntheticSpec(masses=(120.0,)))
    model = make_model(config, table)
    assert isinstance(model, DeepEnsemble)
    assert model.params.n_members == 10
    assert model.params.seed == config.seed
    assert model.member_seed(3) == config.seed * 1000 + 3
