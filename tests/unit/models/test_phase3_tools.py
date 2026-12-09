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

"""Phase 3 tooling: report, parameter selection, ablation mechanics, prediction checks."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.evaluation.report import ReportSpec, Section, build_report, load_spec
from nn_nuclear_xs.models.data import POINT_FILTERS, with_raw_targets
from nn_nuclear_xs.models.hpo import fold_winners, select_fixed_params, write_fixed_config
from nn_nuclear_xs.models.predict import grid_points, nucleus_checks
from nn_nuclear_xs.models.run_record import (
    DataSelection,
    ModelConfig,
    RunConfig,
    RunConfigError,
    dump_toml,
    load_run_config,
)
from nn_nuclear_xs.models.splits import Fold
from nn_nuclear_xs.models.training import _training_rows, selected_z_range, train_from_file

# ---- report --------------------------------------------------------------------------------


def fake_run(root: Path, name: str, seed: int, ln_rms: dict[str, float], scheme: str) -> Path:
    """A run directory with a config and per-nucleus metrics (window W3_peak and all)."""
    run = root / f"2026120{seed}T000000Z_{name}_{scheme}_s{seed}"
    run.mkdir(parents=True)
    config = RunConfig(name=f"{name}_s{seed}", seed=seed)
    config = replace(config, split=replace(config.split, scheme=scheme))
    (run / "config.toml").write_text(dump_toml(config))
    rows = [
        {"nucleus": n, "window": w, "ln_rms": v, "chi2_per_point": 10 * v, "ln_bias": v / 2}
        for n, v in ln_rms.items()
        for w in ("W3_peak", "all")
    ]
    pd.DataFrame(rows).to_csv(run / "metrics_per_nucleus.csv", index=False)
    return run


def test_report_pairs_models_by_nucleus_and_averages_seeds(tmp_path: Path) -> None:
    """A model 0.1 worse on every nucleus is 'worse'; seeds are averaged per nucleus."""
    nuclei = [f"60-{a}" for a in range(130, 150)]
    for seed in (1, 2):
        base = {n: 0.2 + 0.01 * i for i, n in enumerate(nuclei)}
        fake_run(tmp_path, "ref", seed, base, "nucleus_kfold")
        fake_run(tmp_path, "worse", seed, {n: v + 0.1 for n, v in base.items()}, "nucleus_kfold")
    fake_run(tmp_path, "ref", 1, dict.fromkeys(nuclei, 5.0), "element_out")  # other scheme
    spec = ReportSpec(
        title="t",
        out=tmp_path / "r.md",
        reference="ref",
        sections=(Section("k-fold", "nucleus_kfold", ("ref", "worse", "absent")),),
        metrics=("ln_rms",),
        n_boot=500,
        runs_root=tmp_path,
    )
    rows, text = build_report(spec)
    worse = rows[(rows["model"] == "worse") & (rows["window"] == "W3_peak")].iloc[0]
    assert worse["n_seeds"] == 2
    assert worse["diff_vs_ref"] == pytest.approx(0.1)
    assert worse["verdict"] == "worse"
    ref = rows[(rows["model"] == "ref") & (rows["window"] == "W3_peak")].iloc[0]
    assert ref["median"] == pytest.approx(np.median([0.2 + 0.01 * i for i in range(20)]))
    assert "Not run yet: `absent`" in text
    assert "| `worse` | 2 |" in text


def test_report_spec_rejects_unknown_keys(tmp_path: Path) -> None:
    """Typos in a report spec are errors."""
    path = tmp_path / "spec.toml"
    path.write_text('title = "t"\nout = "x.md"\nreference = "r"\ntitel = "oops"\n')
    with pytest.raises(ValueError, match="unknown report key"):
        load_spec(path)


def test_shipped_report_spec_is_valid() -> None:
    """configs/reports/bbnn_cv.toml loads and names the Phase 3 reference."""
    root = Path(__file__).resolve().parents[3]
    spec = load_spec(root / "configs" / "reports" / "bbnn_cv.toml")
    assert spec.reference == "bbnn_core"
    assert {s.scheme for s in spec.sections} >= {"nucleus_kfold", "element_out", "experiment_out"}


# ---- parameter selection ---------------------------------------------------------------------


def fake_tuned_run(root: Path) -> Path:
    """A tuned run with two folds; fold1 has the better inner score."""
    run = root / "tuned"
    config = RunConfig(
        name="bbnn_core_tuned",
        seed=1,
        model=ModelConfig(kind="bbnn", params={"n_trials": 2, "inner_k": 3}),
    )
    (run / "model").mkdir(parents=True)
    (run / "config.toml").write_text(dump_toml(config))
    for fold, best, width in (("fold0", 4.0, 64), ("fold1", 3.0, 128)):
        directory = run / "model" / fold
        directory.mkdir()
        pd.DataFrame(
            {
                "number": [0, 1, 2],
                "value": [best, best + 1, np.nan],
                "state": ["COMPLETE", "COMPLETE", "PRUNED"],
            }
        ).to_csv(directory / "trials.csv", index=False)
        params = {"hidden": [width, width], "learning_rate": 1e-3, "seed": 1, "device": "cpu"}
        (directory / "best_params.json").write_text(json.dumps(params))
    return run


def test_select_fixed_params_takes_the_best_fold_winner(tmp_path: Path) -> None:
    """The winner with the lowest inner score; run fields (seed, device) are dropped."""
    run = fake_tuned_run(tmp_path)
    winners = fold_winners(run)
    assert list(winners["best_inner_score"]) == [4.0, 3.0]
    assert list(winners["n_pruned"]) == [1, 1]
    assert select_fixed_params(run) == {"hidden": [128, 128], "learning_rate": 1e-3}
    out = write_fixed_config(run, "bbnn_core", tmp_path / "fixed.toml", tmp_path / "f.csv")
    fixed = load_run_config(out)
    assert fixed.name == "bbnn_core"
    assert fixed.model.params == {"hidden": [128, 128], "learning_rate": 1e-3}
    assert (tmp_path / "f.csv").is_file()


# ---- ablation mechanics ----------------------------------------------------------------------


def test_training_filter_restricts_only_training_rows() -> None:
    """train_filter drops filtered rows from fold.train; the test rows are untouched."""
    frame = pd.DataFrame(
        {"source_class": ["BREMS", "LCS", "BREMS", "LCS"], "nucleus": list("aabb")}
    )
    table = type("T", (), {"frame": frame})()
    fold = Fold("f", np.array([0, 1], dtype=np.int64), np.array([2, 3], dtype=np.int64), ("b",))
    config = RunConfig(name="x", data=DataSelection(train_filter="no_brems"))
    assert list(_training_rows(config, table, fold)) == [1]  # ty: ignore[invalid-argument-type]
    plain = RunConfig(name="x")
    assert list(_training_rows(plain, table, fold)) == [0, 1]  # ty: ignore[invalid-argument-type]
    with pytest.raises(RunConfigError, match="train_filter"):
        RunConfig(name="x", data=DataSelection(train_filter="nonsense"))
    assert "fitted_ld_covered" in POINT_FILTERS


def test_raw_targets_replace_only_the_given_rows() -> None:
    """Training rows get sigma_mb with a 10 % normalisation term; others are unchanged."""
    frame = pd.DataFrame(
        {
            "sigma_mb": [100.0, 200.0],
            "d_sigma_mb": [3.0, np.nan],
            "sigma_norm_mb": [104.0, 184.0],
            "dy": [5.0, 6.0],
        }
    )
    out = with_raw_targets(frame, np.array([0]))
    assert out.loc[0, "sigma_norm_mb"] == 100.0
    assert out.loc[0, "dy"] == pytest.approx(np.hypot(3.0, 10.0))
    assert out.loc[1, "sigma_norm_mb"] == 184.0
    assert out.loc[1, "dy"] == 6.0
    assert frame.loc[0, "sigma_norm_mb"] == 104.0


def test_default_z_range_means_everything_built() -> None:
    """The default selection passes no Z range (no spurious 'beyond the data' warning)."""
    assert selected_z_range(RunConfig(name="x")) is None
    narrow = RunConfig(name="x", data=DataSelection(z_min=57, z_max=71))
    assert selected_z_range(narrow) == (57, 71)


def test_scheme_override_and_seed_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--seeds gives one run per seed (name suffix _s<seed>); --scheme replaces the split."""
    seen: list[RunConfig] = []

    def fake_train(config: RunConfig, *_args: object, **_kwargs: object) -> Path:
        seen.append(config)
        return tmp_path

    monkeypatch.setattr("nn_nuclear_xs.models.training.train", fake_train)
    root = Path(__file__).resolve().parents[3]
    config_path = root / "configs" / "baseline_smlo_sys.toml"
    train_from_file(config_path, None, seeds=[1, 2], scheme="element_out")  # ty: ignore[invalid-argument-type]
    assert [c.name for c in seen] == ["baseline_smlo_sys_s1", "baseline_smlo_sys_s2"]
    assert {c.split.scheme for c in seen} == {"element_out"}
    with pytest.raises(RunConfigError, match="split scheme"):
        train_from_file(config_path, None, scheme="bogus")  # ty: ignore[invalid-argument-type]


# ---- prediction grid and sanity checks (T3.4, T3.8) -------------------------------------------


def test_grid_starts_at_threshold_and_ends_at_30_mev() -> None:
    """0.05 MeV steps from the first grid energy >= S_n to 30 MeV."""
    grid = grid_points(pd.DataFrame({"z": [60], "a": [144], "s_n": [7.817]}))
    e = grid["energy_mev"].to_numpy()
    assert e[0] == pytest.approx(7.85)
    assert e[-1] == pytest.approx(30.0)
    assert np.allclose(np.diff(e), 0.05)


def synthetic_predictions(
    peak_mev: float, scale: float, label_a: int, *, has_data: bool
) -> pd.DataFrame:
    """A Lorentzian-shaped (gamma,n) curve on the grid of a Z = 60 nucleus."""
    e = np.round(np.arange(7.85, 30.0001, 0.05), 6)
    shape = scale * e**2 * 16 / ((e**2 - peak_mev**2) ** 2 + e**2 * 16)
    shape[0] = 0.0
    frame = pd.DataFrame(
        {
            "nucleus": f"60-{label_a}",
            "z": 60,
            "a": label_a,
            "energy_mev": e,
            "has_data": has_data,
            "target_s_n": 7.8,
            "target_gdr_e1": 14.0,
            "target_gdr_w1": 4.0,
            "target_gdr_e2": 16.0,
            "target_gdr_w2": 5.0,
            "target_gdr_s2": 0.5,
        }
    )
    for seed, factor in ((1, 0.98), (2, 1.02)):
        frame[f"pred_seed{seed}_mb"] = shape * factor
    frame["pred_mean_mb"] = shape
    return frame


def test_nucleus_checks_flag_trk_peak_and_smoothness() -> None:
    """A sane nucleus passes; an unmeasured outlier fails smoothness, TRK and the peak test."""
    good = [synthetic_predictions(14.5, 300.0, a, has_data=True) for a in (142, 146)]
    sane = synthetic_predictions(14.5, 300.0, 144, has_data=False)
    wild = synthetic_predictions(25.0, 3000.0, 148, has_data=False)
    # an unmeasured nucleus above the heaviest measured isotope: one neighbour only
    checks = nucleus_checks(pd.concat([*good, sane, wild], ignore_index=True)).set_index("a")
    assert checks.loc[144, ["ok_trk", "ok_peak", "ok_threshold", "ok_smooth"]].all()
    assert not checks.loc[148, "ok_smooth"]
    assert not checks.loc[148, "ok_trk"]
    assert not checks.loc[148, "ok_peak"]
    assert checks["finite"].all()
    assert checks["non_negative"].all()
