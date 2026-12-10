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

"""Behaviour of the real TALYS-2.2 and of the full set of runs (plan Phase 1).

Two groups:

* ``talys`` marker: small, fresh TALYS runs (Nd-144, three energies) in a temporary
  directory, testing what the documentation says about ``legacy`` (T1.3), ``ldmodel 7``
  and ``8`` (T1.4), ``default`` = ``ld1`` (T1.8), that ``outgamma y`` only adds output,
  and that TALYS is deterministic. Needs the executable (``NNXS_TALYS``); ~1.2 GB of
  memory per run.
* ``data`` marker: the parsed runs in ``data/processed/talys/`` (after ``nnxs talys-run``
  and ``nnxs talys-parse``): every run ok, physics invariants (T1.6), the settings TALYS
  actually used, and the psfglobal / level-density findings (T1.5, plan D9).
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.config.app_config import cfg
from nn_nuclear_xs.physics.gdr import (
    LorentzianModel,
    gdr_systematics,
    photoabsorption_cross_section,
)
from nn_nuclear_xs.sources import ripl
from nn_nuclear_xs.sources.talys import VARIANTS
from nn_nuclear_xs.sources.talys_results import (
    ENHANCEMENT_REFERENCES,
    mark_known_exceptions,
    parse_talys_out,
    parse_yandf,
    physics_checks,
    read_structure_psf,
    structure_dir,
)

ROOT = Path(__file__).resolve().parents[2]
TALYS_OUT = ROOT / cfg.data.paths.processed / "talys"
DEFAULT_EXECUTABLE = Path.home() / "manual_installs/talys/talys/bin/talys"
ENERGIES = "8.000\n12.000\n16.000\n"


def _executable() -> Path:
    candidate = os.environ.get("NNXS_TALYS") or str(DEFAULT_EXECUTABLE)
    path = Path(candidate)
    if not path.is_file():
        pytest.skip("TALYS executable not available (set NNXS_TALYS)")
    return path


def _run(tmp: Path, name: str, extra: list[str]) -> Path:
    """Run TALYS for photons on Nd-144 at 8, 12 and 16 MeV with extra keywords."""
    run_dir = tmp / name
    run_dir.mkdir()
    deck = "\n".join(
        ["projectile g", "element nd", "mass 144", "energy energies", "channels y",
         "filechannels y", *extra]
    ) + "\n"  # fmt: skip
    (run_dir / "talys.inp").write_text(deck)
    (run_dir / "energies").write_text(ENERGIES)
    with (run_dir / "talys.inp").open() as stdin, (run_dir / "talys.out").open("w") as stdout:
        subprocess.run(  # noqa: S603 - the TALYS executable
            [str(_executable())], stdin=stdin, stdout=stdout, stderr=subprocess.STDOUT,
            cwd=run_dir, check=True,
        )  # fmt: skip
    return run_dir


def _data_lines(path: Path) -> list[str]:
    """A YANDF file without its header (which contains the run date)."""
    return [ln for ln in path.read_text().splitlines() if not ln.startswith("#")]


def _settings_diff(a: Path, b: Path) -> set[str]:
    da = set(parse_talys_out((a / "talys.out").read_text()).defaults)
    db = set(parse_talys_out((b / "talys.out").read_text()).defaults)
    return da ^ db


@pytest.fixture(scope="module")
def small_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The fresh runs used by the `talys` tests (about a minute in total)."""
    _executable()
    tmp = tmp_path_factory.mktemp("talys")
    specs = {
        "default": [],
        "default_again": [],
        "ld1": ["ldmodel 1"],
        "ld1_legacy": ["ldmodel 1", "legacy y"],
        "ld3_no_legacy": ["ldmodel 3"],
        "ld3_legacy": ["ldmodel 3", "legacy y"],
        "ld7": ["ldmodel 7"],
        "ld8": ["ldmodel 8", "legacy y"],
        "global": ["psfglobal y"],
        "global_outgamma": ["psfglobal y", "outgamma y"],
    }
    return {name: _run(tmp, name, extra) for name, extra in specs.items()}


# ---- group (a): fresh TALYS runs ------------------------------------------------------------


@pytest.mark.talys
def test_legacy_changes_nothing_but_the_guard(small_runs: dict[str, Path]) -> None:
    """T1.3 (plan D5): `legacy y` changes nothing but the guard.

    With ldmodel 1 the cross sections are identical and the effective settings differ
    only in the legacy line.
    """
    for name in ("xs100000.tot", "nonelastic.tot", "xs200000.tot"):
        assert _data_lines(small_runs["ld1"] / name) == _data_lines(
            small_runs["ld1_legacy"] / name
        )
    diff = _settings_diff(small_runs["ld1"], small_runs["ld1_legacy"])
    assert {line.split()[0] for line in diff} == {"legacy"}


@pytest.mark.talys
def test_ldmodel_3_needs_legacy(small_runs: dict[str, Path]) -> None:
    """Without legacy TALYS stops (exit 0!) with an error; with legacy it runs."""
    failed = parse_talys_out((small_runs["ld3_no_legacy"] / "talys.out").read_text())
    assert failed.errors
    assert "legacy y" in failed.errors[0]
    assert not (small_runs["ld3_no_legacy"] / "xs100000.tot").exists()
    ok = parse_talys_out((small_runs["ld3_legacy"] / "talys.out").read_text())
    assert ok.successful
    assert not ok.errors


@pytest.mark.talys
def test_ldmodel_7_runs_and_8_is_rejected(small_runs: dict[str, Path]) -> None:
    """T1.4 (plan D3, D10): ldmodel 7 runs without legacy; ldmodel 8 is rejected.

    ldmodel 7 sets ldmodelCN 7 too, which the manual's range (1-6) would forbid. ldmodel
    8 is listed in the manual but fails the range check of this build.
    """
    ld7 = parse_talys_out((small_runs["ld7"] / "talys.out").read_text())
    assert ld7.successful
    assert not ld7.errors
    ld8 = parse_talys_out((small_runs["ld8"] / "talys.out").read_text())
    assert ld8.errors
    assert not ld8.successful


@pytest.mark.talys
def test_default_equals_ld1_and_runs_are_deterministic(small_runs: dict[str, Path]) -> None:
    """T1.8: TALYS's default level density is ldmodel 1, and a rerun is identical."""
    for name in ("xs100000.tot", "nonelastic.tot"):
        assert _data_lines(small_runs["default"] / name) == _data_lines(small_runs["ld1"] / name)
        assert _data_lines(small_runs["default"] / name) == _data_lines(
            small_runs["default_again"] / name
        )


@pytest.mark.talys
def test_outgamma_only_adds_output(small_runs: dict[str, Path]) -> None:
    """The diagnostic decks (outgamma y) give the same cross sections as the others."""
    for name in ("xs100000.tot", "nonelastic.tot"):
        assert _data_lines(small_runs["global"] / name) == _data_lines(
            small_runs["global_outgamma"] / name
        )


@pytest.mark.talys
def test_psfglobal_changes_photoabsorption(small_runs: dict[str, Path]) -> None:
    """T1.5: the data-independent PSF gives a different sigma_abs from the tuned default."""
    default = parse_yandf((small_runs["default"] / "nonelastic.tot").read_text()).data
    glob = parse_yandf((small_runs["global"] / "nonelastic.tot").read_text()).data
    assert not np.allclose(default.iloc[:, 1], glob.iloc[:, 1], rtol=1e-3)


# ---- group (b): the full set of parsed runs -----------------------------------------------------


def _load(name: str) -> pd.DataFrame:
    path = TALYS_OUT / name
    if not path.is_file():
        pytest.skip(f"{path} not built (run nnxs talys-run and nnxs talys-parse)")
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def xs() -> pd.DataFrame:
    """Parsed cross sections of every run."""
    return _load("talys_xs.parquet")


@pytest.fixture(scope="module")
def runs() -> pd.DataFrame:
    """One row per parsed run."""
    return _load("talys_runs.parquet")


@pytest.fixture(scope="module")
def targets() -> pd.DataFrame:
    """Targets with thresholds and SMLO-systematics GDR parameters."""
    path = ROOT / cfg.data.paths.processed / "targets.parquet"
    if not path.is_file():
        pytest.skip("built data absent: run `uv run nnxs all` first")
    return pd.read_parquet(path)


@pytest.mark.data
def test_every_variant_and_target_was_run(runs: pd.DataFrame, targets: pd.DataFrame) -> None:
    """Each variant has one ok run per target in its scope (178 or 55 lanthanides)."""
    counts = runs.groupby("variant").size()
    n_lanthanides = int(targets["is_lanthanide"].sum())
    for variant in VARIANTS:
        expected = len(targets) if variant.scope == "all" else n_lanthanides
        assert counts.get(variant.name, 0) == expected, variant.name


@pytest.mark.data
def test_physics_invariants_hold_for_every_run(
    xs: pd.DataFrame, runs: pd.DataFrame, targets: pd.DataFrame
) -> None:
    """T1.6: thresholds, Q-values, channel sums, TRK, GDR peak position.

    Failures other than the documented exceptions (plan D18, D20) are errors.
    """
    problems = mark_known_exceptions(physics_checks(xs, runs, targets))
    assert problems[~problems["known_exception"]].empty, problems[~problems["known_exception"]]


@pytest.mark.data
def test_effective_settings(runs: pd.DataFrame) -> None:
    """What TALYS actually used (read from talys.out, not assumed from the manual)."""
    assert (runs["setting_strength"] == "9").all()  # plan D2
    for variant in VARIANTS:  # explicit collective enhancement only where asked for (1.0a)
        keywords = dict(variant.all_keywords())
        sel = runs[runs["variant"] == variant.name]
        assert (sel["setting_colenhance"] == keywords.get("colenhance", "n")).all(), variant.name
        if "setting_kvibmodel" in sel:
            assert (sel["setting_kvibmodel"] == keywords.get("kvibmodel", "2")).all()
    assert (runs["setting_gnorm"] == "n").all()
    is_global = runs["variant"].str.startswith("global")
    assert (runs.loc[is_global, "setting_psfglobal"] == "y").all()
    assert (runs.loc[~is_global, "setting_psfglobal"] == "n").all()
    for variant in VARIANTS:
        sel = runs[runs["variant"] == variant.name]
        expected_ld = str(variant.ldmodel or 1)
        assert (sel["setting_ldmodel"] == expected_ld).all(), variant.name
        expected_legacy = "y" if dict(variant.all_keywords()).get("legacy") else "n"
        assert (sel["setting_legacy"] == expected_legacy).all(), variant.name


def _abs_by_variant(xs: pd.DataFrame, variant: str) -> pd.Series:
    sel = xs[xs["variant"] == variant]
    return sel.set_index(["z", "a", "energy_mev"])["xs_abs_mb"]


@pytest.mark.data
def test_level_density_barely_changes_photoabsorption_with_global_psf(
    xs: pd.DataFrame, targets: pd.DataFrame
) -> None:
    """With psfglobal y, sigma_abs depends on the LD model only through T = sqrt(e/a) (D20).

    The tabulated SMLO strength is interpolated in a temperature built from the level
    density parameter a (fstrength.f90 ~233-236), so sigma_abs is not exactly identical
    across ldmodels (plan D20, found 2026-12-09; the earlier claim of identity was wrong).
    Measured on all lanthanide runs: |ln ratio| to 'global' <= 0.06 at E >= S_n and
    <= 0.003 above 12 MeV, and in W1 the change of sigma(g,n) is many times larger than
    that of sigma_abs, so the global_ldN comparison is still an LD comparison in the data.
    """
    reference = _abs_by_variant(xs, "global")
    names = [f"global_ld{n}" for n in range(2, 8)]
    names += [n for n in ENHANCEMENT_REFERENCES if n in set(xs["variant"])]  # once run
    for name in names:
        other = _abs_by_variant(xs, name).dropna()  # D20: one NaN energy for Yb-173
        ratio = np.abs(np.log(other.to_numpy() / reference.loc[other.index].to_numpy()))
        points = other.reset_index().merge(targets[["z", "a", "s_n"]], on=["z", "a"], how="left")
        energy = points["energy_mev"].to_numpy()
        assert ratio[energy >= points["s_n"].to_numpy()].max() <= 0.06, name
        assert ratio[energy >= 12.0].max() <= 0.003, name


@pytest.mark.data
def test_default_psf_couples_photoabsorption_to_ldmodel(xs: pd.DataFrame) -> None:
    """Plan D9: with the default PSF, ldmodel changes sigma_abs (the wtable factor)."""
    reference = _abs_by_variant(xs, "default")
    other = _abs_by_variant(xs, "ld2")
    ratio = other.to_numpy() / reference.loc[other.index].to_numpy()
    big = reference.loc[other.index].to_numpy() > 5.0
    assert np.max(np.abs(ratio[big] - 1)) > 0.1


# ---- the PSF tables of the TALYS structure database (psfglobal y vs n) ----------------------


@pytest.fixture(scope="module")
def structure() -> Path:
    """TALYS's structure database next to the executable."""
    path = structure_dir(_executable())
    if not (path / "gamma" / "smlo2019global").is_dir():
        pytest.skip(f"no TALYS structure database at {path}")
    return path


@pytest.mark.talys
def test_global_psf_table_is_our_smlo_systematics(structure: Path, targets: pd.DataFrame) -> None:
    """T1.5: smlo2019global (psfglobal y) = our SMLO systematics with deflib deformation.

    Compared for every target over its GDR window. Measured 2026-12-07: max deviation
    0.51 % (over 178 targets), median ~0.1 %. That is tiny next to the 6-39 % effects of
    the tuned table and of the LD-dependent width factor, so the `global` TALYS variant and
    our features describe the same, data-independent GDR. (The residual 0.5 % is not only
    the 4-digit rounding of the table; small differences of constants are likely, but
    were not traced.)
    """
    worst, deviations = 0.0, []
    for row in targets.to_dict("records"):
        z, a = int(row["z"]), int(row["a"])
        table = read_structure_psf(structure, "smlo2019global", z)[a]
        params = gdr_systematics(z, a, float(row["beta2_deflib"]), LorentzianModel.SMLO)
        lo = params.components[0].energy - params.components[0].width / 2
        hi = params.components[-1].energy + params.components[-1].width / 2
        sel = table[(table["energy_mev"] >= lo) & (table["energy_mev"] <= hi)]
        theirs = sel["energy_mev"] * sel["f_t0_mb_per_mev"]
        ours = photoabsorption_cross_section(sel["energy_mev"].to_numpy(), params)
        relative = np.abs(theirs.to_numpy() / ours - 1)
        worst = max(worst, float(np.max(relative)))
        deviations.append(float(np.median(relative)))
    assert worst < 0.01
    assert np.median(deviations) < 0.002


@pytest.mark.talys
def test_tuned_psf_table_uses_experimental_gdr_fits(
    structure: Path, targets: pd.DataFrame
) -> None:
    """Plan D4 (leakage): the tuned table (psfglobal n) is fitted to measured data.

    smlo2019 differs from the global table exactly for the targets with an experimental
    GDR fit in RIPL, and only for them.
    """
    experimental = ripl.load_gdr_experimental(cfg.data)
    with_fit = set(zip(experimental["z"], experimental["a"], strict=True))
    for row in targets.to_dict("records"):
        z, a = int(row["z"]), int(row["a"])
        tuned = read_structure_psf(structure, "smlo2019", z)[a]["f_t0_mb_per_mev"]
        glob = read_structure_psf(structure, "smlo2019global", z)[a]["f_t0_mb_per_mev"]
        differs = not np.allclose(tuned.to_numpy(), glob.to_numpy(), rtol=1e-6)
        assert differs is ((z, a) in with_fit), (z, a)
