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

"""TALYS decks, runner, checker, parser and physics checks (plan Phase 1: T1.1, T1.2, T1.7).

No TALYS installation is needed: real TALYS-2.2 outputs are used as golden fixtures
(``tests/fixtures/talys/``, Nd-144, 2026-11-29) and a small fake executable stands in for
TALYS when the runner is tested. Tests that run the real TALYS are in
``tests/integration/test_talys_runs.py``.
"""

import json
import shutil
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_nuclear_xs.config.data import DataConfig, DataPaths
from nn_nuclear_xs.config.talys import TalysConfig
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.sources.talys import (
    VARIANTS,
    VARIANTS_BY_NAME,
    deck_text,
    energy_grid,
    find_run_dirs,
    is_complete,
    needs_legacy,
    run_talys,
    write_talys_inputs,
)
from nn_nuclear_xs.sources.talys_results import (
    ENHANCEMENT_REFERENCES,
    KNOWN_PHYSICS_EXCEPTIONS,
    check_run,
    check_runs,
    ld_sensitivity,
    mark_known_exceptions,
    parse_runs,
    parse_talys_out,
    parse_yandf,
    physics_checks,
    reference_variant,
    setting_value,
    structure_checksums,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "talys"
VERSION = TalysConfig().expected_version

# ---- T1.1: legacy rule, variants, energy grid, decks ------------------------------------


@pytest.mark.parametrize(("ldmodel", "expected"), [(n, n in {3, 4, 6}) for n in range(1, 8)])
def test_legacy_rule_for_ldmodel(ldmodel: int, expected: bool) -> None:  # noqa: FBT001
    """TALYS-2.2 (checkvalue.f90) refuses ldmodel 3, 4, 6 without `legacy y`."""
    assert needs_legacy(ldmodel=ldmodel) is expected


@pytest.mark.parametrize(("strength", "expected"), [(n, n <= 7) for n in range(1, 14)])
def test_legacy_rule_for_strength(strength: int, expected: bool) -> None:  # noqa: FBT001
    """Strength <= 7 needs legacy; 8-13 do not (the source, not the manual's '8 or 9')."""
    assert needs_legacy(strength=strength) is expected


@pytest.mark.parametrize(
    ("strength_m1", "expected"),
    [(1, True), (2, True), (3, False), (4, True), (8, False), (10, False), (12, False)],
)
def test_legacy_rule_for_strength_m1(strength_m1: int, expected: bool) -> None:  # noqa: FBT001
    """strengthM1 must be 3, 8, 10, 11 or 12 without legacy."""
    assert needs_legacy(strength_m1=strength_m1) is expected


def test_defaults_never_need_legacy() -> None:
    """TALYS defaults (ldmodel 1, strength 9, strengthM1 3) run without legacy."""
    assert not needs_legacy()


def test_variant_set() -> None:
    """Names, scopes, legacy only where needed, psfglobal exactly on the global variants."""
    names = [v.name for v in VARIANTS]
    assert len(names) == len(set(names))
    assert names[:2] == ["default", "global"]
    assert {f"ld{n}" for n in range(2, 8)} <= set(names)
    assert {f"global_ld{n}" for n in range(2, 8)} <= set(names)
    # identical to default/global by construction, and ldmodel 8 is rejected by TALYS
    assert not {"ld1", "global_ld1", "ld8", "global_ld8"} & set(names)
    for variant in VARIANTS:
        keywords = dict(variant.all_keywords())
        assert ("legacy" in keywords) is (variant.ldmodel in {3, 4, 6}), variant.name
        assert (keywords.get("psfglobal") == "y") is variant.name.startswith("global")
        assert variant.psf_data_independent is variant.name.startswith("global")
        # explicit collective enhancement only on the EGSM-type variants (plan 1.0a)
        has_col = keywords.get("colenhance") == "y"
        assert has_col is (variant.name in ENHANCEMENT_REFERENCES), variant.name
        assert ("kvibmodel" in keywords) is variant.name.endswith(("egsm", "egsmcol"))
    assert VARIANTS_BY_NAME["default"].scope == "all"
    assert VARIANTS_BY_NAME["global"].scope == "all"


def test_egsm_variants() -> None:
    """EGSM-like = GSM + explicit Krot x Kvib with the liquid-drop Kvib.

    Each enhancement variant differs from its reference only in the enhancement.
    """
    egsm = dict(VARIANTS_BY_NAME["global_egsm"].all_keywords())
    assert egsm == {
        "psfglobal": "y",
        "ldmodel": "3",
        "colenhance": "y",
        "kvibmodel": "1",
        "legacy": "y",
    }
    for name, ref in ENHANCEMENT_REFERENCES.items():
        variant = VARIANTS_BY_NAME[name]
        assert variant.scope == "lanthanides"
        assert variant.ldmodel == VARIANTS_BY_NAME[ref].ldmodel, name
        extra = set(variant.all_keywords()) - set(VARIANTS_BY_NAME[ref].all_keywords())
        assert {k for k, _ in extra} <= {"colenhance", "kvibmodel"}, name
        assert reference_variant(name) == ref
    deck = deck_text(Nuclide(62, 149), VARIANTS_BY_NAME["global_egsm"])
    assert "colenhance y" in deck.splitlines()
    assert "kvibmodel 1" in deck.splitlines()


def test_energy_grid_has_fine_threshold_region() -> None:
    """Strictly increasing, 4-30 MeV, S_n itself and 0.05 MeV steps up to S_n + 2."""
    config = TalysConfig()
    s_n = 5.871
    grid = energy_grid(s_n, config)
    assert np.all(np.diff(grid) > 0)
    assert grid[0] == pytest.approx(4.0)
    assert grid[-1] == pytest.approx(30.0)
    assert s_n in grid
    fine = grid[(grid >= s_n) & (grid <= s_n + 2.0 + 1e-9)]
    assert np.allclose(np.diff(fine).max(), 0.05, atol=1e-9)
    assert len(grid) <= 600
    # a threshold on the coarse grid does not create duplicates
    assert len(np.unique(energy_grid(8.0, config))) == len(energy_grid(8.0, config))


def test_deck_text() -> None:
    """The four main keywords, channels, the variant's keywords, legacy, diagnostics."""
    ld3 = deck_text(Nuclide(62, 149), VARIANTS_BY_NAME["ld3"])
    assert ld3.splitlines() == [
        "projectile g",
        "element sm",
        "mass 149",
        "energy energies",
        "channels y",
        "filechannels y",
        "ldmodel 3",
        "legacy y",
    ]
    diagnostic = deck_text(Nuclide(60, 144), VARIANTS_BY_NAME["global"], diagnostic=True)
    assert diagnostic.splitlines()[-2:] == ["psfglobal y", "outgamma y"]


def _targets_dir(tmp_path: Path) -> DataConfig:
    """A DataConfig whose processed/targets.parquet holds two lanthanides and Sn-120."""
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame(
        {
            "z": [50, 60, 62],
            "a": [120, 144, 149],
            "s_n": [9.105, 7.817, 5.871],
            "s_2n": [15.59, 14.17, 13.86],
            "has_gamma_n_data": [True, True, True],
            "is_lanthanide": [False, True, True],
        }
    ).to_parquet(processed / "targets.parquet")
    return DataConfig(paths=DataPaths(processed=processed))


def test_write_talys_inputs(tmp_path: Path) -> None:
    """Decks per variant scope, energy files, variants.json and targets.csv."""
    root = write_talys_inputs(_targets_dir(tmp_path), TalysConfig(), tmp_path / "runs")
    dirs = find_run_dirs(root)
    per_variant = pd.Series([d.parent.name for d in dirs]).value_counts()
    assert per_variant["default"] == 3
    assert per_variant["ld3"] == 2
    assert (root / "global" / "Sn-120" / "talys.inp").is_file()
    assert not (root / "ld3" / "Sn-120").exists()
    energies = np.loadtxt(root / "default" / "Sm-149" / "energies")
    assert np.allclose(energies, energy_grid(5.871, TalysConfig()))
    # the diagnostic flag only on the configured nuclei, only in default/global
    assert "outgamma y" in (root / "default" / "Nd-144" / "talys.inp").read_text()
    assert "outgamma y" not in (root / "ld2" / "Nd-144" / "talys.inp").read_text()
    assert "outgamma y" not in (root / "default" / "Sn-120" / "talys.inp").read_text()
    manifest = json.loads((root / "variants.json").read_text())
    assert [v["name"] for v in manifest["variants"]] == [v.name for v in VARIANTS]
    assert len(pd.read_csv(root / "targets.csv")) == 3


def test_write_selected_variants_only(tmp_path: Path) -> None:
    """--variants writes only those variants."""
    root = write_talys_inputs(
        _targets_dir(tmp_path), TalysConfig(), tmp_path / "runs", variants=["global"]
    )
    assert {d.parent.name for d in find_run_dirs(root)} == {"global"}


# ---- T1.2: parsers on real TALYS-2.2 output ----------------------------------------------


def test_parse_yandf_golden() -> None:
    """Header fields and data of a real xs100000.tot (Nd-144 (g,n))."""
    table = parse_yandf((FIXTURES / "xs100000.tot").read_text())
    assert table.header["header.source"] == "TALYS-2.2"
    assert table.header["reaction.type"] == "(g,n)"
    assert float(table.header["reaction.Q-value [MeV]"]) == pytest.approx(-7.817035)
    assert float(table.header["reaction.E-threshold [MeV]"]) == pytest.approx(7.817035)
    assert table.header["reaction.residual.nuclide"] == "Nd143"
    assert len(table.data) == int(table.header["reaction.datablock.entries"])
    assert list(table.data.columns) == ["E", "xs", "gamma_xs", "xs/res.prod.xs"]
    # zero below threshold, the peak value of this run
    assert (table.data.loc[table.data["E"] < 7.817, "xs"] == 0).all()
    assert table.data["xs"].max() == pytest.approx(275.2623, rel=1e-6)


def test_parse_talys_out_golden() -> None:
    """Version, success, and the effective settings of a real run."""
    out = parse_talys_out((FIXTURES / "talys.out").read_text())
    assert out.version == VERSION
    assert out.successful
    assert out.errors == ()
    settings = {k: setting_value(out.defaults, k) for k in ("strength", "psfglobal", "legacy")}
    # strength 9 although the manual's keyword page says 8 (plan D2)
    assert settings == {"strength": "9", "psfglobal": "n", "legacy": "n"}
    assert setting_value(out.defaults, "ldmodel") == "1"
    assert setting_value(out.defaults, "gnorm") == "n"
    assert setting_value(out.defaults, "no-such-keyword") is None
    assert any(line.startswith("maxlevelsbin g") for line in out.defaults)


def test_parse_talys_out_error() -> None:
    """The real ld3 failure of 2026-11-29: an error, no success line, no settings."""
    out = parse_talys_out((FIXTURES / "talys_ld3_error.out").read_text())
    expected = (
        "TALYS-error: ldmodelCN = 1, 2, 5, or 7 are recommended. If you want to use legacy "
        "models put legacy y"
    )
    assert out.errors == (expected,)
    assert not out.successful


# ---- runner and checker with a fake TALYS (T1.7) ------------------------------------------

_FAKE_TALYS = """#!/usr/bin/env bash
# stand-in for TALYS: copies golden outputs, or fails like TALYS does (exit 0!)
deck=$(cat)
if [[ "$deck" == *"ldmodel 3"* && "$deck" != *"legacy y"* ]]; then
  cp "{fixtures}/talys_ld3_error.out" /dev/stdout
  exit 0
fi
cp "{fixtures}/talys.out" /dev/stdout
cp "{fixtures}/xs100000.tot" "{fixtures}/nonelastic.tot" .
"""


@pytest.fixture
def fake_talys(tmp_path: Path) -> Path:
    """An executable that behaves like TALYS on the Nd-144 fixture."""
    path = tmp_path / "fake_talys"
    path.write_text(_FAKE_TALYS.format(fixtures=FIXTURES))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _run_dir(root: Path, variant: str, deck: str) -> Path:
    run_dir = root / variant / "Nd-144"
    run_dir.mkdir(parents=True)
    (run_dir / "talys.inp").write_text(deck)
    shutil.copy(FIXTURES / "energies", run_dir / "energies")
    return run_dir


def test_runner_checker_and_resume(tmp_path: Path, fake_talys: Path) -> None:
    """Runs are recorded, TALYS errors are caught although the exit status is 0, reruns skip."""
    root = tmp_path / "runs"
    good = _run_dir(root, "default", deck_text(Nuclide(60, 144), VARIANTS_BY_NAME["default"]))
    bad_deck = deck_text(Nuclide(60, 144), VARIANTS_BY_NAME["ld3"]).replace("legacy y\n", "")
    bad = _run_dir(root, "ld3", bad_deck)

    results = run_talys(find_run_dirs(root), fake_talys, jobs=2)
    assert sorted(r.returncode for r in results) == [0, 0]
    assert is_complete(good)
    assert is_complete(bad)  # the process finished; only the checker sees the error
    status = check_runs(root, VERSION).set_index("variant")["status"]
    assert status.to_dict() == {"default": "ok", "ld3": "talys-error"}
    assert (root / "run_status.csv").is_file()

    assert run_talys(find_run_dirs(root), fake_talys, jobs=2) == []  # resume: nothing to do
    (good / "energies").write_text("8.0\n")  # the deck changed after the run
    assert not is_complete(good)
    assert check_run(good, VERSION)[0] == "stale"


@pytest.mark.parametrize(
    ("damage", "expected"),
    [
        ("remove_xs", "missing-output"),
        ("truncate_out", "incomplete"),
        ("other_version", "wrong-version"),
        ("short_energies", "energy-mismatch"),
        ("no_output", "not-run"),
    ],
)
def test_checker_detects_each_failure(
    tmp_path: Path, fake_talys: Path, damage: str, expected: str
) -> None:
    """T1.7: each kind of broken run gets its own status."""
    root = tmp_path / "runs"
    run_dir = _run_dir(root, "default", deck_text(Nuclide(60, 144), VARIANTS_BY_NAME["default"]))
    run_talys([run_dir], fake_talys, jobs=1)
    assert check_run(run_dir, VERSION) == ("ok", "")
    out = run_dir / "talys.out"
    if damage == "remove_xs":
        (run_dir / "xs100000.tot").unlink()
    elif damage == "truncate_out":
        out.write_text("\n".join(out.read_text().splitlines()[:50]))
    elif damage == "other_version":
        out.write_text(out.read_text().replace("TALYS-2.2", "TALYS-2.0"))
    elif damage == "short_energies":
        (run_dir / "nonelastic.tot").write_text(
            "\n".join((run_dir / "nonelastic.tot").read_text().splitlines()[:-3]) + "\n"
        )
    elif damage == "no_output":
        out.unlink()
    assert check_run(run_dir, VERSION)[0] == expected


# ---- parsing, physics checks, sensitivity --------------------------------------------------


def test_parse_runs_writes_tables(tmp_path: Path, fake_talys: Path) -> None:
    """Parsed tables: one row per energy; settings recorded; manifest with file hashes."""
    root = tmp_path / "runs"
    run_dir = _run_dir(root, "default", deck_text(Nuclide(60, 144), VARIANTS_BY_NAME["default"]))
    run_talys([run_dir], fake_talys, jobs=1)
    parsed = parse_runs(root, check_runs(root, VERSION), tmp_path / "out")
    assert len(parsed.xs) == 105
    assert parsed.xs["xs_g2n_mb"].eq(0).all()  # file absent in the fixture -> closed channel
    run = parsed.runs.iloc[0]
    assert (run["z"], run["a"], run["setting_strength"]) == (60, 144, "9")
    assert run["q_gn_mev"] == pytest.approx(-7.817035)
    manifest = json.loads((tmp_path / "out" / "talys_manifest.json").read_text())
    assert manifest["talys_versions"] == [VERSION]
    assert "default/Nd-144/xs100000.tot" in manifest["file_sha256"]


def _synthetic(variant: str, absorbed_scale: float = 1.0) -> pd.DataFrame:
    """A physically sensible Nd-144 run on a coarse grid."""
    e = np.arange(4.0, 30.01, 0.25)
    absorbed = absorbed_scale * 300.0 * (e * 4.5) ** 2 / ((e**2 - 15.0**2) ** 2 + (e * 4.5) ** 2)
    gn = np.where(e >= 7.817, absorbed, 0.0) * np.where(e < 14.17, 1.0, 0.3)
    g2n = np.where(e >= 14.17, 0.6 * absorbed, 0.0)
    return pd.DataFrame(
        {
            "variant": variant,
            "z": 60,
            "a": 144,
            "energy_mev": e,
            "xs_gn_mb": gn,
            "xs_g2n_mb": g2n,
            "xs_gnp_mb": 0.0,
            "xs_gg_mb": 0.0,
            "xs_abs_mb": absorbed,
        }
    )


TARGETS = pd.DataFrame(
    {
        "z": [60],
        "a": [144],
        "s_n": [7.817],
        "s_2n": [14.17],
        "gdr_e1": [14.5],
        "gdr_w1": [4.6],
        "gdr_s2": [0.0],
        "gdr_e2": [14.5],
        "gdr_w2": [4.6],
    }
)
RUNS = pd.DataFrame({"variant": ["default"], "z": [60], "a": [144], "q_gn_mev": [-7.8170]})


def test_physics_checks_pass_on_sensible_run() -> None:
    """A run obeying every invariant gives no problem."""
    assert physics_checks(_synthetic("default"), RUNS, TARGETS).empty


@pytest.mark.parametrize(
    ("mutate", "check"),
    [
        (lambda d: d.assign(xs_gn_mb=d["xs_gn_mb"] + 1.0), "gn_below_sn"),
        (lambda d: d.assign(xs_g2n_mb=d["xs_g2n_mb"] + 1.0), "g2n_below_s2n"),
        (lambda d: d.assign(xs_gn_mb=d["xs_gn_mb"] * 1.5), "gn_over_abs"),
        (lambda d: d.assign(xs_abs_mb=d["xs_abs_mb"] * 3.0), "trk"),
        (
            lambda d: d.assign(xs_abs_mb=np.where(d["energy_mev"] == 25.0, 900.0, d["xs_abs_mb"])),
            "abs_peak",
        ),
    ],
)
def test_physics_checks_detect_violations(mutate, check: str) -> None:  # noqa: ANN001
    """Each invariant is enforced by its own check."""
    problems = physics_checks(mutate(_synthetic("default")), RUNS, TARGETS)
    assert check in set(problems["check"])


def test_physics_check_q_value() -> None:
    """A Q-value 10 keV off -S_n is reported."""
    runs = RUNS.assign(q_gn_mev=-7.827)
    assert set(physics_checks(_synthetic("default"), runs, TARGETS)["check"]) == {"q_value"}


def test_known_exceptions_are_exact_and_documented() -> None:
    """D18: only the listed (variant, Z, A, check) are excused, each with a reason."""
    problems = pd.DataFrame(
        {
            "variant": ["default", "global", "ld3"],
            "z": [47, 47, 64],
            "a": [109, 109, 157],
            "check": ["trk", "trk", "gn_over_abs"],
            "detail": ["0.79 x TRK", "0.79 x TRK", "1.022"],
        }
    )
    marked = mark_known_exceptions(problems)
    assert marked["known_exception"].tolist() == [True, False, True]
    assert "psfglobal n" in marked.loc[0, "reason"]
    assert marked.loc[1, "reason"] == ""  # 'global' is data-independent: never excused
    assert all(reason for reason in KNOWN_PHYSICS_EXCEPTIONS.values())


def test_ld_sensitivity() -> None:
    """Changes of sigma(g,n) and sigma_abs against the reference variant."""
    same_abs = _synthetic("global_ld2")
    same_abs["xs_gn_mb"] *= 1.1
    changed_abs = _synthetic("ld2", absorbed_scale=1.2)
    xs = pd.concat([_synthetic("default"), _synthetic("global"), same_abs, changed_abs])
    table = ld_sensitivity(xs, TARGETS).set_index("variant")
    assert table.loc["global_ld2", "reference"] == "global"
    assert table.loc["global_ld2", "ln_rms_gn_w1"] == pytest.approx(np.log(1.1))
    assert table.loc["global_ld2", "max_abs_change_abs"] == pytest.approx(0.0)
    assert table.loc["ld2", "max_abs_change_abs"] == pytest.approx(0.2)


def test_parse_talys_out_range_error() -> None:
    """A real `ldmodel 8` run: TALYS prints only the range, without "TALYS-error" (D10)."""
    out = parse_talys_out((FIXTURES / "talys_ld8_range_error.out").read_text())
    assert out.errors == ("ldmodelcn = 8 out of range (Range: 1 <= ldmodelcn <= 7)",)
    assert not out.successful
    assert out.version == ""


def test_checker_reports_range_error_as_talys_error(tmp_path: Path) -> None:
    """The checker names the real reason rather than the missing version line."""
    run_dir = _run_dir(tmp_path, "ld8", "ldmodel 8\n")
    shutil.copy(FIXTURES / "talys_ld8_range_error.out", run_dir / "talys.out")
    status, reason = check_run(run_dir, VERSION)
    assert status == "talys-error"
    assert "ldmodelcn = 8" in reason


def test_structure_checksums(tmp_path: Path) -> None:
    """Only the files of the requested elements in the listed directories are hashed."""
    for rel in ("gamma/smlo2019/Sm.psf", "gamma/smlo2019/Nd.psf", "density/ground/gsm/Sm.ld_0.2"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel)
    sums = structure_checksums(tmp_path, [62])
    assert set(sums) == {"gamma/smlo2019/Sm.psf", "density/ground/gsm/Sm.ld_0.2"}
    assert all(len(v) == 64 for v in sums.values())
