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

"""Comparison reports over many runs: ``nnxs report <spec.toml>`` (plan 3.4 item 8).

A **model** in a report is a run configuration name (without the ``_s<seed>`` suffix
that ``nnxs train --seeds`` adds) together with its split scheme. Its **seeds** are all
complete runs of that name and scheme under ``runs/``; for a repeated seed the newest run
is used.

For every model, metric and window the report gives:

* the median over nuclei of the *seed-averaged* per-nucleus metric, with the percentile
  bootstrap interval over nuclei (metrics.summarise);
* mean +- standard deviation over seeds of the per-seed median (the seed spread);
* a paired comparison with the reference model on the nuclei both predicted: mean
  per-nucleus difference (model - reference) with its bootstrap interval and the
  Wilcoxon signed-rank p-value (metrics.paired_comparison). "better"/"worse" is written
  only when the interval excludes 0.

Spec (TOML)::

    title = "BB-NN cross-validation"
    out = "reports/bbnn_cv.md"
    reference = "bbnn_core"
    metrics = ["ln_rms", "chi2_per_point"]   # optional
    [[section]]
    title = "Nucleus 5-fold"
    scheme = "nucleus_kfold"
    models = ["bbnn_core", "gbt_core", "baseline_smlo_sys"]
    notes = "free text under the heading"     # optional
    reference = "other_model"                 # optional, this section only

A model that has no run is listed as missing (the report still renders), so a report
can be regenerated while runs are being added.
"""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.evaluation.metrics import paired_comparison, summarise
from nn_nuclear_xs.evaluation.windows import WINDOW_ORDER

SEED_SUFFIX = re.compile(r"_s\d+$")
DEFAULT_METRICS = ("ln_rms", "chi2_per_point", "ln_bias")
WINDOWS = (*(w.value for w in WINDOW_ORDER), "all")
# metrics where lower is better (ln_bias is signed: closer to 0 is better)
LOWER_IS_BETTER = frozenset({"ln_rms", "chi2_per_point"})


@dataclass(frozen=True)
class Section:
    """One table of the report: models compared under one split scheme."""

    title: str
    scheme: str
    models: tuple[str, ...]
    notes: str = ""
    reference: str = ""  # overrides the report's reference for this section


@dataclass(frozen=True)
class ReportSpec:
    """What to compare and where to write it."""

    title: str
    out: Path
    reference: str
    sections: tuple[Section, ...]
    metrics: tuple[str, ...] = DEFAULT_METRICS
    n_boot: int = 10_000
    runs_root: Path = Path("runs")
    preamble: str = ""


def load_spec(path: Path) -> ReportSpec:
    """Read a report spec (unknown keys are an error)."""
    with path.open("rb") as fh:
        raw: dict[str, Any] = tomllib.load(fh)
    known = {"title", "out", "reference", "metrics", "n_boot", "runs_root", "section", "preamble"}
    unknown = sorted(set(raw) - known)
    if unknown:
        msg = f"unknown report key(s): {unknown}"
        raise ValueError(msg)
    sections = []
    for sec in raw.get("section", []):
        extra = sorted(set(sec) - {"title", "scheme", "models", "notes", "reference"})
        if extra:
            msg = f"unknown section key(s): {extra}"
            raise ValueError(msg)
        sections.append(
            Section(
                sec["title"],
                sec["scheme"],
                tuple(sec["models"]),
                sec.get("notes", ""),
                sec.get("reference", ""),
            )
        )
    return ReportSpec(
        title=raw["title"],
        out=Path(raw["out"]),
        reference=raw["reference"],
        sections=tuple(sections),
        metrics=tuple(raw.get("metrics", DEFAULT_METRICS)),
        n_boot=int(raw.get("n_boot", 10_000)),
        runs_root=Path(raw.get("runs_root", "runs")),
        preamble=raw.get("preamble", ""),
    )


@dataclass
class RunIndex:
    """Complete runs under a root, keyed by (model name, scheme) -> {seed: run dir}."""

    runs: dict[tuple[str, str], dict[int, Path]] = field(default_factory=dict)

    @classmethod
    def scan(cls, root: Path) -> "RunIndex":
        """Index every run directory that has ``metrics_per_nucleus.csv``."""
        index = cls()
        for run_dir in sorted(root.glob("*/")):  # names start with a UTC timestamp
            config_path = run_dir / "config.toml"
            if not (run_dir / "metrics_per_nucleus.csv").is_file() or not config_path.is_file():
                continue
            with config_path.open("rb") as fh:
                config = tomllib.load(fh)
            name = SEED_SUFFIX.sub("", str(config["name"]))
            scheme = str(config.get("split", {}).get("scheme", "nucleus_kfold"))
            seed = int(config.get("seed", 0))
            index.runs.setdefault((name, scheme), {})[seed] = run_dir  # newest wins
        log.debug("Indexed {} (model, scheme) pairs under {}", len(index.runs), root)
        return index

    def get(self, name: str, scheme: str) -> dict[int, Path]:
        """Seed -> run directory (empty if none)."""
        return self.runs.get((name, scheme), {})


def seed_averaged(runs: dict[int, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-(nucleus, window) metrics averaged over seeds, and the per-seed tables stacked."""
    per_seed = pd.concat(
        [
            pd.read_csv(path / "metrics_per_nucleus.csv").assign(seed=seed)
            for seed, path in runs.items()
        ],
        ignore_index=True,
    )
    numeric = [c for c in per_seed.columns if c not in {"nucleus", "window", "seed"}]
    averaged = per_seed.groupby(["nucleus", "window"], as_index=False)[numeric].mean()
    return averaged, per_seed


def model_rows(  # noqa: PLR0913 - one model's table rows
    name: str,
    runs: dict[int, Path],
    reference: pd.DataFrame | None,
    *,
    metrics: tuple[str, ...],
    n_boot: int,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Report rows of one model: one per (metric, window)."""
    averaged, per_seed = seed_averaged(runs)
    summary = summarise(averaged, n_boot=n_boot, seed=seed, metrics=metrics).set_index(
        ["window", "metric"]
    )
    seed_medians = per_seed.groupby(["seed", "window"])[list(metrics)].median()
    rows = []
    for metric in metrics:
        for window in WINDOWS:
            if (window, metric) not in summary.index:
                continue
            s = summary.loc[(window, metric)]
            medians = seed_medians.xs(window, level="window")[metric]
            row: dict[str, Any] = {
                "model": name,
                "metric": metric,
                "window": window,
                "n_seeds": len(runs),
                "n_nuclei": int(s["n_nuclei"]),
                "median": float(s["median"]),
                "median_lo": float(s["median_lo"]),
                "median_hi": float(s["median_hi"]),
                "seed_mean": float(medians.mean()),
                "seed_std": float(medians.std(ddof=1)) if len(medians) > 1 else np.nan,
            }
            if reference is not None:
                cmp = paired_comparison(
                    averaged, reference, metric, window, n_boot=n_boot, seed=seed
                )
                row.update(
                    {
                        "diff_vs_ref": cmp.mean_difference,
                        "diff_lo": cmp.ci_low,
                        "diff_hi": cmp.ci_high,
                        "wilcoxon_p": cmp.wilcoxon_p,
                        "n_paired": cmp.n_nuclei,
                        "verdict": _verdict(metric, cmp.ci_low, cmp.ci_high),
                    }
                )
            rows.append(row)
    return rows


def _verdict(metric: str, lo: float, hi: float) -> str:
    """'better', 'worse' or 'n.s.' relative to the reference (interval must exclude 0)."""
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 <= hi:
        return "n.s."
    if metric in LOWER_IS_BETTER:
        return "better" if hi < 0 else "worse"
    return "higher" if lo > 0 else "lower"


def build_report(spec: ReportSpec) -> tuple[pd.DataFrame, str]:
    """All rows of the report and its Markdown text."""
    index = RunIndex.scan(spec.runs_root)
    all_rows: list[dict[str, Any]] = []
    lines = [f"# {spec.title}", ""]
    if spec.preamble:
        lines += [spec.preamble.strip(), ""]
    lines += [
        (
            "*Generated by `nnxs report`. Medians over nuclei of the seed-averaged "
            "per-nucleus metric, with 95 % bootstrap intervals over nuclei; seed spread = "
            f"mean ± std of the per-seed medians; Δ vs `{spec.reference}` = mean "
            "per-nucleus difference (model - reference) with its bootstrap interval and "
            "Wilcoxon p.*"
        ),
        "",
    ]
    for section in spec.sections:
        ref_name = section.reference or spec.reference
        ref_runs = index.get(ref_name, section.scheme)
        reference = seed_averaged(ref_runs)[0] if ref_runs else None
        lines += [
            f"## {section.title}",
            "",
            f"Split scheme: `{section.scheme}`; reference: `{ref_name}`.",
            "",
        ]
        if section.notes:
            lines += [section.notes.strip(), ""]
        rows: list[dict[str, Any]] = []
        missing = []
        for name in section.models:
            runs = index.get(name, section.scheme)
            if not runs:
                missing.append(name)
                continue
            ref = reference if name != ref_name else None
            rows += model_rows(name, runs, ref, metrics=spec.metrics, n_boot=spec.n_boot)
        for row in rows:
            row["section"] = section.title
        all_rows += rows
        if rows:
            lines += _markdown_tables(pd.DataFrame(rows), spec.metrics)
        if missing:
            lines += [f"Not run yet: {', '.join(f'`{m}`' for m in missing)}.", ""]
    return pd.DataFrame(all_rows), "\n".join(lines) + "\n"


def _fmt(value: float, digits: int = 3) -> str:
    return "-" if not np.isfinite(value) else f"{value:.{digits}f}"


def _markdown_tables(rows: pd.DataFrame, metrics: tuple[str, ...]) -> list[str]:
    """One table per metric: rows = models, columns = windows."""
    lines: list[str] = []
    windows = [w for w in WINDOWS if w in set(rows["window"])]
    for metric in metrics:
        sub = rows[rows["metric"] == metric]
        if sub.empty:
            continue
        lines += [
            f"**{metric}** (median over nuclei [95 % CI]; seeds: mean ± std; Δ vs reference)",
            "",
        ]
        lines.append("| model | seeds | " + " | ".join(windows) + " |")
        lines.append("|---|---|" + "---|" * len(windows))
        for model, grp in sub.groupby("model", sort=False):
            cells = []
            by_window = grp.set_index("window")
            for w in windows:
                if w not in by_window.index:
                    cells.append("")
                    continue
                r = by_window.loc[w]
                cell = f"{_fmt(r['median'])} [{_fmt(r['median_lo'])}, {_fmt(r['median_hi'])}]"
                if np.isfinite(r["seed_std"]):
                    cell += f"<br>{_fmt(r['seed_mean'])} ± {_fmt(r['seed_std'])}"
                if "diff_vs_ref" in r and isinstance(r.get("verdict"), str):
                    cell += (
                        f"<br>Δ {r['diff_vs_ref']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]"
                        f" {r['verdict']}"
                    )
                cells.append(cell)
            lines.append(
                f"| `{model}` | {int(grp['n_seeds'].iloc[0])} | " + " | ".join(cells) + " |"
            )
        lines.append("")
    return lines


def write_report(spec_path: Path) -> Path:
    """``nnxs report <spec>``: write the Markdown report and a CSV of all rows next to it."""
    spec = load_spec(spec_path)
    rows, text = build_report(spec)
    spec.out.parent.mkdir(parents=True, exist_ok=True)
    spec.out.write_text(text, encoding="utf-8")
    rows.to_csv(spec.out.with_suffix(".csv"), index=False)
    log.info("Report written to {} ({} rows)", spec.out, len(rows))
    return spec.out
