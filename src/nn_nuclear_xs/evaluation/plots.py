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

"""Standard plots of an evaluation.

* :func:`plot_cross_section`: sigma(gamma,n) against **photon energy** for one nucleus:
  data with error bars coloured by facility class, the model (with its interval band if
  given), an optional TALYS curve, and S_n / S_2n marked. (The thesis's Figure 7 plotted
  against the point index by mistake; here the x values are always the energies.)
* :func:`plot_prediction`: a grid prediction (ensemble mean and band) with optional data.
* :func:`plot_residual_heatmap`: median ln(pred/exp) per nucleus and window.
* :func:`plot_reliability`: observed against nominal coverage of prediction intervals.

Figures are built with matplotlib's object API (``Figure``), so no GUI backend is needed
and nothing global is changed.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log
from matplotlib.figure import Figure

from nn_nuclear_xs.evaluation.windows import WINDOW_ORDER

SOURCE_COLOURS: dict[str, str] = {
    "LCS": "#1b9e77",
    "ARAD": "#d95f02",
    "BREMS": "#7570b3",
    "TAGGED": "#e7298a",
    "OTHER": "#666666",
    "CAPTURE-GAMMA": "#a6761d",
}


def plot_cross_section(  # noqa: PLR0913 - keyword-only options
    points: pd.DataFrame,
    title: str,
    *,
    pred_column: str = "pred_mb",
    interval_columns: tuple[str, str] | None = None,
    curve: pd.DataFrame | None = None,
    curve_label: str = "TALYS",
) -> Figure:
    """sigma(gamma,n) of one nucleus against photon energy.

    ``points`` (one nucleus) needs ``energy_mev``, ``sigma_norm_mb``, ``dy``,
    ``source_class``, ``s_n``, ``s_2n`` and ``pred_column``. ``curve`` (optional) has
    ``energy_mev`` and ``xs_mb``.
    """
    fig = Figure(figsize=(7, 4.5))
    ax = fig.add_subplot()
    data = points.sort_values("energy_mev")
    for source, grp in data.groupby("source_class"):
        ax.errorbar(
            grp["energy_mev"],
            grp["sigma_norm_mb"],
            yerr=grp["dy"],
            fmt="o",
            ms=3,
            lw=0.8,
            color=SOURCE_COLOURS.get(str(source), "#000000"),
            label=f"data ({source})",
        )
    model = data.drop_duplicates("energy_mev")
    ax.plot(model["energy_mev"], model[pred_column], "-", color="black", lw=1.5, label="model")
    if interval_columns is not None:
        lo, hi = interval_columns
        ax.fill_between(model["energy_mev"], model[lo], model[hi], color="black", alpha=0.15)
    if curve is not None:
        ax.plot(
            curve["energy_mev"], curve["xs_mb"], "--", color="#e6ab02", lw=1.2, label=curve_label
        )
    for column, label in (("s_n", "S$_n$"), ("s_2n", "S$_{2n}$")):
        value = float(data[column].iloc[0])
        ax.axvline(value, color="grey", ls=":", lw=1)
        ax.text(value, ax.get_ylim()[1] * 0.95, f" {label}", color="grey", va="top")
    ax.set_xlabel("photon energy E$_\\gamma$ (MeV)")
    ax.set_ylabel("$\\sigma(\\gamma,n)$ (mb)")
    ax.set_title(title)
    ax.legend(fontsize=7)
    return fig


def plot_prediction(
    grid: pd.DataFrame,
    title: str,
    *,
    data: pd.DataFrame | None = None,
    curve: pd.DataFrame | None = None,
    curve_label: str = "TALYS",
) -> Figure:
    """Ensemble prediction on an energy grid (mean and +-1 std band), with optional data.

    ``grid`` (one nucleus) needs ``energy_mev``, ``pred_mean_mb``, ``pred_std_mb`` (or the
    Phase 4 predictive sd ``pred_sd_mb``, preferred when present),
    ``s_n``, ``s_2n``; ``data`` (optional) needs ``energy_mev``, ``sigma_norm_mb``,
    ``d_sigma_norm_mb`` and ``source_class``.
    """
    fig = Figure(figsize=(7, 4.5))
    ax = fig.add_subplot()
    g = grid.sort_values("energy_mev")
    if data is not None:
        for source, grp in data.groupby("source_class"):
            ax.errorbar(
                grp["energy_mev"],
                grp["sigma_norm_mb"],
                yerr=grp["d_sigma_norm_mb"].fillna(0.0),
                fmt="o",
                ms=3,
                lw=0.8,
                color=SOURCE_COLOURS.get(str(source), "#000000"),
                label=f"data ({source})",
            )
    mean = g["pred_mean_mb"]
    ax.plot(g["energy_mev"], mean, "-", color="black", lw=1.5, label="model (seed mean)")
    if "pred_sd_mb" in g:  # Phase 4: predictive sd of the cross section (+-1 sd)
        sd = g["pred_sd_mb"]
        ax.fill_between(
            g["energy_mev"],
            (mean - sd).clip(lower=0),
            mean + sd,
            color="black",
            alpha=0.15,
            label="predictive ±1 sd",
        )
    else:  # point models: seed spread only
        std = g["pred_std_mb"]
        ax.fill_between(g["energy_mev"], mean - std, mean + std, color="black", alpha=0.15)
    if curve is not None:
        ax.plot(
            curve["energy_mev"], curve["xs_mb"], "--", color="#e6ab02", lw=1.2, label=curve_label
        )
    for column, label in (("s_n", "S$_n$"), ("s_2n", "S$_{2n}$")):
        value = float(g[column].iloc[0])
        ax.axvline(value, color="grey", ls=":", lw=1)
        ax.text(value, ax.get_ylim()[1] * 0.95, f" {label}", color="grey", va="top")
    ax.set_xlim(left=max(0.0, float(g["s_n"].iloc[0]) - 1.0))
    ax.set_xlabel("photon energy E$_\\gamma$ (MeV)")
    ax.set_ylabel("$\\sigma(\\gamma,n)$ (mb)")
    ax.set_title(title)
    ax.legend(fontsize=7)
    return fig


def plot_residual_heatmap(per_nucleus: pd.DataFrame, metric: str = "ln_bias") -> Figure:
    """Heat-map of a per-(nucleus, window) metric; rows = nuclei, columns = windows."""
    table = per_nucleus.pivot_table(index="nucleus", columns="window", values=metric)
    columns = [w.value for w in WINDOW_ORDER if w.value in table.columns]
    table = table[columns]
    fig = Figure(figsize=(5, max(3.0, 0.18 * len(table))))
    ax = fig.add_subplot()
    limit = float(np.nanmax(np.abs(table.to_numpy()))) if table.size else 1.0
    image = ax.imshow(table.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(columns)), columns, rotation=30, fontsize=7)
    ax.set_yticks(range(len(table)), list(table.index), fontsize=6)
    fig.colorbar(image, ax=ax, label=metric)
    ax.set_title(f"{metric} per nucleus and window")
    return fig


def plot_reliability(nominal: Sequence[float], observed: Sequence[float]) -> Figure:
    """Observed against nominal coverage; the diagonal is perfect calibration."""
    fig = Figure(figsize=(4, 4))
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.plot(nominal, observed, "o-")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("observed coverage")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig


def save(fig: Figure, path: Path) -> Path:
    """Write a figure (format from the suffix) and log where."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    log.debug("Saved plot {}", path)
    return path
