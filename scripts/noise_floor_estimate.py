#!/usr/bin/env python3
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

"""First estimate of the data noise floor per energy window (plan 5.6; to become E1).

For every nucleus with >= 2 data sets (>= 5 points each), compare the normalised cross
sections of each pair of data sets on their common energy range (linear interpolation),
ln-RMS per window; median over pairs per nucleus, then median over nuclei. One data set's
error is that value / sqrt(2) if the two sets have independent errors of equal size.

Run: uv run python scripts/noise_floor_estimate.py
"""

import numpy as np
import pandas as pd

from nn_nuclear_xs.evaluation.windows import assign_windows

WINDOWS = ("W1_threshold", "W2_flank", "W3_peak", "W4_above_s2n")
MIN_SET_POINTS = 5  # points per data set to enter a pair
MIN_OVERLAP_POINTS = 3  # points per pair (and per window) on the common energy range


def main() -> None:
    """Print the data-vs-data ln-RMS and the one-set floor per window."""
    b = pd.read_parquet("data/processed/bbnn_points.parquet")
    b["w"] = assign_windows(
        b.energy_mev,
        s_n=b.s_n,
        s_2n=b.s_2n,
        gdr_e1=b.target_gdr_e1,
        gdr_w1=b.target_gdr_w1,
        gdr_e2=b.target_gdr_e2,
        gdr_w2=b.target_gdr_w2,
        gdr_s2=b.target_gdr_s2,
    )
    b = b[b.sigma_mb > 0]
    rows = []
    for (z, a), g in b.groupby(["z", "a"]):
        ds = [d for d, h in g.groupby("dataset_id") if len(h) >= MIN_SET_POINTS]
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                s1 = g[g.dataset_id == ds[i]].sort_values("energy_mev")
                s2 = g[g.dataset_id == ds[j]].sort_values("energy_mev")
                lo = max(s1.energy_mev.min(), s2.energy_mev.min())
                hi = min(s1.energy_mev.max(), s2.energy_mev.max())
                m = s2[(s2.energy_mev >= lo) & (s2.energy_mev <= hi)]
                if len(m) < MIN_OVERLAP_POINTS:
                    continue
                ref = np.interp(m.energy_mev, s1.energy_mev, s1.sigma_norm_mb)
                ok = (ref > 0) & (m.sigma_norm_mb.to_numpy() > 0)
                d = np.log(m.sigma_norm_mb.to_numpy()[ok] / ref[ok])
                win = m.w.to_numpy()[ok]
                for w in WINDOWS:
                    dw = d[win == w]
                    if len(dw) >= MIN_OVERLAP_POINTS:
                        rows.append((z, a, w, float(np.sqrt(np.mean(dw**2)))))
    r = pd.DataFrame(rows, columns=["z", "a", "w", "lnrms"])
    per = r.groupby(["w", "z", "a"]).lnrms.median().reset_index()
    out = per.groupby("w").lnrms.agg(nuclei="size", data_vs_data="median")
    out["one_set_floor"] = out["data_vs_data"] / np.sqrt(2)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
