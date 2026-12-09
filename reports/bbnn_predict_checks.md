# BB-NN final ensemble: physics checks of the grid predictions

Source: `predictions/bbnn_core_20261208T170014Z/` (`nnxs predict configs/bbnn_core.toml --seeds 1,2,3,4,5`, 2026-12-08; git-ignored, archived by `scripts/make_release_archive.py`). Per-nucleus table: `reports/bbnn_predict_checks.csv`.

Grid: 0.05 MeV from S_n to 30 MeV for the 55 lanthanide targets (39 measured, 16 not). Checks (plan T3.4, T3.8; `models/predict.nucleus_checks`):

| Check | Rule | Pass |
|---|---|---|
| ok_trk | integral of sigma(g,n), S_n-30 MeV, <= 1.5 x TRK (60 NZ/A mb MeV) | 55/55 |
| ok_peak | maximum inside the data-independent GDR window | 55/55 |
| ok_threshold | sigma(S_n + 0.05 MeV) < 10 % of the maximum (Wigner-law continuity) | 51/55 |
| ok_smooth | integral within its measured isotopes' range +- 3 x ensemble spread | 51/55 |
| finite, non_negative | every member, every grid point | 55/55, 55/55 |

Integral / TRK over the 55 nuclei: 0.44-0.90 (median 0.65); (g,2n) takes the rest of the strength above S_2n.

## The 8 nuclei that fail a check

| Nucleus | Measured | S_n (MeV) | Failed | NN threshold fraction | TALYS `global` threshold fraction | NN integral (mb MeV) | measured neighbours' NN integrals | TALYS `global` integral |
|---|---|---|---|---|---|---|---|---|
| Gd-154 | yes | 8.89 | threshold | 0.111 | 0.094 | 1295 +- 34 | - | 1502 |
| Gd-155 | no | 6.44 | smooth | 0.013 | 0.005 | 1465 +- 14 | 1294-1295 | 1516 |
| Gd-157 | no | 6.36 | smooth | 0.019 | 0.006 | 1448 +- 30 | 1294-1343 | 1453 |
| Dy-156 | no | 9.44 | threshold | 0.126 | 0.094 | 1447 +- 50 | 1490-1490 | 1709 |
| Dy-158 | no | 9.05 | threshold | 0.111 | 0.095 | 1498 +- 55 | 1490-1490 | 1777 |
| Dy-161 | no | 6.45 | smooth | 0.018 | 0.001 | 1694 +- 20 | 1490-1490 | 1540 |
| Er-162 | no | 9.2 | threshold | 0.104 | 0.101 | 1644 +- 69 | 1689-1689 | 1817 |
| Er-167 | no | 6.44 | smooth | 0.021 | 0.000 | 1931 +- 48 | 1689-1689 | 1570 |

**Reading (2026-12-08):**

- **Threshold (Gd-154, Dy-156, Dy-158, Er-162): consistent with physics.** These even-even nuclei have high S_n (8.9-9.4 MeV), close to the low-energy GDR component, so sigma rises quickly above S_n. TALYS `global` gives 0.09-0.10 for the same nuclei (NN: 0.10-0.13). The 10 % limit is a sanity bound, not a physical constant (`docs/references.md`, Wigner law); these are flagged, not errors.
- **Smoothness (Gd-155, Gd-157, Dy-161, Er-167): odd-A nuclei sit 10-20 % above their even neighbours. Mostly a network effect.** All four are odd-N, with S_n ~2 MeV lower than the even neighbours. TALYS `global` shows no such step (e.g. Gd-154/155/156: 1502/1516/1466 mb MeV), whereas the NN gives 1295/1465/1294. The one *measured* odd-A nucleus nearby, Dy-163, is also ~10 % above Dy-162 in the NN fit, so part of the step may come from the data (different experiments). The NN learns the odd-even effect from S_n-related features with few odd-A training nuclei; treat odd-A predictions as less reliable until Phase 4 gives them an uncertainty (the ensemble spread here, 14-48 mb MeV, is far smaller than the step).
- No nucleus fails TRK, peak position, finiteness or positivity.
