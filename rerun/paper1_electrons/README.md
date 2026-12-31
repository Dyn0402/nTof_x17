# Is the straight-line fit as good for an electron as for a muon? (2026-12-31)

Paper I, Section 10, said that the fit of a few-MeV electron is "as good as for a muon". This rested on simulated paths. Two checks:

- `reco/`: Geant4 electrons (3 to 16 MeV) and 4 GeV muons at 0 and 12 degrees, digitised on quiet triggers of Run 1 (chamber A, bench conditions) and
  reconstructed with the production `wft` code. 1500 tracks per point. Tables: `table_nom.csv`; `table_mis.csv` has a chamber response that differs from the fit's.
- `path_audit/`: the effect of the bend estimated from the paths alone, with the linear response of the fit.

Error of the fitted angle with respect to the line fitted to the true path (s68, X and Y together, 0 / 12 degrees):

| | error [deg] | ratio to muon (+-0.03 to 0.04) | added to the muon in quadrature [deg] |
|---|---|---|---|
| muon | 0.323 / 0.321 | 1 | - |
| 3 MeV | 0.438 / 0.428 | 1.35 / 1.33 | 0.30 / 0.28 |
| 4 MeV | 0.415 / 0.403 | 1.28 / 1.26 | 0.26 / 0.24 |
| 6 MeV | 0.373 / 0.381 | 1.16 / 1.19 | 0.19 / 0.21 |
| 8 MeV | 0.363 / 0.351 | 1.12 / 1.09 | 0.17 / 0.14 |
| 12 MeV | 0.345 / 0.337 | 1.07 / 1.05 | 0.12 / 0.10 |
| 16 MeV | 0.318 / 0.339 | 0.98 / 1.06 | 0 / 0.11 |

Added in quadrature to the measured 0.70 degrees, 3 MeV gives about 0.76 degrees. The chi2 does not identify the electrons.

Limits: the muon gives 0.32 degrees here and not the measured 0.7, because the simulated chamber is ideal (no pillars, bow or gain variations). The quadrature
sum with the measured value is an assumption. The path-only estimate is smaller (0.14 degrees at 3 MeV); the difference is not explained. Positrons were not
run through the reconstruction. No bench or SPS data contain electrons of known direction, so data cannot check this.

The scripts are kept as they were run: their paths point to `$WORK_DATA/claude-jobs/08e670c7/electrons_reco` and `electrons_audit` (Geant4 steps, per-track
tables, 0.6 GB, can be made again). `reco/g4_patch.diff` is the change to MX17_Geant that writes the true path.
