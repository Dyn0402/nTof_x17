# X-rays next to cosmic muons on the bench (2026-12-26/27)

Result: `$WORK_DATA/nTof_x17/bench_xray/report/report.html` (`make_report.py`). Point-like deposits next to muons are real. Their spectrum has a peak at
0.46 +- 0.01 of the median muon charge, attributed to Ar K (expected 0.52). Iron and copper are not resolved and not claimed. The argon rate at 490 V is low.
**What may be said is in `referee/FINDINGS.txt`; it overrides the other findings files.**

- `BRIEF.md` task and rules; `fetch.py` data from EOS; `find_blobs.py` clusters; `select/` cuts, displays, nulls; `fit/` charge and saturation
  (use `points2_*`, never charges above 0.65 at 490 V); `geant/` prediction; `referee/` independent check; `lines.py` exploratory, not quoted.
- `points2_low_pool.parquet` also contains the 490 V rows A1 and A2 and points without a muon: select on `row` and `r_mu > 12`.
- Geant4's own PIXE is ~7 times too low for GeV muons (no K-shell cross section); this also touches the beam-off muon comparison of n_TOF role `close`.

2026-12-27 (Dylan): a brief section with a figure is in the technical report (`app:xray`, Section 9.5), not in Paper I. Figure: `papers/paper1_v2/figs/make_bench_xray.py`
(redraws from `out/bench_xray_{event.npz,points.csv}`). The fetched waveforms were deleted from the desktop; `fetch.py` brings the long runs back, the low-voltage sub-runs through the
copy of it in `fit/` (`run_low.sh`).
