# WS3: the known angle (D2), 2026-12-21

- `KNOWN_ANGLE_D2.md`: the explanation for Dylan and the recommendation (D2 is his decision; no paper was changed).
- `FIXES.md`: the plain fixes of step 5 (tan range, gas, 190 V/cm, circular citations), proposed, not applied.
- `t_estimators.py` → `results_t_estimators.json`: the beam and bench column-duration estimators applied to each
  other's data (bench: chamber E golden row, S4 head-on cache; beam: ws_spsv fixed caches and the run63 rows).
- `build_run63_caches.py`: run63 d575/d625/d675 caches with the pass builder from a local copy of run_63 (the copy was
  deleted after the build; the caches are in `$WORK_DATA/paper2_update/ws3/sps_run63/`).
- `t_toy.py` → `results_t_toy.json`: noise-free toy, bias of each estimator when the column loses charge.
- `ratio_conventions.py` → `results.json`: the ratio in each convention, CF4 and run 60 apart (`summary` holds the
  quoted values and uncertainties).
- Inputs copied from EOS with adler32 to `$WORK_DATA/paper2_update/ws3/` (paths in each script's docstring).
- WS4 (Magboltz D_p) is folded in: `ratio_conventions.py` multiplies every convention by WS4's s_y per setting; the pass values are kept under `bench_Dp` in `results.json`.
