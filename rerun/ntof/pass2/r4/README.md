# Analysis view r4 (2026-12-26)

New set of track tables: rebuilt coincidence flags, voltage exclusions, chamber B from the per-pulse velocity, new columns, full trigger list.
Column meanings: `docs/PARAMETERS.md`, rows "r4". Decisions: `rerun/ntof/holistic/PLAN_NEXT.md` part A.

Order: `calib/{hv0,hv1,hv2,hvlist,clock}.py` (voltages, wall clock), `trg.py` (trigger list), `feat.py` (charge-profile features),
`calib/{mk_late,gain,arr0,arrcal,chi2corner}.py` (calibrations into `cal/`), then `runall.sh`: `build.py` (tables), `flagval.py`, `ba.py` (checks).
The scripts were run in `$WORK_DATA/ntof_pass2/holistic2/tables/` and read `$WORK_DATA/ntof_pass2/holistic/`; the paths at their top say which files.
