# Wide check of the n_TOF X17 data (2026-12-25)

**Absolute numbers of the capsule and every comparison with Geant4 on this page are superseded** (rear aluminium sheet, plastic energy scale, beam axes and height): use `../holistic7` and
`../holistic5`. The early captures are about 2 times Geant4 for large pulses, not 10 times.

**What comes next, with Dylan's decisions of 2026-12-26: `PLAN_NEXT.md`.**

Several agents went through the pass-2 data by subject, and tested each other's results. Start with `report.html` (made by `make_report.py`).

- `roles/<role>/FINDINGS.txt`: what each one found, with errors, status and the script that made each number. `roles/BOARD.txt` is their common log. A claim there can be retracted further down, so quote the FINDINGS and the report, not the log.
- `roles/<role>/*.py`: the scripts as they were run. They read and write `$WORK_DATA/ntof_pass2/holistic/<role>/` (paths are hardcoded; large products stay there and can be made again).
- `tables/`: the calibrations worth reusing.
  - `edges_final.csv`: trigger edges per bar and wall group, in mV and MeV.
  - `livetime.csv`: live fraction of DREAM against time after the flash.
  - `b12_response.csv`: energy response of the plastics from the ¹²B spectrum.
  - `gainmap_{A,C}.csv`, `gain_flash.csv`: gas gain of the chambers (used by `roles/dedx/gain_apply.py`, with `gain_env.csv` on the data disk).
  - `bookkeeping.csv`: every recorded trigger, per sub-run.
- `edges_final.csv` is on the electron scale; for gammas the edges are 14–23 % lower in MeV (`roles/early`).
- Superseded ratios: use `roles/digi` and `roles/close` for second tracks, `roles/acscat` for A–C pairs, `roles/early` and `roles/simroom` for the early captures.
- Do not use: `roles/pairs` first-round ratios (1.6 and 2.0), its opening-angle figures, and the A–C background in `pairs/r2/cross_rand.py` (its time window for random tracks is 2.5 times too narrow).
