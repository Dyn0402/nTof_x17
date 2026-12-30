# n_TOF X17 follow-up, round 2 (2026-12-26)

**Absolute capsule numbers (beam place, captures, ³He share, ¹²B yield, limits) are replaced by `../holistic7` (2026-12-30).**

This folder answers the open items of `../holistic/PLAN_NEXT.md`. Several agents worked by subject, and referees repeated the main results with
their own code. The room, the holders and the source of the missing early captures were left out, because Dylan first collects the pictures.

Start with `report.html` (made by `make_report.py`).

- `roles/<role>/FINDINGS.txt`: results with errors, status, and the script behind each number. Quote these, not the board.
- `roles/<role>/*.py`: scripts as they were run. Paths are hardcoded to `/media/ucla/work/ntof_pass2/holistic2/<role>/`. Large products stay there.
- `roles/syst/ledger.csv`: every quantity with its errors, its independent check and the pull. `roles/syst/contradictions.csv`: which statement holds.

| Role | Subject | Checked by |
|---|---|---|
| `lifetime` | mean life of ¹²B, ⁸Li, ²⁸Al and others | `ref_life` |
| `yield` | ¹²B per pulse, beam and capsule position, arm ratios | `ref_yield` |
| `far` | tracks that do not come from the capsule | `ref_yield` |
| `escale` | trigger edges and energy scale of the plastics and walls | `yield`, `syst` |
| `csecond` | second tracks in chamber C against the simulation | `ref_yield` |
| `bdrift`, `tables` | chamber B recovered, track tables r4 | `ref_tables` |
| `dwave` | oscillation of chamber D | |
| `geant` | X-rays in Geant4, ¹²B samples | |
| `redo` | older analyses on the new tables | |
| `syst` | error budget, consistency, contradictions | |

## Superseded inside this round
- `yield`: predicted decays 531 and 627 per pulse, the beam offset (6.8, 1.5) from tracks, and the 3 sigma tension. `yield/geom.py` puts the
  beam centroid where the pipe axis belongs (`roles/ref_yield/patch/geom_pipe_axis.patch`). Use `ref_yield`: offset (10.9 ± 1.7, 7.0 ± 1.5) mm,
  970 ± 100 measured against 504 (410–617) predicted.
- `far`: 18 % of the late triggers from outside the capsule is now 16.1 ± 1.3 % (`ref_yield`).
- `ref_life`: ⁴¹Ar as the slow activity is refuted by `lifetime` (final version).
- `tables`, `bdrift`: rates of chamber B made with `denominators` before commit `c36d5d30` are 4.4 times too low.
- `../pass2/pair_deficit/team/physics/boron_yield.py`: 860 decays per pulse assumed a centred beam and no attenuation. Use 504 (410–617).
- `csecond`: extra light material before the chambers is not preferred any more (`geant`, larger sample).
- `../holistic`: "chamber A agrees with the simulation and C does not" was accidental. Both show 1.2–1.35 times the simulated second tracks.

**Since 2026-12-29** `ntof_calorimetry/scint_cal.py` has a new default response of the plastics. The scripts in `roles/` were run with the old one: set
`X17_SCINT_CAL=old` to reproduce them, otherwise they stop with an error.
