# n_TOF X17 follow-up, round 5 (2026-12-29)

**Absolute capsule numbers (beam place, captures, ³He share, ¹²B yield, limits) are replaced by `../holistic7` (2026-12-30).** With them the aluminium limit below becomes about 1.5 and the early ratio for ³He
about 2.4 (scaled). The chlorine share of role `cables` for ³He becomes about 10 % instead of 13 %.

Start with `report.html` (made by `make_report.py`). It follows `../holistic4`.

| Subject | Now |
|---|---|
| A–C pairs, 129–164.5°, 8–76 ms | 28 seen, 35.9 ± 3.7 expected (round 4: 43.5). No anomaly. The old simulation aimed the crossing electrons at the capsule |
| X17 acceptance per 1000 decays | A–C 1.0 ± 0.1, all pairs 3.8–4.1 (the 43 mrad of round 4 are withdrawn) |
| Aluminium captures near the set-up, 1–20 ms | at most 1.3 × Geant4 (97.5 %), from the ²⁸Al activity, ³He only |
| Early pulses 3–7 MeV, data / Geant4 | 1.58 / 2.08 / 2.19 (none / B4C / ³He) with the corrected exit window: cause unknown, not aluminium |
| Neutrons that travel > 1 ms in the hall | Geant4 has too many, factor about 0.6 |
| Lead in the lower pipe | cannot be decided from the data |

| Role | Subject | Referee |
|---|---|---|
| `cross` | crossing electrons, new generator (`generator.patch`, for MX17_Full_Geant at `4b5767a`) | `ref5c` |
| `pairs3` | early pairs, capsule position, chamber D | – (its crossing term is superseded by `cross`) |
| `slow` | time behaviour of the captures, exit window | `ref5a` (corrects its 20–40 ms test and the factor .2–.5) |
| `direct` | neutrons or photons missing | `ref5b` (the common factor 2.4 cannot hold for aluminium) |
| `chain` | capture to pulse, ²⁸Al and ⁵⁶Mn activity | `ref5b` (drops the statement on copper) |
| `cables`, `lead` | PVC and copper near the detectors; lead in the pipe | `debts` (round 8): both conclusions hold |

The scripts keep their paths to `/media/ucla/work/ntof_pass2/holistic5/<role>/`. Lines and files that quote internal n_TOF documents or photographs are left out, and so is the search for the beam pipe materials.

## Traps
- Never aim simulated crossing electrons at the capsule. `../holistic4/roles/pairs2/pts_*` and `../holistic2/roles/far` (point d3) used such samples.
- `slow/latehall.py` leaves ¹²B in Geant4 at 20–40 ms. Use the numbers of `ref5a`.
- Room tables with the corrected exit window: `$WORK_DATA/ntof_pass2/room_model_v4/` (not public), made by `../holistic6/tools/fix_pipe.py`. The old ones in `holistic3/room/model` are superseded.
- New crossing electrons: use `--crossing` of MX17_Full_Geant `main`, not `generator.patch`.
