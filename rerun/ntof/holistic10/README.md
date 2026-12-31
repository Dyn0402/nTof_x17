# n_TOF X17 follow-up, round 10 (from 2026-12-31)

Follows `../holistic9`. Each role has `roles/<role>/FINDINGS.txt`; full work folders: `$WORK_DATA/ntof_pass2/holistic10/<role>/`. None of these results is refereed unless stated.

| Role | Question | Answer |
|---|---|---|
| `slope10` | Do a quarter of the second tracks have a wrong slope (`ring`, round 9)? | **No.** The strips confirm the directions (97 % exclude the line to the capsule). They are real scattered electrons, 228 seen on 139 ± 5 |
| `scat10` | Why more than in Geant4? | Not the scattering model (2 %), not the production (4 %), not chamber D alone. Walls alone 1.07 ± 0.06. About 31 of 35 pairs at 60–150 mm stay open, ~2σ |
| `flash10` | Do slow neutrons make the missing flash charge? | **No.** Late charge 0.15 / 2.8 / 1.2 million electrons. Simulation / data 0.29 / 0.44 / 0.46. Pulse-to-pulse fluctuations exclude "only more particles of the same kind" |
| `room10`, refereed by `refroom10` | Hall model with the corrected beam (ROOM1231, 630 jobs, 1,490 core-hours) | ²⁸Al / Geant4 0.77 ± 0.06 (plastics), 1.00 ± 0.08 (walls); ³He share 0.34 ± 0.05; capture tracks 1.15 ± 0.23. The early hard pulses stay unexplained; their size waits for `gamma10` (photon weights) |
| `room10`, part 2 | Neutron library G4LIB1231 (500 jobs, 940 core-hours) | Confirms the capture tracks (1.17 ± 0.23). Second tracks from captures 0.74 ± 0.11 of Geant4 |

## Traps
- **Geant4 11.2.1 (LCG_106) picks the wrong element for thermal captures in mixed materials** (concrete: H 0.31 instead of 0.42; Al alloy: Mn 0.02 instead of 0.12). ROOM1227 has it: hard pulses 5 % and ²⁸Al 6–10 % too high. Use 11.4.1 (LCG_110).
- **Argon-36:** G4NDL4.7.1 has no file and uses ³⁷Ar, with a thermal (n,α) cross section of about 2000 b. Drop these reactions from every energy sum in the drift gas.
- **The sample `holistic6/neigh/r2_*`** keeps only decays with two particles leaving the capsule and misses about a third of the second wall hits. `scat10/full/` has 9 × 10⁶ complete decays.
- **Photon weights belong to one Geant4 version:** `reweight_capture.csv` is for 11.2.1 only, `holistic10/refroom10/lu114.csv` for 11.4.
- **The column `ent` of `same_arm_pairs.py`** is wrong for every displaced capsule (it finds about 43 % of the neutrons that interact there). Corrected in the clone of `room10` only.
- **The flux factor 0.96 is inside `ana.npulse`.** Don't multiply by it again. The exit window and the air are most likely already in the measured flux.
