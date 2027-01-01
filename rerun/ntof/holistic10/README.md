# n_TOF X17 follow-up, round 10 (from 2026-12-31)

Follows `../holistic9`. Each role has `roles/<role>/FINDINGS.txt`; full work folders: `$WORK_DATA/ntof_pass2/holistic10/<role>/`. None of these results is refereed unless stated.

| Role | Question | Answer |
|---|---|---|
| `slope10` | Do a quarter of the second tracks have a wrong slope (`ring`, round 9)? | **No.** The strips confirm the directions (97 % exclude the line to the capsule). They are real scattered electrons, 228 seen on 139 ± 5 |
| `scat10` | Why more than in Geant4? | Not the scattering model (2 %), not the production (4 %), not chamber D alone. Walls alone 1.07 ± 0.06. About 31 of 35 pairs at 60–150 mm stay open, ~2σ |
| `flash10` | Do slow neutrons make the missing flash charge? | **No.** Late charge 0.15 / 2.8 / 1.2 million electrons. Simulation / data 0.29 / 0.44 / 0.46. Pulse-to-pulse fluctuations exclude "only more particles of the same kind" |
| `room10`, refereed by `refroom10` | Hall model with the corrected beam (ROOM1231, 630 jobs, 1,490 core-hours) | ²⁸Al / Geant4 0.77 ± 0.06 (plastics), 1.00 ± 0.08 (walls); ³He share 0.34 ± 0.05; capture tracks 1.15 ± 0.23. The early hard pulses stay unexplained (next row) |
| `gamma10`, refereed by `refcap10` (1.83 / 2.11 / 2.62) | Photon spectra after a capture, from measured lines | Hard pulses 3–7 MeV, data / Geant4 **1.86 ± 0.15 / 2.09 ± 0.16 / 2.62 ± 0.14** (none / B₄C / ³He); not explained 43 ± 11 / 56 ± 10 / 68 ± 6 % |
| `room10`, part 2 | Neutron library G4LIB1231 (500 jobs, 940 core-hours) | Confirms the capture tracks (1.17 ± 0.23). Second tracks from captures 0.74 ± 0.11 of Geant4 |
| `offcap10`, refereed by `refcap10` | Early tracks that miss the capsule, 3–16 ms, ³He | 7.5 per pulse in A + C, Geant4 2.4 ± 0.2: ratio 3.2 ± 0.6. They follow the captures in time and point at no single place. Scattered capsule electrons are at most 0.7 of them |
| `coinc10`, refereed by `refcoinc10` | Partner pulses of the hard pulses and of the tracks that miss the capsule | The missing hard pulses have 1.9 ± 0.1 partners per 100 (confirmed). **Capture cascade: undecided**, preferred but not proven. The track argument is withdrawn (single photons give 0.69 ± 0.13, not 0.00; missing tracks 0.9 ± 0.15). Chlorine not shown. The ¹²B control is explained if about 40 % of the late decays are in the counters, ten times more than simulated, reason unknown |

## Traps
- **Geant4 11.2.1 (LCG_106) picks the wrong element for thermal captures in mixed materials** (concrete: H 0.31 instead of 0.42; Al alloy: Mn 0.02 instead of 0.12). ROOM1227 has it: hard pulses 5 % and ²⁸Al 6–10 % too high. Use 11.4.1 (LCG_110).
- **Argon-36:** G4NDL4.7.1 has no file and uses ³⁷Ar, with a thermal (n,α) cross section of about 2000 b. Drop these reactions from every energy sum in the drift gas.
- **The sample `holistic6/neigh/r2_*`** keeps only decays with two particles leaving the capsule and misses about a third of the second wall hits. `scat10/full/` has 9 × 10⁶ complete decays.
- **Capture-photon weights:** neither table fits the hall model. `reweight_capture.csv` is for 11.2.1 only, `lu114.csv` counts 6–8 % too few pulses. Use the factors per element and place of `gamma10/factors.csv`. Geant4 11.4 picks the isotope by abundance alone and has almost no strong primary lines.
- **The column `ent` of `same_arm_pairs.py`** is wrong for every displaced capsule (it finds about 43 % of the neutrons that interact there). Corrected in the clone of `room10` only.
- **The flux factor 0.96 is inside `ana.npulse`.** Don't multiply by it again. The exit window and the air are most likely already in the measured flux.
