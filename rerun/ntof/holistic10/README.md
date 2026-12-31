# n_TOF X17 follow-up, round 10 (from 2026-12-31)

Follows `../holistic9`. Each role has `roles/<role>/FINDINGS.txt`; full work folders: `$WORK_DATA/ntof_pass2/holistic10/<role>/`. None of these results is refereed unless stated.

| Role | Question | Answer |
|---|---|---|
| `slope10` | Do a quarter of the second tracks have a wrong slope (`ring`, round 9)? | **No.** The strips confirm the directions (97 % exclude the line to the capsule). They are real scattered electrons, 228 seen on 139 ± 5 |
| `scat10` | Why more than in Geant4? | Not the scattering model (2 %), not the production (4 %), not chamber D alone. Walls alone 1.07 ± 0.06. About 31 of 35 pairs at 60–150 mm stay open, ~2σ |
| `flash10` | Do slow neutrons make the missing flash charge? | **No.** Late charge 0.15 / 2.8 / 1.2 million electrons. Simulation / data 0.29 / 0.44 / 0.46. Pulse-to-pulse fluctuations exclude "only more particles of the same kind" |
| `room10` | Hall model with the corrected beam, then the neutron library | running |

## Traps
- **Geant4 11.2.1 (LCG_106) picks the wrong element for thermal captures in mixed materials** (concrete: H 0.31 instead of 0.42; Al alloy: Mn 0.02 instead of 0.12). ROOM1227 has it: hard pulses 5 % and ²⁸Al 6–10 % too high. Use 11.4.1 (LCG_110).
- **Argon-36:** G4NDL4.7.1 has no file and uses ³⁷Ar, with a thermal (n,α) cross section of about 2000 b. Drop these reactions from every energy sum in the drift gas.
- **The sample `holistic6/neigh/r2_*`** keeps only decays with two particles leaving the capsule and misses about a third of the second wall hits. `scat10/full/` has 9 × 10⁶ complete decays.
