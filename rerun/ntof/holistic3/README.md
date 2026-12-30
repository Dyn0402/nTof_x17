# n_TOF X17 follow-up, round 3 (2026-12-27 and 28)

**Absolute capsule numbers (beam place, captures, ³He share, ¹²B yield, limits) are replaced by `../holistic7` (2026-12-30).**

Start with `report.html` (made by `make_report.py`). It answers the three problems that `../holistic2` left open.

| Problem | Before | Now |
|---|---|---|
| ¹²B, measured / predicted, ³He capsule | 1.97 | 0.91 (0.70–1.20) |
| ¹²B, B4C disc | not usable | 1.05 (0.77–1.40) |
| second tracks, data / simulation | about 1.3 | 1.09 ± 0.07 |
| early plastic pulses of 3–7 MeV, data / Geant4 | 4.5–6 (old geometry, wrong scale) | 2.1–2.5: a stated limit |

| Role | Subject |
|---|---|
| `xs` | ¹²B yield, capsule fibre, capture photons of Geant4 (`FINDINGS_CAPTURE.txt`) |
| `fastdata` | ¹²B from the B4C disc |
| `second` | second tracks, wall pulses of late ¹²B |
| `room` | the EAR2 room in Geant4, early captures |
| `ref3` | referee: capsule size, height, early captures (`FINDINGS_ROOM.txt`) |
| `flight` | height of the capsule and time-of-flight length |
| `beamsim` | beam, halo and neutrons beside the beam |
| `holder`, `roomcheck` | B4C holder and room model from photographs |

Scripts are kept as they were run, with paths to `/media/ucla/work/ntof_pass2/holistic3/<role>/`. Photographs, figures made from them, and everything
from internal n_TOF documents (role `beamdoc`) stay out of this public repository. Lines that quote such documents are marked as left out.

## What is superseded
- Every acceptance, trigger number or second-track ratio from Geant4 with the rear aluminium sheet (`docs/SIPM_WALL_ALUMINIUM.md`).
- `../holistic2`: ¹²B excess of 1.97, second tracks 1.24 and 1.32.
- `../holistic2/roles/BRIEF_EARLY.txt` and role `early`: the plastics scale with the factor 1.2, and the no-target data without the bars B1 and D2.
- The FLUKA normalisation of 50,000 protons per run (it is 100,000).

## Traps
- **Geant4 version.** 11.3.2 on the desktop breaks the 2.223 MeV capture line of hydrogen. ¹²B decays are not affected. Use 11.4.3 (`~/Software/geant4-11.4.3`).
  The production binary loads 11.2.1 with G4NDL 4.7, not 11.2.p02.
- **Capture photons.** Samples without `--al-cascade` have wrong photons for aluminium. For the other elements use `roles/xs/reweight_capture.csv` (5–10 %).
- **Overlaps.** Geant4 leaves out parts that overlap and says so only in the log ("left out N that overlap"). Check it for every geometry.
- **Phone photographs** carry UTC in their names, 2 h behind local time in summer.

**Since 2026-12-29** `ntof_calorimetry/scint_cal.py` has a new default response of the plastics. The scripts in `roles/` were run with the old one: set
`X17_SCINT_CAL=old` to reproduce them, otherwise they stop with an error.

**Superseded by `../holistic4` (2026-12-29):** P(wall) after 25 ms (0.630, not 0.574) and the early ratios for 3–7 MeV (1.43 / 1.80 / 2.09 with lead, not 2.1–2.5).
