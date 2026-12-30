# n_TOF X17 follow-up, round 8 (2026-12-30)

Follows `../holistic7`. Work folders with `FINDINGS.txt`: `$WORK_DATA/ntof_pass2/holistic8/<role>/`. `ref7`, `refdedi`, `refpoint`, `cables` and `lead` are refereed or referee work; the other results are not refereed.

| Role | Question | Answer |
|---|---|---|
| `ref7` | Are the round 7 capsule numbers right? | Yes (capture ratio 1.12 ± 0.23). Two scaled rows were wrong: ²⁸Al limit about 1.5, early hard pulses with ³He about 2.4 × Geant4 |
| `timefall` | Does the capture ratio fall with time? | Not established. The 14–16 ms bin is 2.3σ low; ¹²B is 12 times larger there |
| `dedi`, refereed by `refdedi` | Why did dedicated pulses give 3–6 % too many tracks at 8–12 ms? | Step in the live-time table (runs 79–81: up to 1.4 too high at 4–8 ms), accidental triggers counted as inefficiency, different track selection. **New tables in the repo since 2026-12-30** (`r4/cal/live_fraction.csv`, `r5/cal/early_efficiency.csv`, `pass1_tracks.early_efficiency`, `efficiency_selection`); not `dedi/eff_new.csv`. The capture chain was rerun on them (`verify/`): ratio 1.06, 1.01, 1.13, 1.10, 1.06, 0.81 for 3–5, 5–8, 8–10, 10–12, 12–14, 14–16 ms, p(constant) 0.04 (0.02–0.07), with efficiency factor 1.033. About 2 % too many dedicated tracks remain at 8–10 ms |
| `pointing`, refereed by `refpoint` | Why are tracks wider than in Geant4? | About half of the extra variance is the real angle error (muons 14.0 / 16.4 mrad in A / C, simulated 11.2 / 8.7; the same in beam runs). Unexplained rest 4.5 / 4.3 / 4.7 mm (A / C / D, ± 0.7 syst.); beam place most likely (inferred). Scattering in Geant4 is right to 1.5 %: do not use scattering factors 1.17–1.28. Neighbour pairs expected 39 ± 2.5 (35 seen). X17 acceptance about −7 ± 5 % |
| `li8` (not refereed) | ⁸Li in July, and is February real? | February is not a pulse-pattern artefact; mean life error 0.25 s, not 0.14; a ⁶He part is not excluded. ³He capsule: ⁸Li/¹²B = 0.20 ± 0.02. July B4C: only < 5.9 (95 %). Bertini is about 36 times too low for carbon; INCL fits carbon but is about 5 times too high for boron |
| `soft` (not refereed) | What are the missing early pulses in July? | Not found. 12–17 % of the 3–7 MeV pulses follow ²⁸Al; missing 43 / 56 / 68 % (no target / B4C / ³He) with nearly one spectrum for all targets. Walls 1.7–2.4 × Geant4 from 0.15 to 2 MeV. No single element of 13 fits. Open: ²⁸Al with ³He is 0.49 ± 0.10 in the plastics but 1.26 ± 0.13 in the walls, so do not build on a low ²⁸Al |
| `early` | X17 at 1 keV–20 MeV with a perfect DAQ? | No. 0.24 accepted at ATOMKI strength against 12–25 internal pairs. 3σ needs about 2000–4000 times more; a much larger experiment gives about 250 |
| `debts` | Old stored numbers | Corrected in the repo. Capsule axis x ≈ −15, z ≈ −10 mm. The website is corrected too |
| `nov25` | November 2025 data | ²⁸Al seen in the chambers (0.306 empty + fibre, 0.063 ³He per 1e12 p). Most early wall pulses with ³He are not aluminium captures and are soft, source unknown. The two vessels differ, so no gas in / out comparison. Flash 5 cm / 20 cm is 1.22 ± 0.02, not 1.40 |
| `feb26` | February 2026 data | ¹²B seen (30.1 ± 1.3 ms). Slow component behind B4C, 1.11 ± 0.14 s, most likely ⁸Li; ⁸Li/¹²B 0.85 ± 0.16. The "carbon target" is the empty fibre capsule, mass not recorded: no yield test |
| `may26`, `plates` (not refereed) | May 2026 data | Hard pulses (> 3 MeV) are there with an EMPTY capsule; dedicated = parasitic within 3 %. From photos the plates are about 1 cm thick (9.6 ± 1.3 mm, wrap assumed); B-1 behind chamber E, B-2 behind A, 13.8 and 15.2 cm behind the windows. Data / Geant4 above 3 MeV then 3.1–3.3 at 8 mV/MeV and 1.5–1.7 at 10 mV/MeV, the same behind both chambers: the energy scale is not known, so May does not fix the size. Pulse-height fits prefer 2 cm, not understood. Replaces the 0.8–3.3 of `may26`. Silicon monitor per proton equal to July within 1.5 % |

Run lists of the old campaigns: `{nov25,feb26,may26}/runs.csv`. Ideas not done yet: `scout/FINDINGS.txt` and the ranked lists in the three old-data folders.

**Next:** referee `li8`; ²⁸Al in walls against plastics with ³He.
