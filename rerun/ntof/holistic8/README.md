# n_TOF X17 follow-up, round 8 (2026-12-30)

Follows `../holistic7`. Work folders with `FINDINGS.txt`: `$WORK_DATA/ntof_pass2/holistic8/<role>/`. Only `ref7`, `cables` and `lead` are refereed or referee work; the other results are not refereed.

| Role | Question | Answer |
|---|---|---|
| `ref7` | Are the round 7 capsule numbers right? | Yes (capture ratio 1.12 ± 0.23). Two scaled rows were wrong: ²⁸Al limit about 1.5, early hard pulses with ³He about 2.4 × Geant4 |
| `timefall` | Does the capture ratio fall with time? | Not established. The 14–16 ms bin is 2.3σ low; ¹²B is 12 times larger there |
| `dedi` | Why did dedicated pulses give 3–6 % too many tracks at 8–12 ms? | Step in the live-time table, accidental triggers counted as inefficiency, different track selection. After correction 1.014 ± 0.007 and 0.993 ± 0.006; p(constant ratio) 0.04–0.10. **Refereed (`refdedi`): live time confirmed; `eff_new.csv` rejected, its accidentals are 4 times too large. Use `refdedi/live_ref.csv`, `eff_ref.csv`: to apply with `refdedi/refdedi.patch` when the running roles are finished, then rerun the capture chain.** Capture ratio per bin then 1.06, 1.01, 1.13, 1.10, 1.06, 0.81; p(constant) 0.02–0.07 |
| `pointing` | Why are tracks wider than in Geant4? | 40–55 % is the real angle error (14–17 mrad on muons, 9–11 simulated); about 5 mm unexplained. C is not worse than A. Neighbour pairs expected about 39 instead of 41.5 |
| `early` | X17 at 1 keV–20 MeV with a perfect DAQ? | No. 0.24 accepted at ATOMKI strength against 12–25 internal pairs. 3σ needs about 2000–4000 times more; a much larger experiment gives about 250 |
| `debts` | Old stored numbers | Corrected in the repo. Capsule axis x ≈ −15, z ≈ −10 mm. The website is corrected too |
| `nov25` | November 2025 data | ²⁸Al seen in the chambers (0.306 empty + fibre, 0.063 ³He per 1e12 p). Most early wall pulses with ³He are not aluminium captures and are soft, source unknown. The two vessels differ, so no gas in / out comparison. Flash 5 cm / 20 cm is 1.22 ± 0.02, not 1.40 |
| `feb26` | February 2026 data | ¹²B seen (30.1 ± 1.3 ms). Slow component behind B4C, 1.11 ± 0.14 s, most likely ⁸Li; ⁸Li/¹²B 0.85 ± 0.16. The "carbon target" is the empty fibre capsule, mass not recorded: no yield test |
| `may26` | May 2026 data | Hard pulses (> 3 MeV) are there with an EMPTY capsule; dedicated = parasitic within 3 %. Against Geant4 0.8–3.3, not decidable: thickness, place and scale of the plates are not recorded. Silicon monitor per proton equal to July within 1.5 % |

Run lists of the old campaigns: `{nov25,feb26,may26}/runs.csv`. Ideas not done yet: `scout/FINDINGS.txt` and the ranked lists in the three old-data folders.

**Next, in order:** referee `dedi` and `pointing`; soft early pulses in July (is there a part that is not aluminium?); ⁸Li beyond 100 ms in the July B4C runs.
