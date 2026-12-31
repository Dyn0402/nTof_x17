# n_TOF X17 follow-up, round 9 (night of 2026-12-31)

Follows `../holistic8`. Two public pages came out of it: **all results** (`../results_page/`, <https://dylan-neff.web.cern.ch/notes/ntof-results.html>)
and the rewritten December page (`../overview_2026-12-27/`). Each role has `roles/<role>/FINDINGS.txt`; full work folders: `$WORK_DATA/ntof_pass2/holistic9/<role>/`.

| Role | Question | Answer |
|---|---|---|
| `refsoft` (referee of `soft`, `al28`) | Do the round 8 numbers hold? | Mostly. Unexplained hard pulses 122 ± 30 / 238 ± 37 / 842 ± 79 (45 / 60 / 70 %, no target / B4C / ³He). ²⁸Al / Geant4: plastics 0.70 ± 0.05, **walls 1.00 ± 0.08** (was 0.92). Short activity 219 ± 18 ± 20, 5–11 s, real; "follows pulses, not protons" is not supported |
| `heights` | Why 30–32 mm from ¹²B and 38–40 mm from captures? | Shapes assumed in the old fit. **One height, 35 ± 3 mm below the drawing** (confirmed by `refpair9`; captures − ¹²B is −1 to −3 mm, not established). Runs 224470, 471, 473, 474 had 20 mm of lead in the beam |
| `life9`, refereed by `reflife` | Constants under the ¹²B curve, bar C1 | Pair level too low (3.5 instead of 5.3 Hz), ⁸Li too high. **Half-life 20.40 ± 0.20 ms** (was 20.25 ± 0.21; `life9` alone 20.52 ± 0.23). C1's cosmic gain is 11 % higher in beam; no published number moves |
| `gainmem`, refereed by `refgain` | Does the gas gain remember the beam? | **Yes.** 18 / 15 / 15 % (A / C / D) lower after hours of beam, recovers in 4–10 h, falls in 1–2 h, driven by the protons. `q_rel` absorbs it in beam runs. Beam-off charges are not corrected |
| `jura`, refereed by `refjura` | Are muons missing below the Jura? | **Yes**, along the real skyline (χ² 72–81 for 90 cells; 119–130 flat; 188–196 none). It confirms the axes. A–C pair expectation unchanged |
| `colbias`, refereed by `refdet9` | Jumps of the electron pointing in chamber C | Tracks lost on dead strips, not angle errors. Do not change the angle map. The width of about 4.5 mm stays. The slope of 4–5 mm is a local difference of 1–3 mm, not a shift of the source |
| `close2`, refereed by `refdet9` | Close second tracks in A, early ones in C, X-ray points | No real excess (χ² 23 → 11 for 7 bins); the early C − A difference is mostly the subtraction; X-ray points agree in A (`geant` S-10 was wrong). Early second tracks at 8–10 ms: A 0.54 ± 0.05 %, C 0.58 ± 0.16 %; captures 0.73 ± 0.13 of Geant4 |
| `hvscan`, refereed by `refdet9` | Response against mesh voltage | Gain × 2 per 20 ± 1 V; at the production voltage 98 / 95 / 93 % (A / C / D) of the late triggers at higher voltage; recovery after the flash gets much slower with voltage |
| `wallcal` | Position along the SiPM bars | One calibration per bar: wall C 91 → 67 mm (`ntof_scint_stack/wall_bars.py`). Walls off for 19.3 h on 12–22 July, no published number biased |

## Late roles

- **`bigangle`, refereed by `refpair9`: neighbour pairs far from the axis.** At 150–350 mm about 50 ± 8 of the 80 pairs are one electron that grazes the second chamber and gets a wrong slope there. After the
  same cut 22 are left on 11 ± 2. At 60–150 mm 117 are seen on 81.5, none of this kind: **open**, in all arm pairs, from the capsule side by time. Inside 20 mm nothing changes (35 on 39). The walls alone give 1.17 ± 0.10 when the trigger points at the capsule.
- **`ring` (not refereed): why 60–150 mm has too many.** The pairs are additional, not moved outwards. A fit needs 1.2 × more second electrons (+13 ± 6) and 19–28 % of second tracks with a random slope (+22 ± 6); **round 10 (`slope10`): the slopes
  are right**, these are real scattered electrons, 1.6 × more than in Geant4, cause unknown. The sample `holistic6/neigh/r2_*` lacks electrons made outside the capsule, which give only 1.7 ± 1.3 pairs. Chamber B shows no surplus (7 on 14). Effect inside 20 mm: about +3 on 40.
- **`short9`, refereed by `refshort`: the 5–11 s activity.** Best candidate ²⁶ᵐAl (6.35 s) from the capsule, inferred. Expected 190 (INCL), 100 (Binary), 100 (75–190, cross sections); measured 219 ± 27. Early hard pulses from
  aluminium at most **1.3 × Geant4** (95 %). The ²⁸Al factor 1.4 between walls and plastics is either more electrons from the plates next to the walls or a 15 % error of the photon efficiency.
- **`flashbeam`, refereed and corrected by `refflash`: γ flash with the corrected beam.** Simulation / data 0.29 (0.17–0.48) / 0.45 (0.25–0.60) / 0.46 (0.26–0.61) for no target / B₄C / ³He. The right axes change ³He by −2 ± 2 %; the old
  simulation turned every particle by a random azimuth. A missing part that does not depend on the target is **not** shown: a common factor of about 2 fits July equally well (November prefers a constant part at 2σ).
  A measured charge that is too high by 2 is neither shown nor excluded. The high charge of 2–5 August is gas gain after beam pauses plus the base line of the current (A, C; only partly D). Shielding removed / before 1.007 ± 0.019.

## Traps
- **Pulse lists.** The lists of the DAQ runs hold only 78 % of the protons between 21 July and 10 August. For any activity use the accelerator log `holistic2/protons/bct/beam_intensity_*.csv` (time = psTime + 0.8 s).
- **Clock.** `t_wall` in the track tables and `t0` in `b.parquet` are local time written as if UTC (+2 h). The accelerator log, `beam_class` and the weather file are UTC.
- **Walls off.** `roles/wallcal/walls_off_intervals.csv`: protons were counted, triggers were impossible. Check it before using 224369–224406 or 224526–224540.
- **Pages.** `results/gain.json` is written by hand after the referee. Run `export_wallcal.py` after `export_scint.py`, and `export_hvscan.py` after `export_chambers.py`.
