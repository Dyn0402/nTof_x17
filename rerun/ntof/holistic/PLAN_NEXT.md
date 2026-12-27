# Plan after the wide check of the n_TOF data (2026-12-26)

Read `report.html` first. Dylan answered the open questions on 2026-12-26. This file records the answers and turns them into work.

**Status 2026-12-26, evening: parts A, B, C, E and F are done (`../holistic2/report.html`). Part D (hall and holders) still waits for Dylan.**
| Part | Result |
|---|---|
| A | track tables `stage3_r4`, checked by a referee; they become the default together with the new tracks of D |
| B | D is repaired from 20 ms on; before that the tracks are not in the waveforms. Pass of 18–30 ms: cluster 4894187, then `rerun/ntof/pass2/r5/README.md` |
| C | `--pixe k` in MX17_Full_Geant, +4 % CPU |
| E | second tracks: A 1.24 ± 0.08, C 1.32 ± 0.07, the excess is common and its cause is open. The 14–23 % between gammas and electrons was an artefact of the estimator |
| F | ¹²B half-life 20.45 ± 0.21 ms; chamber B usable in 62 of 272 h; tracks from outside 16.1 ± 1.3 %; ledger of errors in `../holistic2/roles/syst/` |


## Dylan's decisions

| # | Question | Decision |
|---|---|---|
| 1 | What stood around the detectors that is not in Geant4? | Dylan brings all pictures in the next days, and we rebuild the hall as far as we can. **No room modelling before that.** |
| 2 | Size and holder of the B4C disc | Same: wait for the pictures. |
| 3 | Chamber D before 26 ms | **Try to repair it**, do not just cut it away. |
| 3b | Acquisition `260810_04H59_010` of chamber A | Drop it. |
| 4 | Coincidence flag of arm A | Rebuild it. |
| 5 | Gas gain, arrival time and X-ray flag in the track tables | Add all three. |
| 6 | X-rays after ionisation (PIXE) in Geant4 | Yes, where it is needed. |

## Work, in this order

### A. Track tables (decisions 3b, 4, 5): table work, no new reconstruction expected
1. **Drop chamber A where its drift voltage was off.** The HV log shows why the acquisition is bad: the drift channel 9:0 tripped on 2026-08-10
   at 05:52:38, and its power was off from 05:52:44. The resistive strips stayed at 540 V. The start of the next sub-run (stat090_0010, from
   05:59:51) has 141 more readings below 690 V, so its first acquisition must be checked too.
   Look for the same condition in the `hv_monitor.csv` of every production sub-run and chamber, and make one list of excluded times from it.
   Place: `sept26_prelim_analysis/pass1_tracks.py` (one exclusion list that `gated` respects).
2. **Arm A's coincidence flag.** Centre the ±25 ns window of `candidate_filter.py:87,135` per arm (A −16, B +9, C +1, D 0 ns), then rebuild the
   flags. `match` made corrected flags in `$WORK_DATA/ntof_pass2/holistic/match/flags3/`; use them as the check. Expected: 17 % more late A tracks
   with the flag, and no loss in C and D. Take the time since the flash from one reference per bunch at the same time
   (`ntof_dream_merge/ntof_io.py:314`; not for beam-off runs).
3. **New columns:**
   - charge corrected for the gas gain: `roles/dedx/gain_apply.py`, tables `tables/gainmap_A.csv`, `gainmap_C.csv`, `gain_flash.csv`. A and C only.
   - arrival time from the charge profile: `roles/match/{pf,est,pairs1}.py`. The A–C spread falls to 38 ns (from 59). A and C only.
   - X-ray point flag, f ≥ 0.85: `roles/close/blob.py`. Its two-track cut was chosen after seeing the events, so test it on an independent half.
4. **Triggers without a hit** are missing from the tables (291,328). Add the full trigger list so that rates per trigger are right.
5. Update `docs/PARAMETERS.md`, write before/after numbers, then redo the analyses of `rerun/ntof/pass2/pair_deficit/AFFECTED.md`.

### B. Chamber D before 26 ms (decision 3): needs waveforms
**What is wrong.** Groups of D's channels carry the same oscillation, with a period of about 300–400 ns. The reconstruction makes tracks out of them
(`figures/tracks_d_displays.png`, panels "junk"). At 8–20 ms 60–78 % of D's tracks are false. D also loses real tracks: relative to A it
has 0.66 of the pointing tracks after 26 ms, 0.22 at 20 ms and 0.03 at 12–14 ms.

**Already tried, do not repeat:** adding the channels to the hot list (switch `osc`, roadmap 4.9) lost late tracks that the wall confirms, and was
rejected. The common-mode correction `deflect` does not carry D's waveform. The waveform test adds nothing to `d_faint`.
See `rerun/ntof/ringing/README.md`, section "Chamber D".

**Proposed (not tested).** The wave is the same on all affected channels of an event (correlation 0.99 in x), and a track is a single pulse on
neighbouring strips. We therefore measure the wave in each event from the affected channels away from the track, and subtract it with one factor per
channel. The channels stay usable for the track.
1. First find out whether the lost tracks are in the waveforms at all. Use triggers at 12–25 ms with a signal in D's wall and plastic, and look for
   track charge after the subtraction. If the pulses are not there, for example because the chamber's gain was still low, the loss cannot be repaired
   and only the false tracks can be removed.
2. Remove false tracks: a flag for windows in which the wave explains the charge.
3. Re-reconstruct 3–4 sub-runs of run_145 with the subtraction. Judge by: false-track share at 8–20 ms, tracks confirmed by the wall, the D/A ratio
   against time, and **no loss after 30 ms**.
4. Only if that passes: all of D. Size it with the `condor-campaign` skill.
Until then, do not use D before 26 ms.

### C. PIXE in Geant4 (decision 6)
Add it as an option of the physics list (`emp->SetPixe(true)`; patch notes in `roles/close/FINDINGS.txt`, section 5). It takes about 7 times longer. **Caution (2026-12-27):** Geant4's own PIXE has no K-shell cross section for GeV muons and gives about 7 times too few X-rays next to beam-off muons; ¹²B electrons are not affected. Vacancy sampling that works for muons: `rerun/bench_xray/geant/` (FINDINGS.txt, g4mod/XrayScorer.hh).
Use it for samples in which a second track or a small charge in the gas matters: the ¹²B sample first, then pair backgrounds. It is not needed for rates,
scintillators or neutron transport. Then compare the second tracks again with the points left in, which removes the cut chosen after the fact.

### D. Hall and set-up in Geant4 (decisions 1 and 2): WAIT for Dylan's pictures
From the pictures: material with hydrogen near the detectors (cables, holders, foam, polyethylene), the B4C disc and its holder, the walls and
floor. The new model must describe three measurements together:
- the signals in the plastics (hydrogen captures now 3.3 times Geant4, 3–7 MeV 5.7 times),
- the ²⁸Al activity (now 0.7–1.0 times Geant4, so it must hardly rise),
- the early capture triggers (270 per pulse against 28), for ³He, no target and B4C.
Simulate neutrons up to at least 100 keV and compare the plastic signals first: they need far fewer events than the triggers.

### E. Still open without a decision
- Chamber C has 1.37 ± 0.12 times the simulated second tracks. Next test: overlay of real tracks on a second run.
- The plastic energy scale differs by 14–23 % between gammas and electrons.

### F. Wishes from Dylan's daily note of 2026-12-25
- **¹²B lifetime as a proper measurement**, and similar physics measurements. We have 29.7 ± 0.2 ± 0.5 ms (`roles/yields`), and the ²⁸Al decay is seen
  too. To do: a full list of uncertainties and one figure for the paper.
- **Chamber B against the time since a recharge** (`roles/tracks`, T13): the angle needs a drift velocity as a function of this time.
- **Tracks that miss the capsule** (5–6 %): cosmic muons are counted separately in `roles/tracks`; the room background is not simulated for them (part D).
- **Uncertainty accounting and consistency checks** once the tables of part A are final.
