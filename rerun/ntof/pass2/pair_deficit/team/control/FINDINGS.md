# control: controls, audit and factor budget

## Answer
The factor of five is a comparison of two different sources. At >= 25 ms, where the data number is fitted, about 94 % of the triggers and ~98 % of the tracked singles are electrons of 12B
(lifetime 29.14 ms), made in the capsule's CFRP by the fast neutrons of the flash. The Geant4 library contains only captures of 1 meV - 2 eV neutrons, which are ~3 % of those triggers.
A 12B electron has no partner. Its second tracks are its own delta rays, and they give the observed fraction. The source was proposed and first measured by `data`; I tried to break it and could not.

## Factor budget
0.20 is not a product of inefficiencies. The prediction has to be replaced, separately for each source.

**(a) Late sample, >= 25 ms: the prediction for captures (2.24 / 1.91 %) is replaced by the one for 12B.**
| | A | C |
|---|---|---|
| true second track, 12B in Geant4 (own reading) | 0.71 +- 0.03 % at the arm's own edges | 0.74 +- 0.03 % |
| through the pass-2 chain, + close fakes | 0.37 +- 0.04 % (physics) | 0.35 +- 0.04 % (physics' digitised C sample, read by me) |
| x real/digitised waveforms (reco 0.96, 0.84; not on the fakes) | 0.36 +- 0.04 % | 0.30 +- 0.04 % |
| data, 12B part | 0.43 +- 0.01 % | 0.385 +- 0.013 % |
| **data / prediction** | **1.2 +- 0.15** | **1.3 +- 0.2** |

The chain uses wall 0.6 MIP and plastic 3.2 MeV (true fraction 0.65 %); at the real edges it is ~0.71-0.74 %, which would raise the prediction by about x1.1. An excess of 1.2-1.3 is left, at 1.5-2 sigma. It may be constant noise tracks (physics: 0.05-0.1 % can be neither explained nor excluded). There is no deficit.

**(b) Capture component (unmixed from 10-25 ms).** Factors on the PREDICTION, each entering once:
| factor | enters | A | C | source |
|---|---|---|---|---|
| brief's formula | | 2.24 % | 1.91 % | |
| like-for-like eps2, eps1, angle migration, data cuts | eps2, eps1 | x0.84 +- 0.09 | x0.90 +- 0.09 | reco |
| trigger edges, wall group, resolution, 20 ns | r2 | x1.03 +- 0.05 | same | trigger |
| wrong Al gamma cascade in Geant4 | r2 | x0.77 +- 0.07 | same | physics |
| real against digitised waveforms | eps2 | x0.96 +- 0.07 | x0.84 +- 0.06 | reco |
| **prediction** | | **1.43 +- 0.23 %** | **1.15 +- 0.18 %** | |
| data, capture part (data; range with systematics) | | 1.5 (1.0-1.7) % | 1.2 (0.8-1.4) % | data; trigger and I find 1.1-1.8 |
| **data / Geant4** | | **~1.0 +- 0.3** | **~1.0 +- 0.3** | |

x1.00: biasing/weights, random triggers, event identity, other-arm triggers. Already inside reco's number, do not apply again: censored window, r28, t0 (x0.97 / 1.00).
The bench recovery 0.47 / 0.39 is not a factor: the route that used it had already multiplied by a two-track efficiency (reco). That is why the two routes of the brief disagreed.

## Established
1. **Different-chamber pairs are short of the capture prediction too** (`cross.py`, `wall2.py`). One adjacent chamber, own arm fired: data 0.125, 0.107, 0.169, 0.060 (+-0.013) %, captures 0.42-0.50 % before efficiency. No two-track separation is needed there, so two-track finding cannot be the main cause. 12B in Geant4 gives 0.145 +- 0.01 x 0.83 = 0.12 %, data mean 0.115 (`b12_audit.py`).
   The four directions scatter by more than their errors (D's efficiency is not measured), so this closes to ~20 %, not better.
2. **The walls miss the pairs as well**: second non-adjacent wall group in tracked triggers, data/G4 = 0.26 +- 0.05 (`wall_same.py`); in all triggers 0.45 +- 0.05 (trigger).
3. **Late lifetime**: my refit in five classes of bunch intensity gives 29.4 +- 0.8 ms (`tau_check.py`; range 28.1-30.2). `data`'s own variants spread 26-31 ms and trigger's independent scintillator clock gives 30.7 +- 1.1 (stat).
4. **Energy above the capture limit**: 0.39 +- 0.02 % of the late singles in A leave > 10 MeV in plastic + liquid and follow the late population, also when they point at the capsule (`ls_tail.py`). A capture electron has <= 7.5 MeV. trigger: > 7.7 MeV in the plastic, 29 ms part 1.21 %, capture part 0.10 % (I reran it).
5. **Tracks per late trigger** 0.74 (A), 0.63 (C): 12B in Geant4 0.77, 0.73; captures 0.40, 0.38.
6. **Pairs per trigger**: 0.353 % (A), 0.267 % (C) per late trigger, 0.23, 0.24 (+-0.02) % per capture trigger (`pairs_per_trigger.py`).
7. Geant4's cascade defect (7.72 MeV gamma in 66 % of Al captures instead of 21-27 %): confirmed in the lepton table and in the source. The 12B yield: input value 36+-5 mb checked in the paper, arithmetic reproduced; good to a factor ~1.5.

## Refuted
Two-track finding, stage-3 or view cuts, trigger logic, random triggers, biasing, a time-flat background (28Al, cosmics) or a non-pointing one as the cause of x5.
My own errors, withdrawn on the board: a x1.6 factor from the plastic threshold (I had tested each lepton alone, not the bar's sum); "the diluting singles have the capture time profile"; "cross-chamber pairs are mostly two gammas" (45 % are e+e-); a delta-ray expectation of 0.30 % made with the wrong eps2.

## Undecidable with what we have
- **The capture pair fraction to better than ~30 %.** It needs the capture share of the tracked singles at 10-25 ms, which is degenerate with early chamber efficiency. If the track yield is left free, f_capture runs to 2-4 %. The closure in (b) is therefore consistency, not a measurement of Geant4's pair rate. All three estimates use the same clock and are not independent.
- **Capture triggers give too few tracks**: 0.13-0.20 per trigger against 0.40 in Geant4 (cascade: only x0.88). Early efficiency loss or captures in material that is not in the library (40.6 kg of Al mechanics). With the cascade corrected, the capture trigger rate in the data is ~2x Geant4. Open.
- Geant4's conversion rate itself: tested independently only to 30-40 % (physics).
- **Ratio against separation, opening angle and energy**: I did not make these for captures. The late pairs are 12B delta rays, so the earlier shape comparisons of the correlated pairs at >= 25 ms with Geant4 captures (the 9.5/6 in A) carry no information on captures.
- 12B chain, lone electrons: one fake pair in 250 events, so the fake term (0.05 %) is taken from capture singles. Taken literally, that sample gives 0.75 +- 0.43 % in total.

## Confidence, and what would change my mind
12B dominates >= 25 ms: ~97 % (clock, energy, pointing, absolute yield, tracks per trigger, both pair controls). "No missing capture pairs beyond ~30 %": ~75 %.
I would change my mind on a precise dead-time-free lifetime off 29 ms, or on a capture-only sample (< 10 ms, understood efficiency) with f_capture < 0.7 %.

## For the lead
- Any other analysis on tracks after ~20 ms that assumes capture electrons (angles, calorimetry, backgrounds, `LATE_MS`) uses mostly 12B.
- Needed on condor, not submitted: the library with a correct Al cascade and the mechanics; a 12B-in-CFRP sample (a fast-neutron sample would also test the yield).

## Scripts (this folder; run from here with the repo's .venv unless stated)
g4_cross.py (builds g4_tracklike.parquet), cross.py, wall2.py, g4_wall2.py, wall_same.py, trk_given_wall.py, g4_trk_given_wall.py, timeprof.py, g4_point.py, ls_time.py, ls_tail.py, delta.py (from team/), tau_check.py, pairs_per_trigger.py, b12_audit.py (from team/physics/).
Superseded: g4_trig.py and g4_thr.py threshold scans (own-lepton deposits), fit2.py, fit3.py. build_ev.py needs 40 GB of memory: do not rerun; use data/load.py.
