# data: is 0.44 % / 0.41 % right, and is its denominator Geant4's population?

**The number is right. The comparison is not.** At >= 25 ms the tracks come from ¹²B β decay in the capsule, not from neutron capture. The Geant4 library contains captures only.

## Established
1. **Counting and selection.** No duplicate (event, track), no event with two times, no track without a time. Cuts that `pair_response` lacks (censored window, r28, t0, angle_calibrated) change `a` by x0.97 (A), x1.00 (C). `flow.csv`

   | step (cumulative), `a` in % | A | C |
   |---|---|---|
   | every x/y pairing | 1.50 | 1.68 |
   | reco gate (coincident, plausible) | 0.59 | 0.47 |
   | \|tan\| < 0.5 | 0.457 | 0.406 |
   | censored window | 0.443 | 0.406 |
   | r28, t0, angle_calibrated (final) | 0.442 | 0.406 |

   Bound: with every ungated second row counted as a real lepton, data/G4 is still <= 0.58 ± 0.05 (from the 'wall'-preselected digitised sample; reco showed that this favours Geant4 by up to ~x1.3).
2. **Late clock.** 222,168 bunches, every trigger, live-time corrected (dead time 0.21 ms, ~25 % at 25 ms): τ = 29.4 ± 0.8 ms (control's audit; mine 29.0 ± 0.6). ¹²B is 29.14 ms. Direct captures fall as t⁻⁴ (local lifetime 7-12 ms). The October rejection of ¹²B (T½ 23.5 ms) had no dead-time correction.
3. **Remainder after ¹²B and cosmics.** It falls as t^-3.6 to t^-4.8 and has the absolute Geant4 capture rate within x1.0-1.45 at 12-30 ms, with no free normalisation.
4. **Supporting evidence from others.** Electrons above the 7.7 MeV capture limit belong to the 29 ms component and not to the t⁻⁴ one (control T1, trigger). 90 % of late singles point within 40 mm of the capsule, which excludes hall-wide captures.
5. The library is generated above 1 meV, i.e. nothing after 44 ms, while the fit runs to 75 ms.

## Denominator, 25-74 ms
| source | triggers | tracked singles |
|---|---|---|
| ¹²B | ~94 % | ~98-99 % |
| captures | ~2.6 % | A ~0.2 (0-1) %, C ~0.5 (0-1.5) % |
| cosmics | 3.7 % (25 Hz) | ~0.5-1 % (estimate; own pair fraction 2.6 / 2.3 %, adds < 0.03 % to `a`) |

Tracks more than 40 mm from the source: 9-11 % (mostly resolution and scattering; non-pointing sources < ~5 %, control). ²⁸Al and other long activation: not visible, <= 0.2 Hz (October study). Noise fakes among singles: not measured separately.

## Pair fractions (accidentals from bunch intensity at fixed time) — `inten3.csv`, `syst.csv`
| | A | C |
|---|---|---|
| ¹²B events | 0.43 ± 0.01 % | 0.385 ± 0.013 % |
| **captures** | **1.5 ± 0.25 stat, range 1.0-1.7 %** | **1.18 ± 0.18 stat, range 0.8-1.4 %** |
| Geant4 as quoted | 2.24 % | 1.91 % |
| x 0.70 (physics: Geant4's ²⁷Al cascade) | 1.57 % | 1.34 % |
| x ~0.8 (reco: eps2; measured in A, assumed in C) | ~1.25 % | ~1.1 % |

Data/Geant4 on captures is 1.2 (0.8-1.4) in A and 1.1 (0.75-1.3) in C: consistent with 1. The factor 5 is a replacement of the source, not an efficiency; do not multiply other factors onto 0.20.

## Rate fit
Its x axis is the dead-time-limited tracked rate and not the true rate. Using the live rate lowers `a` by ~3-5 %. No run or period carries the result (chi2 43.6/29 A, 22.8/29 C).

## Refuted
Losses in stage 3, view or slim cuts; event-identity errors; accidentals; time-flat backgrounds; ambient hall neutrons as the late population.

## Not decided
- Whether 0.43 / 0.385 % is what ¹²B gives. Control's stand-in (lone Compton electrons) gives ~0.30 / 0.25 %, without bremsstrahlung. Needs a ¹²B source in Geant4 (physics).
- Absolute ¹²B yield (physics); which carbon it is made in is inferred from pointing only.
- Capture pair fraction better than ~30 %: limited by the capture share at 12-20 ms (early chamber losses, τ).
- Captures give fewer tracks than Geant4, x~0.35 (A), x~0.55 (C). The cascade explains x0.59; A's excess loss is probably early inefficiency, not shown.
- chi2 is poor for the clock before 40 ms and for C (75/57).

Confidence: ¹²B dominates >= 25 ms ~95 %; "no missing capture pairs beyond ~30 %" ~80 %.
Would change my mind: a lifetime clearly off 29 ms in dead-time-free n_TOF hits, a computed ¹²B yield too small by > 5, or a ¹²B simulation with a pair fraction far from 0.4 %.

## Scripts (this folder)
load, late (compact tables), lib, flow, lost2, digi_flow, absrate, clock, clockfit, cap, abs2, inten3, syst. **Superseded, do not use: inten.py/csv, inten2.py/csv** (biased capture shares).
