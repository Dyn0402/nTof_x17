# n_TOF X17 follow-up, round 4 (2026-12-29)

**Absolute capsule numbers (beam place, captures, ³He share, ¹²B yield, limits) are replaced by `../holistic7` (2026-12-30).**

**Corrected by `../holistic5` (same day): the A–C pair lack was an error of the simulation, the X17 acceptance is 1.0 (A–C) and 3.8–4.1 (all), and the early ratios are 1.58 / 2.08 / 2.19.**

Start with `report.html` (made by `make_report.py`). It follows `../holistic3`.

| Subject | Now |
|---|---|
| Plastic energy scale | corrected: `ntof_calorimetry/scint_cal.py`, one gain per run period |
| P(wall) after 25 ms | 0.630 ± 0.012 (was 0.574; the time window was too narrow) |
| ¹²B, measured / predicted | 0.92–0.93 (0.70–1.20) |
| Early pulses 3–7 MeV, data / Geant4 | 1.43 / 1.80 / 2.09 (none / B4C / ³He, lead in the lower pipe): stated limit, cause unknown |
| A–C pairs, 129–164.5°, 8–26 ms | 7 seen, 22.1 ± 1.8 expected: stated limit, chosen after the look |
| X17 | no useful sensitivity: about 80 X17 per capture expected as limit |

| Role | Subject | Referee |
|---|---|---|
| `response`, `spec` | response of the plastics (`spec`'s curves are superseded by `response`) | `ref4c` |
| `pwall` | wall share of late pulses | `ref4a` |
| `hard`, `metal`, `photons`, `hallfe`, `moder` | missing early hard pulses | `ref4b` (early part only) |
| `captrk` | capture tracks from the capsule | `ref4b`, `ref4c` |
| `pairs2` | pairs in two chambers, X17 acceptance (the top block of its findings replaces the rest) | `ref4d` (before the corrections) |
| `halflife` | ¹²B half-life | `ref4c` |
| `flashlink` | gamma flash against early pulses | – |

Scripts are kept as they were run, with paths to `/media/ucla/work/ntof_pass2/holistic4/<role>/`. Lines and scripts that quote internal n_TOF documents are left out.

## What is superseded
- `../holistic2`: "the captures in the capsule agree with Geant4 (0.93, 0.91)". It used a wrong efficiency. Use `roles/captrk/eff_early.csv` for early rates of A and C.
- `../holistic3`: P(wall) after 25 ms, and the early ratios 2.1–2.5, which used the old energy scale.
- The A–C pair excess at 110–150° of the model with the aluminium sheet.

## Traps
- `scint_cal` functions need `run=` or `period=`. `X17_SCINT_CAL=old` gives the previous scale, which the scripts of rounds 2 and 3 need.
- Wall and plastic coincidences: correct the flash time per bunch and channel, or use a window of ±40 ns.
- `ntof_gamma_flash`: `station_phase_space_ours_shielding.npy` has the right proton number. `station_ps.txt` still needs a factor 0.5.
