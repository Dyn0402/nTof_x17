# n_TOF X17 follow-up, round 7 (2026-12-30): beam axes and absolute capsule numbers

Start with `report.html` (made by `make_report.py`). `axes_page/axes.html` explains the axes question with a slider. It follows `../holistic6`.
**These numbers replace the absolute capsule numbers of rounds 2 to 6.**

| Subject | Before | Now |
|---|---|---|
| Axes of the n_TOF beam file | used as ours | turned by 141.84°; public maps give 140 ± 3° |
| Slow beam centre from the capsule axis (x, z) | (10.9, 7.0) mm | (8.5, 5.2) mm |
| Al captures in the capsule, 3–16 ms, per 7e12 p | 5050 | 6690 ± 1020 |
| Capture tracks, data / Geant4 | 1.54 ± 0.34 | **1.10 ± 0.22** (falls with time, p = 0.03) |
| Share of the beam absorbed in ³He, ≥ 8 ms | 0.312 | 0.363 ± 0.056 |
| ¹²B, measured / predicted, ³He capsule | 0.91 | **1.24 (0.93–1.64)** |
| ¹²B, measured / predicted, B4C disc | 1.05 | 1.08 (0.8–1.45) |
| Al captures near the set-up (²⁸Al), 97.5 % | ≤ 1.3 × Geant4 | ≤ 1.2 (scaled) |
| Early hard pulses, ³He | 2.19 | 2.0–2.1 (scaled); stated limit |
| X17 in 8–76 ms, made / accepted | 0.011 / 1.6e-5 | 0.013 / 1.8e-5; still out of reach |

**Scan over the EAR1 direction** (24 directions, `axes_page/scan.csv`, `tools/scan_comb.py`; fits in `$WORK_DATA/ntof_pass2/holistic7/scan`): the sum of four measurements is best at 337°, the map (322°) is 0.4 in χ² above, the old axes (90°) 12 above.
Most of it is the number of captures; without it 1.9 (map) against 3.2 (old), which decides nothing. The building 380 is 1.1° clockwise from north (OSM and swisstopo photo); its neighbours lean by 4–5° the other way.

## Traps
- The fits of `ref6b` need `EAR2_OLD_BEAM=1 X17_SCINT_CAL=old`: they turn the beam themselves, so with the new default of `capsule_b12_fit.py` it would be turned twice.
- A ray trace of the capsule needs the scattering in the carbon fibre (one attenuation, 0.055 per mm). Without it, captures were 14 % and the ³He share 15 % off. `ref6b`'s capture factor 1.17 is 1.33.
- x_local of chamber C runs along −x. `ref6b/capx.py` left the sign out, and this made most of the "2σ preference" for the old axes.
- Use the ¹²B ratio from the fit WITHOUT the ¹²B yield (1.24). The other one (1.18) is partly circular.
- `EAR2_OLD_BEAM=1` gives the old beam in `capsule_b12_fit.py`; its stored results are not redone.
- The room model was not rerun: ²⁸Al and the hard pulses are scaled.
