# geometry: is the velocity factor v_ang of chamber D wrong?

**Verdict: no. My hypothesis is refuted.** A 29.6 mm gap needs v_ang = 33.6 um/ns. Every route gives 27-31. What these tests fix is the length of the COLLECTED charge column, not the position of the foil.

## v_ang of D and the gap it gives
Gap = v_ang x T_box / ratio, T_box 863 (X) / 848 (Y) ns, ratio 0.968 / 0.960 (charge agent's beam-off-noise value; the report used 0.975 / 0.979).

| route | uses B? | uses the pass's fit? | v_ang X / Y (um/ns) | gap X / Y (mm) | script |
|---|---|---|---|---|---|
| B-D lines, as in the report | yes | yes | 29.7 / 29.6 | 26.4 / 26.1 | gap_lines.py |
| B-D lines, free offset (robust fit, abs(tan) < 0.45) | yes | yes | 30.05 +- 0.19 / 29.68 +- 0.11 | 26.8 / 26.2 | t1_freealign.py |
| B-D lines, z_B term only (free of any tangent offset that depends on the place in D) | yes | yes | 30.56 / 29.89 +- 0.17 | 27.2 / 26.4 | t1_freealign.py |
| raw centroid per 60 ns sample on the B-D slope, run_149, T on the same tracks | yes | no | 27.3 +- 0.7 / 28.0 +- 0.5 (X reads 3-9 % low on simulation) | 25.8 +- 0.8 / 25.7 +- 0.6 | rawspeed.py, stream.py, t8_final.py |
| A-D lines / B-D lines, ratio 0.997 / 0.998 (+- 0.02) | no | yes | as B-D | as B-D | t7_AD.py (d_b tables) |
| pointing at the capsule, relative to A and C | no | yes | ~28.3 (+- 4 % syst) | ~25 | t5_point.py |
| durations + water of A and C, D as wet as C | no | no | - | 27.3 (upper limit; 26.7-28.0 for C = 28.0-29.4) | t4_gas.py |

## Established
- No alignment freedom (offset, rotation, separate position scales, tilt, by period) reaches 33.6. The largest value is 31.5 / 30.6 (cubic fit, slope at tan 0); A and C show the same cubic and rise too. A distance error would have to be 56 mm.
- The reconstruction does not compress D's angles. Simulated muons, full production reco, D bundle (v_b = 31): true 29.5 -> 29.54 +- 0.10 / 29.33 +- 0.10; true 33.6 -> 33.41 +- 0.11 / 33.38 +- 0.08. So it follows the true speed to 1 %, whatever the bundle's v.
- kw = 0.854 / 0.872 is legitimate, but it is bookkeeping. v_t = 29.44 mm / T is a definition, and kw was fitted so that kw x v_t = strip speed. "kw 0.86", "timing and angle velocities differ by 12 %" and "D is short" are ONE number (29.44 x 0.86 x 1.03 = 26.1). They must not be counted as three.
- The pointing factor: slope / pointing is 0.911 in D, 0.956 in A, 0.967 in C, so D would want tan x 1.10. This asks for a LOWER v_ang, i.e. a shorter gap. It has the wrong sign for my hypothesis; it does not conflict with the lines beyond the 4-5 % that A and C also show. I found no D-specific source for "1.12": in the repo that number is the old is2_v2 focus k of A and C.
- Halves: v_ang x<0 / x>0 is 29.7 / 31.4 (X), 29.1 / 30.9 (Y), +6 %. Raw: 26.9 / 30.9, 27.7 / 29.6. Faster where the column is shorter. The raw gaps in halves (26.1 / 27.8, 26.1 / 26.3, errors 0.8-1.6 mm) cannot confirm the 2-3 mm difference between the halves.

## Not measurable
- **Chamber B's gap.** 42 sub-runs of run_149, raw waveforms, 105 / 185 clean lines: no column end inside the 1.2 us record (box 1460 +- 70, 1360 +- 120 ns), centroid moving at 15.8 +- 2.4 (X) and 4.8 +- 0.8 (Y) um/ns. X and Y disagree by a factor 3, so there is no uniform drift field (no field-shaping rings). More lines do not help. Keep the bench value and say it is not measured.
- D's gap from gas alone: without the flow order A->B->C->D the durations allow 29.6 mm (D would have to be drier than C by ~60 % of the A-C difference). Equal water ingress per chamber fits badly (chi2 25/7); r free gives 27.4 +- 0.5 mm.

## Cannot be decided here
Foil closer to the mesh, or ~3 mm lost sharply at the cathode. Both give the same v_ang, T and lines.
B's fitted position may refer to mid-gap instead of the mesh. Then the lever arm is 3 % shorter and D's gap is 3 % smaller, not larger.

## Confidence
v_ang of D right within 4 %: 95 %. That it is not the cause of the 3 mm: > 97 %. My value of the collected column: 26.5 mm, +- 0.7 (syst).
It would change my mind if: the D sample were shown to have a selection on the assumed scale (the 60 mm pairing cut allows +-0.125 in tan, 2.4 x the shift needed at tan 0.4), or a B-free line sample gave > 32 um/ns.

## Notes
Raw data: 42 sub-runs of run_149 fetched from EOS (D and B only), extracted to raw_*.npz, local copies removed. A third simulation (29.6 mm, v 29.5) was stopped as not needed.

Not done: D with the scintillator wall positions was not re-measured. The existing value (rerun/ntof/tests/d_b, s = 1.05, range 0.97-1.11) is too loose to separate 0 from 13 %. The bench velocity ratio D/C (37.4 / 25.6 um/ns in the long run) cannot be carried over, because C and D held different water there.
