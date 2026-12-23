# skeptic: is D's short gap real? The collected column is really shorter; "3.6 mm" is too precise.

**Code audit** (gap_lines, gap_bench, gap_position, gap_bench_halves, gap_closure, colsum). Read line by line; no bug found that explains the deficit.
- Units, x = 199.29 - p, signs, v(t) weighting: consistent. v_fit cancels in v_ang = kw v_b slope. Same X template family on both sides.
- Constant tan offset in kappa: a smooth offset field raises v_ang of D by 2.5 % (X) / 0.9 % (Y): +0.7 / +0.3 mm (kfield.py).
- D ratio uses beam-trigger noise: +0.1 / +0.3 mm (charge/ measured it). D dead strips absent from the sims: no T bias (charge/).
- The 652 ns point of D at x = +160 (X) comes from hot strips and must be dropped (tmap.py; also foil/).
- Bench ratio rests on three simulated gaps (25/28/31), n_TOF on five (23-31): all measured values are inside, no extrapolation.
- With these corrections the chain gives D about 27.1 (X) / 26.4 (Y), against 26.3 / 25.8. The offset correction was not applied to the bench side, so this is an estimate, not a new measurement.

**Independent estimate** (extent.py, extdata.py, bench2.py, a2.py; extent_data2.txt): strip displacement per unit true tan between the half-height edges of the raw column. No velocity, kw, pass fit, template or box fit. Read back on simulated muons.
| mm, X / Y | bench | n_TOF | change |
|---|---|---|---|
| D | 29.6 / 28.7 | 26.6 / 26.2 | -2.8 +- 0.4 stat |
| A (control) | 27.9 / 27.6 | 27.1 / 27.9 | -0.2 +- 0.3 |
| C | not calibrated (1.1 us column) | 27.2 / 27.6 | - |
D halves at n_TOF: x<0 29.1 / 27.2, x>0 25.1 / 25.4. Bench Y halves equal.
Bias: reads 0.4-1.2 mm below the chain for A, C and bench D, 0.3 mm above it for n_TOF D. So D minus the mean of A and C at n_TOF is -1.1 mm here, -2.2 mm in the chain. Systematic ~0.7 mm. Shared with the chain: the true tan and the simulation physics.

**Bench D**: the chain skipped the 425 and 465 V runs because their waveforms were not on the desktop. I fetched them from EOS (gb.py, gap_bench_425_465.csv): 425 V 30.0 +- 0.7 (X) / 29.2 +- 0.7 (Y), 465 V 29.1 +- 0.6 (Y). With the long run (30.1 / 29.9), 435 V (29.2 / 28.6) and 445 V (29.8 / 29.2) the weighted mean of nine values is 29.6 +- 0.2 mm, chi2 about 6.5 / 8 (X and Y share events, so the error is a little optimistic). The runs do not disagree. Limits: one mounting only, before the 30 June card work. short_run and longer_run were not analysed (no M3-gated table).

**Refuted as main cause**: pass tangent, kw, box template, noise. True-tan error from B: geometry/ finds A-D and B-D lines agree to 2 %.
**Cannot be decided**: (a) foil closer against ~3 mm lost sharply at the cathode over all of D; only the gas order speaks to it, ~1.5 sigma. (b) What moved. A foil held at 30 mm on the frame should recover at the edge; at y = -200, x > 0 D does not down to ~20 mm from the active edge, while foil/ sees a recovery within ~35 mm when averaging both edges. (c) Cathode against board: only the sign of the drift-line tilt separates them, 1-2 sigma in D.

**Confidence**: collected column of D shorter than on the bench 95 %; by 2-3.5 mm 80 %; larger at x > 0 95 %; foil as the cause ~70 %.
**Would change my mind**: a ~10 % error on the true tan common to B-D and A-D lines, or an extent on more bench mountings that scatters by 3 mm.
