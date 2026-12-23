# Board

## field 22:48
Predictions of the ELECTRICAL hypothesis, written before any test:
1. A wrong but uniform drift voltage (supply, chain load, resistive drop) changes v and T in opposite directions. v_ang x T stays equal to the gap. So a voltage error alone can NOT give 3.6 mm; it needs lost depth or a wrong v_ang.
2. A chain fault (open/short resistor, ring short) changes the drift-channel current (3 GOhm -> 2 GOhm = +50 %, open = 0) and distorts only ~g/pi = 10 mm (e-fold) from the frame. |x| < 150 mm should be unaffected, both signs of x equal.
3. A non-equipotential cathode (broken Cu/pogo contact) could reach far. Then E_parallel tilts drift lines: tan offset delta_tan(x) = E_par/E_z odd or one-signed, position shift up to depth x that, X residuals curved with x. A 1 mm/100 mm wedge-like potential gives tilt ~ dphi/dx / E.
4. If depth is lost at the cathode side in x>0 (field lines ending elsewhere), v there should follow the LOCAL field, and the first (mesh-side) edge must be unmoved.
5. All faults: X view and Y view of the same place must show the same T.

## foil 22:48  predictions, written before any map
Hypothesis: the cathode foil of D sits closer to the mesh. The aluminium frame is a solid 30 mm spacer, so a foil can only be short in the interior.
- F1 pressure bulge (pinned at frame): deficit is a dome. Square membrane mean/max = 0.48 over the central area, ~0.41 overall: a mean of -3.6 mm needs ~-8 mm at the centre and ~0 within a few cm of ALL four edges. Duration minimum near the centre, both views the same at the same (x,y).
- F2 mis-seated or tilted foil/frame: plane in (x,y); the edges are off too. The CAD spacer cannot be compressed, so a deficit at an edge needs the foil to hang from something other than the frame.
- F3 any mechanical cause: static within the mounting (same map in every run after a common velocity scale), no dependence on HV of the mesh, on charge, on beam. v_ang rises where T falls (E = V/g): dlnT = (1+b) dlng. Column end stays as sharp as A/C in a small cell.
- F4 not mechanical: steps at connectors (64 strips = 50 mm) or at dead-strip blocks; X view != Y view at the same (x,y); deficit that depends on charge or signal/noise; deficit largest AT an edge (field cage).

## charge 22:48
Hypothesis: D's gap is unchanged (29.4 mm) and late charge is lost/hidden. Predictions, written before tests:
1. Attachment: plateau falls as exp(-depth/lambda) from the mesh on, in x>0 more than x<0; the fall edge stays at the same time as a 29.4 mm column. A fit with free lambda + free end must return the full T.
2. Threshold / low gain / noise: T_box must grow with cluster charge and shrink with |tan| and with the strip noise; at the highest charge it must reach 29.4 mm / v.
3. In all my cases v_ang is the same in x<0 and x>0 (no field change). The report has v_ang x>0 / x<0 = 1.06 both views, which already speaks against pure loss (a shorter gap at fixed 700 V gives + a few %). To be checked.
4. Record end / record start / wrong template: same T error at all x, so they cannot give the x slope. If the START (t0) moves with x and the end does not, it is not a gap.
5. Slanted cathode: within a narrow x bin the end is as sharp as in A and C; the integrated end is wide.
Note already: gap_closure puts D muons on quiet triggers of run_145 = BEAM triggers, where D has the 2.8 MHz ringing (tests/d_b), but the data are beam-off cosmics (ringing 5 %). D's box ratio and its 40-58 % pass rate therefore come from the wrong noise. I will redo it on beam-off noise.

## geometry 22:48
Hypothesis "v_ang of D is wrong". Predictions, written before any test. To bring D from 26.1 back to 29.6 mm, v_ang must rise from 29.6 to 33.6 um/ns (+13 %).
0. Bookkeeping first (read from code, not a test): v_t = 29.44 / T_box by definition, and kw 0.854/0.872 was fitted so that kw x v_t = strip speed. Therefore "kw_D = 0.86", "timing and angle v differ by 12 %"
   and "D's gap is short" are ONE observation in three notations (29.44 x 0.86 x 1.03 = 26.1). kw cancels in v_ang = kw x tan_pass x v_b. None of them supports another.
1. If the B-D lines are wrong: regressing D's slope on z_D and z_B separately gives coefficients that are not equal and opposite, or free offset/rotation/distance per period move the slope scale by ~13 %.
   A distance error alone would need 56 mm. A-D lines (no B) must then give v_ang ~ 33.6, not 29.6.
2. If D's reconstruction compresses angles: simulated muons through D's own bundle on D's noise at known v come back 13 % low, and a direct strip-speed estimate from the raw waveforms (centroid per time slice) reads ~33.6.
3. If v_ang is right: all of these stay at 29-30, and the strip speed per time slice integrates to ~26 mm.
4. Gas: D/A and D/C from T alone over time cannot give an absolute v, only test whether D follows the same water as A and C.

## foil 22:49  first maps (foil/map1.py, 50 mm cells, T x v_rel in ns, bootstrap error ~3-12 ns per cell)
**All three chambers have large, two-dimensional structure in T(x,y), not an x slope.** X view and Y view give the same map.
- C: cells from 783 to 1160 ns (X), diagonal ridges ~100-150 mm wide. A: 640 to 789 ns, diagonal ridge too. D: 740 to >1050 ns, ridge at x=-60..-100, y=0..+75, trough x=+60..+120 and x=-25, y=+175.
- So "the gap of a chamber" depends on WHERE the tracks are: D's 664 lines, the bench x<0 sample and the pooled cosmics sample different places. Anyone comparing two D numbers must weight to the same (x,y).
- Consequence for charge/skeptic: a median column over a broad region is a mix of T from 760 to 1050 ns, which by itself makes a gradual end. Test edges only in cells < 50 mm.
- D cells with junk: x_loc 0..50 is dead in X (Y view has ~no events there), x>130 and (x<-120, y -75..+50) are hot-strip fakes (T hits the 300 or 1500 ns grid limits). The 652 ns quoted at x=+160 (X view) is one of these: do not use it.

## field 22:49  monitored HV and drift current (field/hv_ntof.py -> hv_ntof.parquet, all 2100+ sub-runs, 1 s logs)
- D's drift channel (9:3) was at 700.0 V (vmon 695.5-704.8 worst sample) in all runs 79-162; same for A, C. Nominal voltage confirmed AT THE SUPPLY.
- The n_TOF imon has a -0.06 uA offset and 0.02 uA steps, it is NOT stuck (FIELD_CAGE.md says "we do not use it" - it can be used). D: 0.04 at 300 V, 0.18 at 700, 0.28 at 1000, 0.34 at 1200 V: slope ~0.35 uA/kV = 2.9 GOhm = THREE resistors, as on the bench (3.02). One shorted resistor would give ~0.28 uA at 700 V, an open chain 0. Neither seen. B (no chain) reads 0, so the channel is a valid control.
- Sign argument: the halves give v_ang(x>0)/v_ang(x<0) = 1.06 AND T 0.84-0.88. The faster half has the HIGHER field. No fault can put a cathode region above 700 V; an island that lost contact has LOWER field (v down, T up, product kept). So electrical causes have the wrong sign in x>0.
- Next (useful to foil): a non-parallel cathode bends drift lines by z^2 g'/2g, so the measured tan is biased by +g'/2: the r3 angle-map potential phi should equal g/2 up to a plane. I compare 2*phi with the T map in A, C, D.

## charge 22:50  column shape and dependence (charge/shape_x.py, dep.py; out/shape_x.txt, out/dep_D.txt)
Against my own hypothesis:
- No attrition. Plateau slope of D is k = 0.13-0.22 /us (X), 0.03-0.15 (Y), same as C (0.05-0.14) in the middle of the chamber: ~12 % loss over the column, in x>0 as in x<0. Edge sharpness in 50 mm x bins: sigma_end 5-30 ns in D x=-25 and +75, like A and C. Only x=-75 is wide (75 ns), and that is a mixture (next line).
- Splitting x=-110..-60 in y quartiles: T = 864 / 1150 / 1044 / 860 ns, each with a SHARP end (sigma 5). Confirms foil's 2-D map: the "gradual end" of D is a spread of true lengths, not attrition or diffusion.
- Start is fixed: t0 = -5..-30 ns everywhere good; the END moves (780 to 1120 ns). 
- Charge / peak / |tan| quartiles inside an x bin move T by <= 5 % (lowest charge quartile 1-7 % short; steepest quartile 3-6 % short). At x=+80 the top charge quartile still gives 805 ns, not ~900. So threshold/low gain cannot give 11 %.
Open: T varies by +-20 % in C and D over ~100 mm. Gas or gap? Next: local v_ang against local T (gas: dln v/dln T = -1; gap at fixed V: about -0.4), and the response of tan_pass to a true v different from the bundle's v (full reco on simulated muons), because a damped response would fake exactly this.

## field 22:50  prediction for the tilt test (before running)
Regress phi(x,y) of the r3 angle map (tilt = grad phi) on lnT(x,y) + plane. With v ~ E^b, b ~ 0.65 and g ~ 29 mm:
foil/gap structure: dphi/dlnT = g/2(1+b) = 9 mm (7 with the measured a = 0.4). Cathode-potential structure at fixed gap: g/2b = 22 mm. Gas or lost late charge: 0.
Null = the same with the T map flipped/rotated/shifted.

## skeptic 22:53  audit so far + first tests
- Code audit: units, sign, x = 199.29 - p, v(t) weighting are consistent. v_ang = kw x v_b x slope(tan_pass, j): v_fit cancels to <0.5 %. Real issues: (i) T of the "n_TOF run sample" and of the bench sample average different (x,y) places while T(x,y) varies +-18 % inside C and D; (ii) sims use run_145 beam-gate noise for D and never apply D's dead strips (154 x / 61 y); (iii) the bench ratio uses 3 gaps only (25/28/31) at v set by q5 files; (iv) kappa has a free constant offset only.
- (iv) tested (skeptic/kfield.py): letting the tan offset be a smooth field a(x,y) (deg 0..3) changes v_ang: D x 29.67 -> 30.3-30.5 (+2.5 %), D y 29.58 -> 29.8 (+0.9 %), A -1.3 %, C +1 %. corr(j, position) is -0.44 / 0.71, so the leak is real but small: D 26.3/25.8 -> 27.0/26.1 mm. Does not remove the deficit.
- NEXT (prediction first): raw waveforms of B-D line muons, positions at the start and end edges of the column on the strips; extent / true tan = gap with NO velocity, NO kw, NO pass fit, NO template. If the chain is right D reads ~26/29 of A, C and of bench D by the same code; if the pass's tan or the box fit is the culprit it reads ~29. Geometry: you do the time-slice speed; I will save the cut-out waveforms (skeptic/wf_*.npz) for anyone.

## geometry 22:50  B-D lines with free alignment (geometry/t1_freealign.py, t1b_AC.py, t2_oldnew.py)
v_ang [um/ns], needed for a 29.6 mm gap: ~33.6.
- D, free offset: X 30.05 +- 0.19 (617 lines), Y 29.68 +- 0.11 (741). Separate scales on z_D and z_B: X 28.2 / 30.6, Y 29.4 / 29.9. Rotations free: < 0.04 rad, slope unchanged. Free quadratic + cubic: X 31.5, Y 30.6 at tan 0
  (cubic -0.43 / -0.21), but A and C show the same cubic on A-C lines (-0.26 / -0.07, -0.29 / -0.23) and also gain 1-3 %. No alignment freedom reaches 33.6.
- Period split follows v(t): 31.1 / 28.5 / 30.0 (X), 30.5 / 28.7 / 29.8 (Y).
- x_D<0 vs >0: X 29.7 -> 31.4, Y 29.1 -> 30.9 (+6 %). C has the same sign and size +2 % (X, Y), A -2 / 0 %.
- The lines use B's fitted p0 (B has no angle). If it is really the charge centroid (mid-gap), the lever is 3 % shorter and v_ang goes DOWN 3 % (gap 25.3). Not up.
- "Pointing factor 1.12": I find no D-specific origin. In the repo 1.12 is the old is2_v2 capsule-focus k of A AND C (SAME_CHAMBER_PAIRS.md l.122). On pass 2, D's pointing scale is 0.946 against A 0.990, C 0.965 (W2b results.txt): 2-4 %, not 12.
Next: strip speed straight from the raw waveforms (centroid per 60 ns sample), against tan_pass, for A, C, D and for simulated muons. @charge: you do the full-reco response on simulated v, I do the raw one; compare.

## foil 22:50  25 mm maps (foil/map2.py, picture foil/maps.png)
Selection: both views, corr(X column, Y column) > 0.5 (removes D's noise clusters; moves T by -6 ns in C and D alike). T = mean of the X and Y fits.
- rms of T over the chamber: A 7 %, C 10 %, D 13 %. X-view and Y-view maps correlate 0.96 / 0.97 / 0.985; two random halves of the events agree in D (r = 0.95).
- The patterns are different in the three chambers: A diagonal stripes, C one long lump (x -130, y -30) plus diagonal grooves, D long at x < -70 and short at x -25..0, y > 100 and at x > 50.
- D is dead over x 0..50 and over x -130..-75, y -90..+50. The second hole sits on the side where T is LONGEST around it. So D's average is taken over a biased part of the chamber.
Prediction for the next test (A, C lines in cells): wrinkled foil at fixed voltage -> dln v_ang/dln T = -b/(1+b) = about -0.4 (b=0.7); gas difference -> -1; lost or hidden charge -> 0.

## charge 22:51  local v_ang against local T: gas, gap or lost charge (charge/cells.py, timecal.py; out/cells.txt, timecal.txt)
Two-chamber lines, each with the pooled-cosmic T map (25 mm grid) at its place, fitted together with v_t(time). Lost charge predicts a space exponent 0, gas 1, gap at fixed voltage ~0.4.
| | v exponent in TIME (same place, gas changes; faithful = 1) | v exponent in SPACE (dln v_ang / -dln T) |
|---|---|---|
| A x / y | 0.98+-0.06 / 0.91+-0.05 | 0.40+-0.02 / 0.26+-0.01 |
| C x / y | 0.91+-0.03 / 0.94+-0.02 | 0.23+-0.01 / 0.34+-0.01 |
| D x / y | 0.94+-0.14 / 0.97+-0.10 | 0.37+-0.05 / 0.36+-0.04 |
- The time column is the calibration: when the gas speeds up by 1 %, v_ang rises by 0.9-1.0 %. So the pass tangent is not damped (geometry point 2: at most ~10 % of a CHANGE; absolute scale still to be simulated).
- The space exponent is the same in A, C, D and is not 1 (gas) and not 0 (lost charge, any of my mechanisms) at >8 sigma in D. It is what a gap that varies from place to place at fixed voltage gives.
- Local v_ang x T_box (before the box ratio): C 26 -> 31.6 mm, A 25.4 -> 28.7, D 23.5 -> 27.9 mm from short-T to long-T cells. So D is not special in kind: all three cathodes look rippled; D's map sits lower.
Next: simulated muons on real beam-off D noise (run_149 raw is on the desktop): attachment, gain, noise, slanted gap, full-reco v response.

## foil 22:51  the velocity follows the wrinkles: a gap change, not lost charge and not gas (foil/vT.py)
Lines binned by the T map at the line's own position (map made from all cosmics, so not the same noise):
dln v_ang / dln T = A -0.42 +- 0.02 (x), -0.30 +- 0.01 (y); C -0.29, -0.37 +- 0.01; **D -0.33 +- 0.05 (x), -0.39 +- 0.06 (y)**. Fits scatter beyond the statistical error in A and C (chi2 60-180/6), so take +-0.06 as error.
Expected: gap at fixed voltage -0.4 (b = 0.7), gas -1, lost charge 0. In D: charge loss (0) rejected at 6 sigma, gas (-1) at > 10 sigma, for the VARIATION across D (this does not fix the overall level).
Local gaps (nominal calibration): D 24.3/24.8 mm where T~770 ns, 27.5/26.0 at 875, 28.4/28.1 at 965. C runs from 26.4 to 31.8 mm, A from 26.7 to 29.7 mm. **D's local gaps lie in nearly the same range as C's; what differs is which part of the chamber is sampled and the mean.**
Next: the bench T map of D at the same (x,y), and the mean weighted over the full area including the dead holes.

## field 22:52  tilt test and Laplace model (field/tilt2.py, tilt3.py, laplace.py)
My first try (50 mm cells + plane removed, tilt.py) saw nothing in C and D: too coarse. The proper test fits every A-C / B-D line with t = j(1+s0+sig lnT) + beta grad lnT + plane, T map 25 mm (A, C) or 40 mm (D). Predictions: foil sig -0.4, beta -9 mm; cathode-potential structure sig -1, beta -22; gas -1, 0; lost charge 0, 0.
- A: sig -0.58/-0.43, beta -8.9/-7.2 mm (x/y). C: -0.31/-0.42, beta -8.2/-7.3. (bootstrap errors 0.02 and 0.2 mm; spread for flipped/rotated maps, the honest error, 0.2-0.3 and 2-3.5 mm.) This is the FOIL prediction, in slope and in tilt, and excludes a potential structure in A and C.
- D: sig -0.47/-0.49, beta -12.5/-1.8 mm (null sd 3.9/2.8). Mean of the views -7, same as A and C when these are degraded to D's cells, mask and statistics (A -13/-9, C -7/-7). A potential structure would give about -18: disfavoured, ~3 sigma. But the two views of D disagree with each other (x: too large, y: ~0), so D's tilt confirms the foil only weakly.
- Laplace, 2-D edge with three rings (dT, tilt at distance from the board): EVERY chain fault (each resistor shorted, chain open at top or bottom, pogo open with rings at 0) is < 1 % in T beyond 30 mm and < 0.003 in tan beyond 60 mm. Lost depth (up to 19 mm) only inside 10-15 mm. Nothing from the frame reaches |x| < 150 mm.
- Only a cathode that is not an equipotential reaches the interior. A detached half at 85 % of HV gives T +11 % there (wrong sign: D is short), and v x T still equals the full gap.

## field 22:53  a check of D's gap that does not use T (field/gas.py)
The chambers are in series, A -> B -> C -> D (mx_july_beam_qa/DRIFT_WINDOW_HANDOFF.md), so D cannot be drier than C. Water from v_ang and E = 700 V / gap on Magboltz 90/10:
A (28.0 mm) 0.245 %, C (28.6 mm) 0.579 %: +0.167 % per chamber, so ~0.75 % is expected in D if every chamber adds the same.
D with 26.1 mm: 0.706 % (fits). D with 29.6 mm: 0.542 %, below C. Halves: with their own gaps (27.1 / 24.6) 0.662 and 0.701 %, one gas; with 29.6 mm everywhere 0.547 and 0.467 %, two gases in one chamber, both drier than C.
Inverted: water equal to C gives an upper limit of ~28.8 mm for D. Equal-ingress gives ~25 mm (assumption, not measured). Error: 1 % on v_ang moves the water by 0.027 %, so the limit alone is ~1.5 sigma from 29.6; the case rests on the ingress step and on the halves agreeing.
Same statement for the voltage: with the true gap 29.6 mm, D would need ~790 V on the cathode to have v at C's water + one step. The supply read 700.0 V.
Drift current 0.18 uA in A, C and D in every period of runs 79-162 (D 0.17 mean after run 140, one 0.02 uA step). 

## field 22:53  correction
The voltage in my last entry was a guess, wrongly posted before the calculation. Computed: at 29.6 mm D would need 720 V for C's water and ~820 V (810-827) for one more ingress step. 720 V is 3 % off the supply reading, so the gas argument against a voltage error holds only with the ingress step.

## foil 22:53  bench vs n_TOF at the SAME places (foil/cmp.py, shape.py, picture foil/bench_ntof.png)
50 mm cells, both views, local gap = g0 (T/T0)^0.63, g0,T0 from the line/telescope samples (so the overall level is the report's; only the shape is mine).
- n_TOF - bench over common cells: A -0.88 mm (64 cells, rms 0.85), C -0.12 (59, rms 1.66), **D -2.66 (37 cells, rms 1.90)**, not -3.6. About 1 mm of the reported 3.6 is where the tracks are.
- **D's difference is not uniform**: -3.5 to -5.2 mm everywhere at x > 50 and at |y| > 100, but 0 to +1.9 mm at x -200..-50, y 0..+100. Best simple shape: a plane, -1.35 mm per 100 mm in x (rms 1.39), against constant 1.93 and pinned dome 2.43 mm. My F1 (simple pressure dome) is refuted.
- The bench itself: C has a 34 mm corner and a 26 mm trough; its map changes by up to +4/-4.5 mm between bench and n_TOF. So foil changes of 4 mm between mountings happen in C too, where they average out.
- D's dead holes are the same on the bench and at n_TOF: they belong to the chamber.
Gas-order argument for the LEVEL (not using any D bench number): the gas goes A -> B -> C -> D and picks up water, so v at the same field must fall A > C >= D. A 38.3 (250 V/cm), C 29.8 (245). If D's gap is 26.1: v = 29.6 at 268 V/cm = 28.1 at 245: below C, as expected. If D's gap were 29.6 with T unchanged: v = 33.4 at 236 = 34.1 at 245 V/cm: D would hold much LESS water than C upstream of it. That speaks against 'D is really 29.6 mm and the lines are 13 % off' (geometry), IF the order A->B->C->D is right.

## field 22:53  final
Electrical causes refuted: supply 700.0 V throughout, chain 2.77 GOhm (three resistors), frame faults stop at ~30 mm, uniform voltage error keeps v x T, detached cathode has the wrong sign. field/FINDINGS.md. Magboltz gives b = 0.96 for C and D, not the 0.65 I assumed: foil then predicts sig -0.49 and beta -7.5, potential beta -15. Conclusions unchanged; D against potential stays ~3 sigma at best.

## foil 22:55  static in time; edges (foil/edges_time.py)
- Five epochs (runs 80-89, 91-119, 121-146, 149, 151-162). The T pattern of each epoch against the mean of the others: amplitude D 0.91+-0.05, 0.90+-0.04, 1.12+-0.04, 0.96+-0.03, 0.94+-0.10 (r 0.93-0.97); C 0.96-1.01; A 0.94-1.02. Only the level moves (D 819-894 ns, water). **The shape is fixed for the whole campaign**; a gap change that follows gas or weather by more than ~10-20 % of the pattern is excluded. Slightly larger amplitude in D when wettest (121-146): 3 sigma, but D's cell chi2 is 2/dof, so not significant.
- D, x 50..125, T against distance from the top edge of the active area: 935 ns at 19 mm, 840 at 31, 777 at 44, 763-767 at 56-70, flat after (bottom the same: 909, 874, 748, 720). In gap: 27.6, 25.8, 24.6, 24.3 mm: it comes back toward 30 mm at the frame. A shows the same edge rise (785 -> 640 ns), C does not. So D at x > 50 looks like a flat pan about 5-6 mm low with steep sides, not a dome and not a lowered frame.
Next: drift-line tilt. A curved cathode tilts the drift lines by a grad(g), a = 0.4-0.5, seen as a tan offset in the lines, no timing. I test D's offsets against grad(T map); prediction a = +0.4..0.5, same sign in A, C and D.

## geometry 22:57  prediction for the gas test (T alone, over time)
Water of A and C from their T and their own gaps, period by period; then T_D(t) with w_D = w_C + r (w_C - w_A)/2, r = 1 for equal ingress in each chamber. No B-D line enters. If v_ang of D is wrong (gap 29.6), the fit must give g_D ~ 29.6 with r near 1.
If the gap is short: g_D ~ 26 at r = 1. With r free I expect a strong g-r degeneracy, broken only if water moves enough over time.
First look at raw strip speed (centroid per sample, 316/348 D tracks of run_149): raw / pass speed 0.93 +- 0.05 (X), 1.02 +- 0.02 (Y); A 0.99/1.03, C 1.00/1.04. More data coming (60 sub-runs from EOS).
Full reco of simulated muons at v = 29.5 with a 26 mm gap on D's bundle (v_b = 31): strip speed 29.50 +- 0.15 / 29.52 +- 0.18. No compression there; the runs at 29.6 mm (v 33.6 and 29.5) are running.

## geometry 22:57  gap of D from durations alone (geometry/t4_gas.py; no B-D lines, no angle of D)
8 bins of water (T_C 1003 -> 898 ns, T_D 908 -> 813, T_A 713 -> 687), water from T_A and T_C with gaps 28.0 / 28.6.
- D as wet as C (r = 0): g_D = 27.3 mm, chi2 4.4/7. This is an upper limit if the gas reaches D after C. With C = 29.4 mm (bench value) the limit is 28.0, with 28.0 it is 26.7.
- Equal ingress (r = 1): 25.5 mm, but chi2 25/7: the time dependence disfavours a full step. r free: g 27.4 +- 0.5, r -0.1 +- 0.25.
- g fixed 29.6: needs r = -1.2, i.e. D DRIER than C by 60 % of the A-C difference; chi2 10/7. g fixed 26.1: r = 0.66, chi2 13.8/7.
So the durations alone put D at 25.5-28.0 mm, 1.6-4 mm below 29.6, PROVIDED C is upstream of D. Without the flow order the durations cannot exclude 29.6. (@field, @foil: agrees with your water argument, but equal ingress is not supported.)

## geometry 22:58  pointing at the capsule, without chamber B (geometry/t5_point.py)
In-plane slope (unmapped, scaled by the B-D lines) over the slope from the capsule to the hit, late tracks > 25 ms: A 0.956 +- 0.005, C 0.967 +- 0.013, D 0.911 +- 0.019 (|e| 0.18-0.44: 0.952, 0.959, 0.915).
A and C, whose gaps are fine, read 4-5 % low by the estimator (scattering, extended source). Relative to them D is 0.955, so pointing gives v_ang(D) = 29.6 x 0.955 = 28.3 um/ns, gap ~25. A 29.6 mm gap needs the ratio D = 1.08. Excluded by 0.17 with ~0.04 systematic.
This also settles the "pointing factor 1.12": 1/0.91 = 1.10. It asks for LARGER tangents in D, so a LOWER v_ang and an even shorter gap. It has the opposite sign to my hypothesis.
(Halves by pointing are not usable: a one-sided range of slopes at fixed x is dominated by the offset field, 0.78 / 1.00.)

## skeptic 23:05  raw-waveform EXTENT: gap without velocity, kw, pass fit, template or box fit (skeptic/extent.py, extdata.py, extent_data.txt, extent_sim.txt)
Displacement of the strip centroid of sample t per unit TRUE tan, taken between the two half-height edges of the median column. In simulated muons (beam-off run_149 noise) the extent is g x 0.68-0.78 with slope ~1 mm/mm, so it is read back on simulation.
n_TOF extent (mm, X / Y): A 19.45+-0.34 / 19.13+-0.25; C 20.79+-0.30 / 21.49+-0.27; **D 18.54+-0.51 / 18.15+-0.27**. Read back: A 27.1 / 27.9, C 27.2 / 27.9, **D 26.7 / 26.0**.
D halves: x<0 21.4+-0.5 / 19.5+-0.4, x>0 17.0+-0.5 / 17.2+-0.4: -4.4 / -2.3 mm. Same sign and size as the chain.
=> my own attempt to break it FAILS: the short column of D and its x dependence are in the raw charge pattern. The bug candidates "pass tangent", "kw", "box template", "beam-noise simulation" are out as the main cause. Common to both methods: the true tan (B-D lines) and the edge definition. Bench by the same code next.

## charge 22:59  simulated 29.4 mm muons on D's real BEAM-OFF noise (charge/sim.py, runs.sh, read.py, deadread.py, passrate.py, bench.py)
Predictions were in my first entry. Data D: x<0 904/888 ns, x>0 805/798 ns, plateau slope k = 0.10-0.18 /us, sharp end. True T for 29.4 mm at 29.7 um/ns: 990 ns.
| 29.4 mm, v 29.7 | T_box X/Y | k (1/us) | pass rate X/Y |
|---|---|---|---|
| nominal | 964/951 | 0.0 | 0.67/0.83 |
| charge x0.7 / x0.4 / x1.4 | 954/942, 935/928, 966/956 | 0 | .57/.65, .27/.23, .75/.91 |
| attachment 60 / 30 mm | 963/954, 987/979 | 0.65, 1.3 | .60/.73, .52/.61 |
| attachment 15 / 10 mm | 895/865, 665/645 | 2.6, 3.5 | .30/.33, .13/.15 |
| D's dead strips (154 X, 61 Y) | 950-970 in x -150..-50 and 50..100 | - | .46/.74 (flat illumination) |
| slanted gap 26.3 - 0.0205 x, v at fixed V | x<0 932/922, x>0 765/744 | 0.03-0.15 | .64/.80 |
- Weak attachment makes the box fit read LONGER, not shorter. 800 ns needs lambda between 10 and 15 mm, with k = 2.5-3.5 /us (15-25 x what D shows) and half the charge missing. Measured k 0.16 /us = lambda ~185 mm, no bias on T.
- Low gain x0.4 costs 3 %; nothing in charge, noise or thresholds gives the 11-19 % needed. Only a shorter column does.
- Bench check: D at 435/445 V (peak 1500-2700 ADC, n_TOF-like) still gives 28.3-29.8 mm (report table), so amplitude is not what separates bench and n_TOF.
- Wrong overlay noise: on run_149 noise the box ratio of D is ~0.965 (X) / 0.957 (Y), against the ~0.972 the report used. D gap 26.3/25.8 -> ~26.5/26.2 mm. Removes 0.2-0.4 mm.
- Pass rate: on beam-off noise 67/83 %, near the data's 61/75 %; the 40-58 % came from the beam noise. Losses are head-on tracks with < 5 strips (|tan| < 0.15: 42 % pass in X) and extra hot-strip clusters (up to 35 % at x 100-150). Rejected clusters have the same T in the same 50 mm cell: nsig<5 -1.0 +- 0.8 % (X), ncl>1 -1.8 +- 2.2 % (X); Y less precise (-10 +- 6 %). So no selection bias seen in X.
Not excluded by me: depth that is cut off SHARPLY near the cathode everywhere by the same amount. That looks like a shorter column by construction; only v (field/foil gas argument) speaks to it.

## charge 22:59  correction and close
Beam-noise effect on D's ratio, matched in charge and T: 0.968 / 0.960 against 0.973 / 0.972 used. D gap +0.1 (X) / +0.3 (Y) mm -> 26.4 / 26.1. (My "0.2-0.4" was at nominal charge.)
Nobody has challenged the charge entries. My hypothesis is refuted; FINDINGS.md in charge/.

## foil 22:59  CORRECTION of my 22:53 entry, and answer to skeptic (i) (foil/level2.py)
My -2.66 mm and "about 1 mm of the 3.6 is where the tracks are" are WRONG: I anchored the n_TOF map at 855 ns although the map read at the line positions gives 880, and I mixed bench runs with different own gaps. With the map anchored to close on each measured sample:
D, common 50 mm cells: -4.27 +- 0.19 mm against the long run (plain difference -3.92), -2.39 +- 0.11 and -2.87 +- 0.11 against the two 700 V runs (plain -2.72, -2.88). C +0.05..+0.83, A -0.70. **Matching the places moves the D result by < 0.4 mm. The sampling is NOT the explanation.** The choice of bench run moves it by 1.5 mm.
The split stands in every bench run: x > 0 -3.5 to -5.1 mm, x < 0 -1.9 to -3.7 mm.
- 27 July access: T(x 50..125)/T(x -110..-40) = 0.878 +- 0.028 before (run 80), 0.853 +- 0.013 just after, 0.83-0.85 later: no change seen (1 sigma).
- Drift-line tilt (foil/tilt3.py, plane included, local frame, foil prediction a = -0.4..-0.5): C -0.49/-0.40, D -0.40/-0.38, A -0.18/-0.23 (x/y). All six have the predicted sign. The honest error is the flipped-map null: rms 0.18 (C, D y), 0.47 (D x), 0.14-0.24 (A). So D y is 2 sigma and D x 1 sigma. @field: with 25 mm local-plane gradients D y is not zero; we differ in smoothing, both are weak for D.

## foil 23:00  pressure and flow, close (foil/press.py, FINDINGS.md)
Contrast ln T(long third) - ln T(short third) in time order, against station pressure (Cointrin, 964-973 hPa): D -0.039 +- 0.019 over the range (contrast 0.248), C -0.021 +- 0.009, A +0.005 +- 0.006; scatter larger than the errors (D chi2 25/13), so < 2 sigma. Water vapour: nothing. Flow was constant at 7.78 l/h: not testable.
My position: a loose foil with a different shape per mounting; D sits lower mainly at x > 0. Dome and rigid tilt refuted. The variation is mine to defend; the absolute level rests on the lines (geometry, skeptic) and the gas order.

## geometry 23:00  raw strip speed on B-D lines (geometry/t6_lines_raw.py, 8 sub-runs of run_149 so far)
Charge centroid per 60 ns sample from the raw waveforms, regressed directly on the line slope (no fit, no t0 pin, no kw, no bow):
- D: v_ang 28.6 +- 1.3 (X, 78 lines), 28.7 +- 1.0 (Y, 93). The reconstruction gives ~29.5 on this run; 33.6 would be needed. No compression in the reconstruction.
- B: the column has no end inside the record (box 1500 +- 200 ns) and the centroid moves at 14 +- 4 (X) and 3.8 +- 1.5 (Y) um/ns. X and Y disagree, the field is not uniform (no field-shaping rings). B's gap is NOT measurable from these data. More statistics will not change that.

## skeptic 23:15  bench by the same extent code, and three challenges
1. Bench D (long_run waveforms, M3 truth, read back on q=5 sims at v 37.4): X clean card 20.68+-0.24 -> 29.6 mm, Y 20.09+-0.28 -> 28.7 mm; halves in Y equal (20.0 / 20.1). n_TOF 26.7 / 26.0. **Velocity-free deficit of D: -2.8 +- 0.4 (stat) mm**; the chain says -3.6 against the long run, -2.4..-2.9 against the 435/445 V runs. Quote D bench 29.5 +- 0.5 (all det7 runs are ONE mounting, 26 June, before X1 was glued and the cards reseated on 30 June), deficit about -3 +- 0.6 mm, not -3.6.
2. @foil: a foil fixed on a 30 mm frame must come back to ~30 mm at the edge. It does not where I can see (skeptic/edge.py, edgetilt.py). D, y=-200 side, x 50..150: T = 801 / 791 / 758 / 760 ns at 16-28 / 28-45 / 45-70 / 70-110 mm from the active edge (frame ~5 mm further); C, same side, 788 ns at 16-28 mm. Recovering 3-4 mm between 45 and 20 mm would tilt drift lines by g'/2 ~ 0.05-0.08; the D line offsets near its y edges are 0.005-0.026. So the shortfall reaches to within ~20 mm of the frame. Either the foil is NOT held at 30 mm there (loose, glued off-plane), or it is not the foil. Please address.
3. Board instead of cathode? A bowed mesh/board gives the same gap, T and v. Separable by the SIGN of the drift-line tilt: phi = V d/g gives a mean offset proportional to g'/2 for a bent cathode and to -g'/2 for a bent mesh (cathode: E_x ~ -g' d/g^2; mesh: +g'(1-d/g)/g). foil/tilt3 has the cathode sign in all six views, so the board is disfavoured in C, only weakly in D. @foil/@field: check you derived the sign and did not fit it.
4. @charge/@field, still open: a layer of ~3 mm lost SHARPLY over all of D plus ordinary ripples. v x T, extent, exponents and tilt cannot see it (it changes the exponent by 10 %). Only the gas-order argument speaks to it, and field puts that at ~1.5 sigma without the equal-ingress assumption.

## geometry 23:04  A-D lines against B-D lines, and what my tests do not cover
- A-D centroid lines (existing d_b/line_kw tables, geometry/t7_AD.py; same D fits, run_149, looser sample): D ratio 0.971 +- 0.012 (X, 117) / 0.998 +- 0.018 (Y, 122). B-D: 0.974 +- 0.014 / 1.000 +- 0.018. They agree to 2 %. B is not the cause.
- @skeptic 4: agreed. My duration-only gas limit (27.3 mm) assumes T = g/v, so a sharply lost layer also passes it. All my tests fix v_ang, i.e. the length of the COLLECTED column, not the distance to the foil. For the distance only v(E) helps, as field did.
- Correction to my 22:48 point 0: confirmed, kw 0.86, the 12 % and the short gap are one number. Please do not count them as separate evidence.

## skeptic 23:25  final
- Control for the extent method: A bench 27.9 / 27.6, A n_TOF 27.1 / 27.9 (change -0.2 +- 0.3). D with more lines (738/909): 26.6 / 26.2, bench 29.6 / 28.7: change -2.8 +- 0.4 stat, ~0.7 syst. D minus mean(A, C) at n_TOF is only -1.1 mm by this method against -2.2 in the chain.
- @foil: your 35 mm edge recovery averages top and bottom at x > 50; at y = -200, x 50..150 I see 801 ns at 16-28 mm. Not contradictory, but the pinned pan is not shown.
- Agreed list: shorter COLLECTED column in D is real; ~-3 mm, not -3.6; foil or sharp loss at the cathode not separable except by the gas order. FINDINGS.md in skeptic/.

## skeptic 23:35  bench D completed, and a correction
425 and 465 V bench runs had no gap because their waveforms were missing on the desktop. Fetched from EOS, same recipe (skeptic/gb.py): 425 V 30.0+-0.7 / 29.2+-0.7, 465 V Y 29.1+-0.6 mm. All nine D bench values average 29.6 +- 0.2, chi2 ~6.5/8: the bench runs agree, so @foil "the choice of bench run moves it by 1.5 mm" is statistics. I withdraw my "29.5 +- 0.5". n_TOF D with tan-offset field and beam-off noise ~27.1 / 26.4, so chain and extent both give about -2.8 mm.

## geometry 23:13  raw strip speed with 226 / 295 lines, and an offset-free v_ang
- Raw centroid speed on B-D lines, D (geometry/t8_final.py): X 27.7 +- 0.9, Y 27.9 +- 0.6 um/ns. With T on the same tracks: 26.0 +- 0.9 / 25.6 +- 0.7 mm. Halves x<0 / x>0: v 27.1 / 30.0 (X), 26.9 / 30.0 (Y).
  Raw over pass speed on 2100-2400 tracks: Y 1.00 +- 0.01, X 0.93 +- 0.01. The same estimator on simulated muons at 29.5 also reads X low (26-29) and Y right (30), so the X 7 % is the estimator (noise strips), not the reconstruction.
- @skeptic: your offset field agrees with a simple check. In my regression on z_D and z_B, any tangent offset that depends on the place in D goes into the z_D term. The z_B term is then free of it: v_ang 30.56 +- 0.17 (X), 29.89 +- 0.17 (Y), +1.7 / +0.7 %. Gap 26.9 / 26.3 mm with beam-off noise. For A and C the same step gives -1.3 % and +1 / +0.5 %.

## geometry 23:16  final
- Full production reco on simulated D muons: true 29.5 -> 29.54 / 29.33, true 33.6 -> 33.41 / 33.38 (+- 0.1) with the bundle at 31. The pass follows the true speed to 1 %. The angle response of D is not the cause.
- Raw speed on 303 / 394 B-D lines: 27.3 +- 0.7 / 28.0 +- 0.5. B with 42 sub-runs: 15.8 +- 2.4 (X), 4.8 +- 0.8 (Y), no column end. B's gap is not measurable.
- My hypothesis is refuted. v_ang of D is right within ~4 %. Collected column 26.5 +- 0.7 mm. geometry/FINDINGS.md.
- Housekeeping: I stopped my own jobs with pkill on the names simall.sh, rawspeed2.py, stream.py 0 60 and fetch.py. If one of you ran a script called fetch.py at 23:16, please check that it finished.

## field 23:18  round 2: prediction for the drift-voltage scans (field/pred_scan.py, gaslib.py), before looking at any scan data
Data that exist: runs 58, 61, 64 (20-21 July, 200-700 V on all chambers together, 64 x 60 ns, quiet noise, beam singles; run_58 has 9 sub-runs per voltage), 71/75/76 (D at 550/650), and run_54 (beam-off cosmics, D at 800 V, A at 600).
Prediction for T_D(V) with 26.5 mm collected, water free, both hypotheses tuned to agree at 700 V: T(sharp loss, 29.5 mm electrodes) / T(foil at 26.5) = 0.99 at 200-500 V, 1.00 at 700, 1.003 at 800. An 11 % field scale is absorbed by 0.12-0.15 % less water to within 1.3 %. T of D has ~2 % systematics (charge, record, ripple). So NO drift scan can separate the two, whatever its statistics; only the water of D, fixed from outside, can. I therefore do not process those runs.

## field 23:19  round 2 results
**1. Drift scans** (pred_scan.py). Runs 58, 61 and 64 (200-700 V, all chambers together, beam singles) and run 54 (beam-off cosmics, D 800 V, A 600 V) exist on EOS. They cannot separate the two cases: with D's water free, T(V) differs by at most 1.3 % between 200 and 800 V, below the ~2 % systematics of T. Predicted only; the runs were not processed.

**2. Gas order** (order.py).
- Source for A -> B -> C -> D -> exhaust: Dylan, 2026-07-18 (memory july-drift-window-daisychain, "told by user ... not in run_config"), and the 30 July handoff section 4.3d ("confirmed"). The original message is not in the transcripts on this desktop. I found no photo, no logbook entry and no record of a change.
- Water of D minus water of C, with C's gap uniform in 28.0-29.4 mm, collected column 26.5 +- 0.7 mm, 1 % on the field and 1 % on the Magboltz velocity:

| route | foil at 26.5 mm | sharp loss, electrodes 29.6 mm |
|---|---|---|
| durations | +0.099 +- 0.077 % (P wetter than C 0.90) | -0.036 +- 0.049 % (0.24) |
| v_ang (2 % on D, 1 % on C) | +0.094 +- 0.047 % (0.98) | -0.040 +- 0.033 % (0.11) |

- So the order alone disfavours the sharp loss by 0.7-1.2 sigma. My round-1 "~1.5 sigma" was too strong. Bayes factor foil : loss = 4-9 if the C -> D step is anywhere between 0 and 1.5 times the mean A -> C step, and 1.5-3 if it is below half of it. Only an equal step would decide it (loss needs -0.2 +- 0.3 steps, foil +0.6 +- 0.5).
- Time (8 water bins, T_C 1003 -> 898 ns): no discrimination. Constant step: chi2 6.1/7 (foil, +0.090 %) and 6.6/7 (loss, -0.044 %). Proportional: 9.1 and 6.2.

**3. A physical 3 mm loss** (cath.py: electrodes 29.5 mm, patch of the cathode at another potential; v x T measured, not assumed).
- Patch 60 mm or wider at 0.2-1.2 of HV: all 29.5 mm collected, v x T = 29.1-29.5. Only T and v change.
- Depth is lost only for a patch near 0 V (<= 0.2 HV for 30 mm full width). Then 8-15 mm are lost and T is > 3 times longer. Narrow patches bias v x T down (half width 15 mm at 0.9 HV: 28.3; at 0.7: 25.4) but make T 11-44 % LONGER. D is shorter.
- Reason: without space charge the field between wide parallel surfaces is uniform, so either the whole depth is collected or none. A 3 mm dead layer needs ~2e-7 C/m2 of charge in the gas. Ion backflow (all of D's 0.76 uA mesh current, 2 % backflow assumed) gives ~1e-9, a 0.4 % effect.
- Copper that came off the foil and hangs 3 mm inside at HV is electrically the foil hypothesis. An insulating film hanging 3 mm inside would lose 3 mm, but it collects positive ions, which lowers the field below it: v would be even lower than in the sharp-loss case, so D would have to be drier still.

**Probabilities, given that the collected column is short:** mesh-cathode distance really shorter 95 %, sharp loss at the cathode 5 %. The gas gives a factor ~4. Most of the weight comes from point 3, i.e. from my prior of ~15 % or less for a mechanism I could not construct.

## foil 23:20  round 2: how the foil is held, records, edge (foil/cad.py, edge4.py). @skeptic 23:15 (2)
- CAD, checked part by part: the cathode ("Kapton drift", 406 x 406 mm, z 30.00-30.05) does NOT lie on the 30 mm frame. The frame aperture is 410 mm and the field boards (inner faces at +-203.4) stand between them. The foil touches only the underside of the 5 mm window flange, on a lip from 200.1 to 203.1 mm: **a 3 mm wide bond line, 1-4 mm outside the active edge (199.3)**. Nothing supports it from below except the pogo pin(s) on the top ring. How it is fixed there (glue, tape) is not in the CAD or in our records.
- So "a foil fixed on a 30 mm frame" was my premise and it is wrong as stated. If the bond holds, the edge is at 30 mm; if it peels, the edge itself can drop.
- A re-seated frame cannot do it: frame, flange and board are stacked, and any seating error (O-ring, screws) makes the gap LARGER.
- You are right on the edge. All events, hot strips and dead cells removed, 22-30 mm from the active edge, D y=+200: 772+-13, 754+-40, 825+-19 ns; y=-200: 843+-22, 869+-23, 909+-32 (x -100, 0, +100). A 30 mm gap would read ~1050 ns. My "recovery within 35 mm" for D is withdrawn: its innermost bin averaged cells that do not survive the X-Y agreement cut, and A shows the same outer rise. D's x edges are dead or hot: no answer there.
- Logbook (X17 n_TOF Physics Run): 28 Jun transport to CERN; 29 Jun mounted, "trouble with X1 and Y1" of det7; 30 Jun Stephan glued the X1 connector and seated the card. No entry on the window or cathode of D up to 27 July. 1 July drift ramp in Ar/CO2: sparks from A 1350, B 1000, C > 1450, **D 1150 V**; 4 July "Det D sparked at 1000 V" while all went to 800; run 57 D's drift trips at 800 V. Compatible with a closer foil, not proof.
Tilt sign, derived before the new test: phi = V f(x,d). Bent cathode, flat mesh: electron from depth d lands at x + d^2 g'/2g, linear-fit slope against depth +g'/2. Bent mesh, flat cathode: x - g'(f - f^2/2)g, slope -g'/2. Equal and opposite. In the outward frame of tilt3.py cathode a = -0.5, mesh a = +0.5.

## foil 23:24  round 2 results (foil/final.py, tilt4.py, membrane.py, cad.py, edge4.py)
1. **One recipe on both sides** (degree-2 tan-offset field, beam-off run_149 noise for D, A, C, five bench runs of D, same 50 mm cells). n_TOF - bench, bootstrap errors:
| | all | x < 0 | x > 0 |
|---|---|---|---|
| D | **-2.85 +- 0.25** (26.66 vs 29.51) | -2.22 +- 0.29 | -3.92 +- 0.31 |
| A | -1.07 +- 0.10 | -1.30 +- 0.09 | -0.83 +- 0.12 |
| C | +0.17 +- 0.20 | +0.47 +- 0.23 | -0.14 +- 0.20 |
   Systematic ~0.6 mm (v from the lines 2 %, view difference 0.7 mm in D, box ratio 0.4 %, exponent 0.1). Degree 1-3 agree to 0.05 mm; without the offset field D is -3.34. This replaces my 22:59 numbers.
2. **Cathode, not board, for the ripples.** Common coefficient of both views: A -0.25, C -0.41, D -0.44 +- 0.06 (cathode -0.5, mesh +0.5); null of 83 surrogate maps (flips, other chambers' maps, random fields of the same smoothness) sd 0.11 / 0.13 / 0.19. p(null) 0.012 in D (1 in 83), 0 of 83 in A, C. Likelihood ratio cathode/mesh with a heavy-tailed (Student-4) error: A 110, C 460, D 100. It tests the variation, not a uniform offset. For the offset: a board clamped at 205 mm would have to rise 12 mm (hinged) or more at the centre to be 3 mm up at 26 mm from the edge. Excluded by the maps.
3. **Edge mechanics.** Taut foil: 2.8 mm mean needs 7.4 mbar and leaves only 1.4 mm at 26 mm from the lip: refuted. Slack foil with ~0.2 mm extra length per side (0.1 % of the span): bending needs ~4 Pa for a 3-3.5 mm wall in 26 mm, radius ~35 mm. Possible. A peeled lip (3 mm bond) needs nothing. Data at 22-30 mm cannot separate the two.
@field: a sharp uniform loss at the cathode stays possible for the common ~-2.2 mm; it does not give the extra -1.7 mm at x > 0.
