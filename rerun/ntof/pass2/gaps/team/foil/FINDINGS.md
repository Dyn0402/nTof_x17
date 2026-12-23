# foil, round 2 (supersedes the numbers, the edge claim and the tilt significance of round 1 below)

**Final n_TOF - bench, one recipe** (final.py: tan-offset field of degree 2 and beam-off noise on both sides, same 50 mm cells; bootstrap errors, systematic ~0.6 mm)
| mm | all | x < 0 | x > 0 | cells |
|---|---|---|---|---|
| D | -2.85 +- 0.25 (26.66 vs 29.51) | -2.22 +- 0.29 | -3.92 +- 0.31 | 35 |
| A | -1.07 +- 0.10 | -1.30 +- 0.09 | -0.83 +- 0.12 | 63 |
| C | +0.17 +- 0.20 | +0.47 +- 0.23 | -0.14 +- 0.20 | 59 |

**How the foil is held** (cad.py). Not on the 30 mm frame. The 406 mm foil touches only the underside of the window flange, on a 3 mm lip at 200.1-203.1 mm, 1-4 mm outside the active edge. The fixing method (glue, tape) is not recorded.
**Edge** (edge4.py). D reads 754-825 ns (y = +200) and 843-909 ns (y = -200) at 22-30 mm from the active edge; 30 mm would be ~1050 ns. So D is still ~3-4 mm short there, in the statistics we have (71-301 events per bin). The recovery claimed in round 1 is withdrawn. No information at D's x edges (dead or hot), nor closer than 22 mm.
**Mechanics** (membrane.py, estimates). Taut foil refuted (7.4 mbar, and too little deficit near the edge). Slack foil with 0.1 % extra length possible at ~4 Pa. Lip bond peeled: possible.
**Cathode or board** (tilt4.py). Coefficient D -0.44 +- 0.06 (null sd 0.19), C -0.41 (0.13), A -0.25 (0.11); cathode -0.5, mesh +0.5. LR (Student-4) D 100, C 460, A 110. The LR depends on the assumed error shape. It concerns the ripples only.
**Re-seating**. A mis-seated frame or flange can only enlarge the gap. Logbook 28 June - 27 July: transport 28 June, mounting 29-30 June, X1 connector glued 30 June. No entry on D's window or cathode. D's drift sparked at 1150 V on 1 July (A 1350, C > 1450, B 1000).
**Not decided**: slack foil against peeled lip; foil against a sharp uniform loss at the cathode for the ~2.2 mm common to both halves.
**Confidence**: collected column shorter by 2.3-3.5 mm 85 %; ripples and x dependence from the cathode foil 90 %; the whole deficit from the foil 75 %.

---

# foil: does D's cathode really sit closer to the mesh? Most likely yes, as a changed shape of a loose foil, not as a pressure dome or a lowered frame.

**Established**
- T(x,y) has large 2-D structure in all three chambers (rms A 7 %, C 10 %, D 13 %). The X and Y views give the same map (r 0.96-0.985); random halves of the D events agree (r 0.95). map2.py, maps.png
- In space ln v_ang falls with ln T: D -0.33 +- 0.05 (X), -0.39 +- 0.06 (Y); A, C -0.29 to -0.42. Foil at fixed voltage -0.4 to -0.5, gas -1, lost charge 0. vT.py (charge/ found the same independently)
- Local gaps in D: 24.3-24.8 mm in the short-T third of the lines, 28.1-28.4 mm in the long third. C spans 26.2-31.9 mm, so D is not special in kind.
- n_TOF - bench at the same 50 mm cells, map anchored to close on each sample: D -4.27 +- 0.19 mm against the bench long run, -2.39 +- 0.11 and -2.87 +- 0.11 against the two 700 V runs; C +0.05 to +0.83; A -0.70. Errors are bootstrap only. level2.py
- D's deficit is -3.5 to -5.1 mm at x > 0 and -1.9 to -3.7 mm at x < 0, in every bench run.
- The shape is static. Pattern amplitude in five epochs 0.90-1.12 of the mean, r 0.93-0.97; no change across the 27 July access (1 sigma; run 80 has only 773 events). edges_time.py, level.py

**Refuted**
- Pressure dome pinned at the frame (fits worse than a constant), and a uniform or tilted rigid cathode alone (plane leaves 1.4 mm rms). shape.py
- Steps at connector or board boundaries: none seen; the structure is diagonal and the same in both views.
- The map as an artefact of statistics or of noise clusters. Hot-strip cells do give fake T (300 or 1500 ns); the 652 ns quoted at x = +160 is one of them and must not be used.
- Sampling as the explanation: matching places moves D by < 0.4 mm. (My earlier board entry of -2.66 mm said otherwise. It was wrong and is corrected on the board.)

**Weak or undecided**
- Station pressure: D's long/short contrast changes by -0.039 +- 0.019 over 964-973 hPa (contrast 0.248), C -0.021 +- 0.009, A +0.005 +- 0.006. The scatter is larger than the errors (chi2 25/13 in D), so this is < 2 sigma. The gas flow was constant (7.78 l/h) in all cosmics, so it cannot be tested. press.py
- Edges at x > 50: T rises from ~765 to ~920 ns within ~35 mm of the top and bottom edges. That fits a flat pan pinned at the frame, but A shows the same rise and partial columns or the edge field could contribute (~75 events per bin).
- Drift-line tilt: all six coefficients have the predicted sign (D -0.40, -0.38; predicted -0.4 to -0.5), but flipped maps give an rms of 0.47 and 0.18. 1-2 sigma. tilt3.py
- The absolute level. Everything above tests the VARIATION. The level rests on the B-D lines (geometry/, skeptic/) and on the gas order A -> B -> C -> D.
- Which mechanism moved the foil (slack, creases, re-seating). We have no record of the foil itself or of the window-gap pressure.
- D is dead at x 0..50 and x -130..-75, y -90..+50 (bench too), so its area mean is not measured there.
- D on beam: no column data were extracted and the 2.8 MHz ringing prevents it. Not used.

**Confidence**: the x dependence is a real variation of the gap 90 %; the mean of D is really lower than on the bench 80 %, by 2.5-4 mm.
**Would change my mind**: a space exponent near 0 or -1, a shape that differs between views, or a D-specific error of ~10 % on the true tangent.
