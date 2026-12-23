# charge: is D's late charge lost or hidden? No.

**Established**
- D's column ends sharply. Plateau slope k = 0.10-0.18 /us (lambda ~185 mm), as in C. The wide end at x = -110..-60 is a mixture: y quartiles there have T = 864, 1150, 1044, 860 ns, each with a sharp end. (shape_x.py, dep.py)
- The start t0 is fixed (-5 to -30 ns); the end moves with position.
- T depends weakly on charge, peak and |tan| (mostly <= 5 % between quartiles in one x bin). At x = +80 the highest-charge quartile reads 805 ns, not 950.
- v_ang is faithful to changes: at a fixed place it follows v_t(time) with exponent 0.91-0.98 (A, C +-0.02-0.06; D +-0.10-0.14). In space dln v_ang / -dln T is 0.37 +- 0.05 (D x), 0.36 +- 0.04 (D y), 0.23-0.40 in A and C. Lost charge predicts 0, gas 1, a gap change at fixed voltage ~0.4-0.5. (timecal.py, cells.py)
- Simulated 29.4 mm muons on real beam-off D noise read 28.4-30.5 mm for charge x0.4-1.4 or attachment >= 30 mm. D's 800 ns needs lambda 10-15 mm, k = 2.5-3.5 /us and half the charge missing. (sim.py, read.py)
- A gap of 26.3 - 0.0205 x mm (faster v where shorter) gives 932/922 and 765/744 ns; data 904/888 and 805/798. The sign and the sharp edges are reproduced; the slope was set by hand and is somewhat too steep. Not a fit.
- D's dead strips move T by <= 1.5 % outside the dead region.
- gap_closure.py used beam triggers (ringing) for D. With beam-off noise the pass rate is 67/83 % (data 61/75 %), and the gap moves by +0.1/+0.3 mm to about 26.4/26.1.
- Low pass rate: near-head-on tracks with < 5 strips, plus extra hot-strip clusters. In X, rejected and accepted clusters have the same T in the same cell (-1.0 +- 0.8 %, -1.8 +- 2.2 %). In Y the ncl>1 class is -10 +- 6 %: not settled.

**Refuted as the cause**: attachment, low gain, threshold, noise, dead strips, record end (D ends 740-1120 ns of 1200), selection in X.

**Not decided**
- A sharp loss of the last ~3 mm by the same amount everywhere would look like a shorter gap here. The space exponent only tests the part that varies across D.
- Template: only the X template was used, for simulation and fit alike, so a wrong D template was not tested directly. It would act equally at all x, so it cannot give the x dependence.
- Common-mode subtraction and saturation were not varied. Common mode is applied in the simulation; saturated clusters are < 0.02 % of the data.
- The full reconstruction of simulated muons was not completed here (stopped; too slow). geometry/ ran it.

**Confidence**: late charge loss is not the cause of the x dependence, 97 %; not the cause of the overall 3 mm, 90 %.
**Would change my mind**: k > 1 /us in small cells, or a space exponent consistent with 0.
