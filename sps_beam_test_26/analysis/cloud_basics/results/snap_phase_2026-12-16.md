# Snap test at 0.78 mm: amplitudes and phases (2026-12-16)

Scripts: `snap_test.py` (data, `results/snap_test.json`) and `snap_toy.py` (sensitivity, `results/snap_toy.json`).
Inputs: the five bench big caches (`/media/dylan/data/x17/cosmic_bench/Analysis/.../wft/plane_ratio/big_cache_3000.pkl`,
3000 reference events each), head-on tracks |tan| < 0.05. Full discussion: `../FINDINGS.md` §44.

## The question

The resistive strips are 486 µm wide on the 780 µm pad pitch, with the gaps over the pad centres. If charge that lands on
a resistive strip spreads over the strip's width ("snapping"), X charge centroids pile up on the strip centres. The
readout's own non-linearity (DNL) piles them up on the readout strip centres. Both have the 0.78 mm period. We therefore
look at the phase of the 0.78 mm harmonic.

## Geometry and phase convention

- X strip n joins the X pads of pad column n, and Y strip m joins the Y pads of pad row m (checkerboard of 0.68 mm pads on
  0.78 mm). In the cache, the position of strip n is exactly 0.78 n mm in both views. So x = 0.78 n is the centre of both
  readout strip n and pad column n.
- With the gaps over the pad centres, the resistive-strip centres lie on the boundaries between pad columns, at
  x = 0.78 n + 0.39 mm. The resistive strips run along y, so they act on the X coordinate only. Y is a pure-DNL reference.
- We define θ = 2π x / 0.78 mm and Z1 = mean exp(iθ). Phase 0° is a pile-up on the pad centres (DNL). Phase 180° is a
  pile-up on the nominal resistive-strip centres (snapping). The second harmonic Z2 (0.39 mm) has phase 0° for both, so it
  cannot separate them.
- The centroid is taken over a window of 3, 5 or 7 strips around the peak strip. The original test used 5 strips.

## Table: first harmonic Z1 (0.78 mm) and second harmonic Z2 (0.39 mm)

Amplitude ± bootstrap error @ phase ± error (degrees). "noise" is the mean amplitude expected from random phases,
0.886/√n. The 7-strip window is the closest to the true charge centroid.

| chamber | view | n | noise | Z1, 3 strips | Z1, 5 strips (original) | Z1, 7 strips | Z2, 7 strips |
|---|---|---|---|---|---|---|---|
| A (det3) | X | 709 | 0.033 | 0.384 ± 0.019 @ −18 ± 4 | 0.082 ± 0.026 @ −24 ± 20 | 0.026 ± 0.021 @ −15 ± 64 | 0.018 ± 0.020 @ −136 ± 75 |
| A (det3) | Y | 932 | 0.029 | 0.757 ± 0.010 @ 0 ± 1 | 0.202 ± 0.022 @ +1 ± 7 | 0.037 ± 0.020 @ 0 ± 44 | 0.042 ± 0.021 @ −74 ± 39 |
| B (det2) | X | 485 | 0.040 | 0.413 ± 0.026 @ −4 ± 4 | 0.058 ± 0.029 @ +5 ± 41 | 0.074 ± 0.032 @ +15 ± 28 | 0.034 ± 0.027 @ +37 ± 60 |
| B (det2) | Y | 663 | 0.034 | 0.801 ± 0.010 @ 0 ± 2 | 0.208 ± 0.026 @ −9 ± 8 | 0.028 ± 0.022 @ −61 ± 63 | 0.046 ± 0.024 @ +86 ± 44 |
| C (det6) | X | 588 | 0.037 | 0.248 ± 0.026 @ +5 ± 6 | 0.028 ± 0.022 @ +66 ± 66 | 0.019 ± 0.021 @ +28 ± 81 | 0.054 ± 0.029 @ +39 ± 37 |
| C (det6) | Y | 714 | 0.033 | 0.632 ± 0.015 @ +2 ± 2 | 0.051 ± 0.025 @ +178 ± 39 | 0.066 ± 0.025 @ −58 ± 25 | 0.038 ± 0.024 @ +9 ± 56 |
| D (det7) | X | 358 | 0.047 | 0.433 ± 0.032 @ −6 ± 5 | 0.055 ± 0.033 @ −2 ± 46 | 0.056 ± 0.033 @ −4 ± 43 | 0.078 ± 0.032 @ +41 ± 35 |
| D (det7) | Y | 485 | 0.040 | 0.789 ± 0.017 @ −1 ± 2 | 0.216 ± 0.031 @ −7 ± 9 | 0.049 ± 0.028 @ −79 ± 47 | 0.034 ± 0.026 @ −126 ± 62 |
| E (det4) | X | 652 | 0.035 | 0.335 ± 0.023 @ −1 ± 5 | 0.087 ± 0.027 @ +42 ± 19 | 0.091 ± 0.028 @ +49 ± 20 | 0.056 ± 0.026 @ −171 ± 37 |
| E (det4) | Y | 900 | 0.030 | 0.652 ± 0.014 @ +1 ± 2 | 0.116 ± 0.022 @ +6 ± 12 | 0.045 ± 0.021 @ +7 ± 36 | 0.061 ± 0.023 @ +78 ± 24 |

The 5-strip Rayleigh powers of the original test are reproduced (X 1.6 / 4.8 / 4.9 / 0.4 / 1.1, Y 28.8 / 38.0 / 12.1 /
1.8 / 22.6 for B / A / E / C / D).

## What the table shows

1. **The 0.78 mm power of the original test is mostly the window.** A centroid over a fixed window around the peak strip
   is pulled toward the peak strip, and the pull grows when the cloud is wide compared with the window. In Y the first
   harmonic falls from 0.63–0.80 (3 strips) to 0.05–0.22 (5 strips) to 0.03–0.07 (7 strips), always near 0°. Y's
   5-strip power is larger than X's because Y's profile is wider (RC spread along y): the peak strip holds 0.29–0.33 of
   the 5-strip charge in Y and 0.42–0.49 in X. Therefore the weaker X power at 5 strips does not mean that something in X
   cancels the DNL.
2. **No chamber shows a pile-up on the nominal strip centres.** With 7 strips, the projection of Z1 on 0° is positive on
   all five chambers. The combined X value is +0.044 ± 0.013 (Y: +0.030 ± 0.012). A pile-up at 180° would make it
   negative.
3. **With the registration map** of `rerun/paper1_gap/xasym_registration` (the strip offset varies over each board; over
   the bench area the map phase covers 16–165° on A, −92–206° on B and −9–248° on E), we fit
   z = D + P exp(−iφ) + Q sin φ. P is a pile-up on the mapped strip centres. With 7 strips, P = +0.050 ± 0.040 (A),
   −0.004 ± 0.045 (B), +0.021 ± 0.036 (E), and +0.025 ± 0.023 combined. This is consistent with zero.
4. **The DNL peak moves toward the mapped strip.** With 3 strips, the peak moves by +44 ± 24 µm (A), +22 ± 17 µm (B) and
   +66 ± 24 µm (E) per unit sin φ toward the mapped strip, +39 ± 12 µm combined. This is the X ±1 asymmetry seen through
   the centroid: a 3-strip centroid moves by 0.78 mm × a1 / 2, which is 40–100 µm for the fitted |B| of 0.1–0.27. It is
   not independent of the registration fit, because the map was fitted to the asymmetry of the same boards and sessions.
   The maps of C and D are not constrained (the registration study says so), so we do not use them.
5. **Bins.** In four bins along x and four along y, no bin of X shows a component at 180° beyond 2σ (bin errors
   0.05–0.075).

## Sensitivity: how large would snapping be?

`snap_toy.py` builds head-on clouds (30 mm gap, transverse diffusion D, a discrete ±1 sharing c1 = 0.3), applies
snapping with probability g, and uses the same estimator. D = 0.20 mm/√cm matches det3's X profile and its 5- and
7-strip harmonics. The table gives the projection of the 7-strip Z1 on 0° (statistical error 0.005).

| cloud | no snapping | g = 0.5 | g = 1 | g = 1, gap charge also moved |
|---|---|---|---|---|
| D = 0.15 (narrower) | +0.061 | +0.020 | −0.033 | −0.067 |
| D = 0.20 (det3-like) | +0.017 | +0.003 | −0.006 | −0.013 |
| D = 0.25 (wider) | +0.001 | +0.013 | +0.003 | −0.004 |

For a det3-like cloud, full snapping changes the 7-strip projection by 0.023–0.030. This is the same size as the error of
one chamber (0.026–0.038) and as the combined error on P (0.023). The reason is that the cloud is wide compared with the
pitch. Both the DNL and the snapping shift of the centroid are averages over the cloud, and both are suppressed by roughly
exp(−2π²σ²/p²). In addition, the no-snapping value itself changes from +0.061 to +0.001 between D = 0.15 and 0.25, which
is more than the effect of full snapping. A wide cloud without any sharing kernel (D = 0.30) even gives a 5-strip DNL at
180° (−0.018). The data show the same thing: C's Y view, which has no resistive-strip registration, has its 5-strip term
at 178° ± 39°. Therefore a phase near 180° is not by itself a sign of snapping.

## A sharper version: the narrowest third, with the registration map

Narrow clouds carry more of the pitch structure. We therefore repeat the registration-map fit on the third of events with
the largest peak-strip fraction. This cut favours clouds centred on a readout strip, so on its own it creates a term at
0°. That term goes into D, which is fixed to the pad grid. P is measured against the strip offset, which varies over the
board independently of the pad grid, so the cut does not bias P. In the data (7 strips), P = −0.073 ± 0.093 (A),
−0.027 ± 0.096 (B), +0.064 ± 0.071 (E), and +0.003 ± 0.049 combined.

`snap_toy.py map` calibrates this test. The toy draws the strip offset at random per event, as over a board whose
registration drifts, and fits the same regression. For a det3-like cloud with a 20 % strip gain spread (the measured ±1
neighbour ratios of det3 vary by about that much), the narrow third gives:

| snapping | P, all events | P, narrowest third |
|---|---|---|
| none | +0.003 | +0.006 |
| full, charge on the strips only (62 % of the area) | +0.021 | +0.067 |
| full, gap charge also moved to the nearest strip | +0.025 | +0.167 |

Without the gain spread the narrowest third gives +0.076 and +0.260. The toy's D for the narrowest third (+0.24 to +0.45)
is larger than the data's (+0.15 to +0.33), so the toy may overstate the sensitivity somewhat.

## Verdict

**Snapping is not seen, and only its strongest form is disfavoured.**

- No chamber shows a pile-up of X centroids on the resistive-strip centres, at the nominal phase (projection on 0°:
  +0.044 ± 0.013) or with the registration map (P = +0.025 ± 0.023 on all events, +0.003 ± 0.049 on the narrowest third).
- On all events the test has no power: full snapping would give P ≈ +0.015 to +0.027, which the data cannot tell from zero.
- On the narrowest third, full snapping that also moves the charge landing in the gaps would give P ≈ +0.17 (20 % gain
  spread). The data give +0.003 ± 0.049, so this form is disfavoured at about 3σ. Full snapping of the charge that lands
  on the strips only would give P ≈ +0.07, which the data do not exclude (1.3σ).
- This rests on the registration map of A, B and E being right. If the strips sit everywhere with their gaps over the pad
  centres (the microscope reading), the nominal-phase projection applies instead, and there the test has no power.
- The earlier reading "snapping below ~10 %" (FINDINGS §23) has no support from the original test and is withdrawn.
- The resistive strips do leave an imprint on X, but in the shape of the cloud and not as a pile-up of centroids: the ±1
  asymmetry and the sharing follow the registration (`rerun/paper1_gap/xasym_registration`), and the centroid moves toward
  the mapped strip by about 40 µm per unit sin φ.

## Limits

- The caches hold 3000 events per chamber (358–932 head-on). The full bench runs hold more, so the statistical error could
  be reduced by building larger caches from the existing data. The interpretation would still depend on the toy (cloud
  width, gain spread), which we cannot pin better than shown.
- The time-integrated charge is used. A snap of the prompt charge alone, followed by RC spreading, is not tested separately.
- The toy has no time dependence, no X/Y checkerboard and no ±1 asymmetry.
- The registration map is a plane per board fitted to the asymmetry. A strip offset that varies on a shorter scale would
  wash out P. The maps of C and D are not constrained, so C and D enter only the nominal-phase test.
