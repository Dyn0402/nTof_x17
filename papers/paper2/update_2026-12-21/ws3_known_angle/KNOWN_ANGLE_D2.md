# The known-angle test (decision D2)

Dylan, this page explains the test, gives its result in each convention and ends with a recommendation. No paper has
been changed. Numbers: `results.json` (the bench-D_p values are under `bench_Dp`). Scripts: `t_estimators.py`,
`t_toy.py`, `ratio_conventions.py`, all in this folder.

## 1. What the test is

In the SPS beam, chamber E sat on a stage turned by 25.4°. Every beam particle therefore crosses the Y view at a known
angle, with a tangent of 0.475. We reconstruct the angle of each track with the waveform fit and compare the median with
0.475. This is the only test of the angle scale that does not use the M3 reference tracker. Paper II reports 0.98 ± 0.03
of the stage tangent (§7.1). Papers I (§4, App. A3) and III (§5) quote it.

## 2. Why there is a choice

The fit gives w, the rate at which the charge moves across the strips. The tangent is w divided by the drift velocity.
In the beam, the drift velocity is the gap divided by the duration T of the charge column, so the tangent is w × T / gap.
On the bench, the angle has one more factor, k_w, fitted so that the angles agree with M3 (0.961 for chamber E in Y).
This k_w was measured against a velocity built on a 30.48 mm gap. In the beam the velocity was built on 28.8 mm, and the
bench k_w was still applied. Therefore the published 0.98 mixes two gaps. Chamber E's geometric gap is 28.6 ± 0.5 mm.

There are two consistent conventions, and they answer different questions.
- **(a) The bench calibration carried over.** This asks whether the angle scale fitted on the bench still holds at 25°.
  We divide the beam reading of w × T / gap by the bench reading of the same quantity. The gap and k_w cancel. What
  remains is the ratio of the two column durations, so both durations must be measured in the same way.
- **(b) No bench factor.** This asks whether the bare model reads the right angle with the geometric gap, w × T / 28.6 mm.
  On the bench this quantity reads 1.03 ± 0.02, so it is not expected to read exactly 1 in the beam either.

## 3. Do the beam and bench durations measure the same thing?

The beam duration comes from a box fitted to the summed signal of the strips, with a charge that may fall along the
column (`vbox.py`). The bench duration comes from a fit that assumes a uniform charge (`x_width`, 932 ns). We applied each
estimator to the other's data, on all five CF4 settings.

The production beam duration agrees with the bench estimator applied to the same beam events: the ratio is 0.995 (rms
0.017). Therefore the audit's argument holds. With the bench estimator on both sides, convention (a) reads 0.94.

However, the beam column loses most of its charge along the drift. The box fit finds that the charge at the end of the
column is 26 to 48 % of the charge at its start. On the bench it finds no loss. In a simulation with chamber E's pulse
shape (`t_toy.py`), the uniform-charge estimators read 1 to 8 % short when 40 to 70 % of the charge is lost, and the box
with a falling charge reads 0.5 to 4 % long. In the data, the estimators agree within about ±3 % on the bench, but in
the beam the box estimators read 6 to 11 % longer than the uniform ones. Therefore every version of the ratio carries
about ±5 % from the choice of estimator. The published ± 0.03 does not contain it, and it is an rms over the 13
settings, not an uncertainty.

## 4. The numbers

Five settings are in Ar/CF4/iC4H10 88/10/2. Eight are run 60, taken while the gas was changed from the CO2 mixture to
CF4. WS4 refitted all 13 with the Magboltz diffusion constant of their gas (D_p = 0.0054 to 0.0058, against the bench
0.020; `../ws4_cf4_dp/README.md`). This increases the slope by 0.54 % (CF4) and 0.72 % (run 60), and it moves every
convention by the same factor. The table gives the values at the Magboltz D_p. Each entry is the mean with its total
uncertainty (error of the mean, gap 1.7 %, and where stated the estimator range).

| convention | CF4 (5) | run 60 (8) |
|---|---|---|
| (c) as published (28.8 mm, bench k_w) | 1.006 ± 0.005 (rms 0.011) | 0.976 ± 0.013 (rms 0.036) |
| (c) with the 28.6 mm gap | 1.013 ± 0.018 | 0.982 ± 0.021 |
| (b) no bench factor, production duration | 0.974 ± 0.018 | 0.944 ± 0.021 |
| (b) range over four duration estimators | 0.97 to 1.08 → 1.02 ± 0.06 | 0.94 to 1.05 → 0.99 ± 0.06 |
| (a) bench scale, bench estimator on both sides | 0.937 ± 0.021 | 0.908 ± 0.028 |
| (a) range over four duration estimators | 0.92 to 1.03 → **0.98 ± 0.06** | 0.89 to 1.00 → **0.95 ± 0.06** |

With the bench D_p every entry is 0.5 % (CF4) or 0.7 % (run 60) lower; for example (c) read 1.001 and 0.968. The run 60
rows read 3 % below the CF4 rows in every convention. They take the CF4 estimator factors, since we did not rebuild them.

## 5. What each choice means for the three papers

- **Keep (c).** We do not recommend it. It mixes two gaps, its ± is an rms, and the estimator uncertainty is missing.
- **Choose (a).** Paper II §7.1 states the test as a check of the bench calibration, 0.98 ± 0.06 in CF4, limited by the
  column duration in the beam. The question in Paper II §4 (does k_w transfer?) gets the answer "yes, within about 6 %".
  Paper I §4 and App. A3 replace "the angle scale therefore remains correct" with "agrees with the bench calibration
  within about 6 % at 25.4°". Paper III §5 cites Paper II for it. Its slope ratios compare two fits on the same planes,
  so they do not change.
- **Choose (b).** Paper II quotes a reference-free 0.97 (0.97 to 1.08 over the estimators) next to the bench's 1.03.
  Paper I's sentence about the angle scale would still need (a), because Paper I uses the bench calibration.

## 6. Recommendation

We recommend convention (a) at the Magboltz D_p, quoted as 0.98 ± 0.06 in CF4 and 0.95 ± 0.06 during the gas change,
with one sentence saying that the column duration in the beam limits the test to about 6 %. The central value is close
to the published one, but the uncertainty is twice as large and the number now has one meaning. Convention (a) tests
what Papers I and III use the result for, and it depends on neither gap. The CF4 number should lead, because its gas is
known.

## 7. What this does not settle

We have no measurement that says which duration estimator is right in the beam; the simulation gives only the direction
of each bias. Convention (a) assumes the gap was the same on the bench and in the beam (the two geometric measurements
agree within 0.5 mm, which is in the uncertainty).
