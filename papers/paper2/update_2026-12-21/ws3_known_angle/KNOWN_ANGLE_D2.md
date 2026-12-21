# The known-angle test (decision D2)

Dylan, this page explains the test from the start, gives its result in each possible convention, and ends with a
recommendation. No paper has been changed. Numbers: `results.json`; scripts: `t_estimators.py`, `t_toy.py`,
`ratio_conventions.py` (all in this folder).

## 1. What the test is

In the SPS beam, chamber E sat on a rotating stage. With the stage turned by 25.4°, every beam particle crosses the
chamber at that angle in the Y view. The tangent of this angle is 0.475. We reconstruct the angle of each track with the
waveform fit and compare the median with 0.475. This is the only test of the angle scale that does not use the M3
reference tracker. Paper II reports it as 0.98 ± 0.03 of the stage tangent (§7.1). Paper I (§4 and App. A3) and
Paper III (§5) quote this number.

## 2. How the angle is computed

The waveform fit gives w, the rate at which the charge moves across the strips during the drift. The tangent is w
divided by the drift velocity v. In the beam, the drift velocity is the drift gap divided by the duration T of the charge
column. Therefore the tangent is w × T / gap.

On the bench, the angle has one more factor. Each chamber has a scale factor k_w, fitted so that the angles agree with
M3. For chamber E in the Y view, k_w is 0.961. This factor was measured against a velocity built on a 30.48 mm gap. In
the beam, the velocity was built on a 28.8 mm gap, and the bench k_w was still applied. So the published 0.98 mixes two
gaps. Chamber E's gap, measured from the extent of inclined tracks, is 28.6 ± 0.5 mm.

## 3. The two consistent conventions

There are two ways to do the test consistently. They answer different questions.

- **(a) The bench calibration carried over.** This asks whether the angle scale fitted on the bench still holds at 25°.
  We compare the beam reading of w × T / gap with the bench reading of the same quantity. The gap cancels in the ratio,
  and so does k_w. What remains is the ratio of the two column durations, beam over bench. Therefore the two durations
  must be measured in the same way.
- **(b) No bench factor.** This asks whether the bare model reads the right angle with the measured gap. The tangent is
  w × T / 28.6 mm, with no input from M3. On the bench, this same quantity reads 1.03 ± 0.02, not 1. This means that
  (b) is not expected to give exactly 1 in the beam either.

## 4. Do the beam and bench durations measure the same thing?

The beam duration comes from a box fitted to the summed signal of all strips, with a charge that may fall along the
column (`vbox.py`). The bench duration comes from a different fit, which assumes a uniform charge (`x_width`, 932 ns
for chamber E). We applied each estimator to the other's data. We rebuilt the three run 63 rows locally for this, so all
five CF4 settings are covered.

The first result is that the production beam duration agrees with the bench estimator applied to the same beam rows.
The ratio is 0.995, with an rms of 0.017 over the five settings. Therefore the audit's argument holds as bookkeeping.
With the bench estimator on both sides, convention (a) gives 0.93.

The second result is less comfortable. In the beam, the column loses most of its charge along the drift (attachment).
The box fit finds that the charge at the end of the column is a quarter to a half of the charge at its start
(26 to 48 % in the X view of the five CF4 settings). On the bench, the same fit finds no loss (the end charge is 0.95
to 1.2 times the start charge). In a simulation with chamber
E's pulse shape (`t_toy.py`), the estimators that assume a uniform charge read 1 to 8 % short when 40 to 70 % of the
charge is lost. The box with a falling charge reads 0.5 to 4 % long. In the data, the estimators agree within about
±3 % on the bench (900 to 955 ns). In the beam, the box estimators read 6 to 11 % longer than the uniform ones. Therefore the beam duration, and
every version of the ratio, carries an uncertainty of about ±5 % from the choice of estimator alone. The published
± 0.03 does not contain it. (The ± 0.03 is also the rms over the 13 settings, not an uncertainty.)

## 5. The numbers

The 13 settings split into two groups. Five are in Ar/CF4/iC4H10 88/10/2. Eight are run 60, taken while the gas was
being changed from the CO2 mixture to CF4. Each entry is the mean with its total uncertainty: the error of the mean, the
gap term (1.7 %) and, where stated, the estimator range.

| convention | CF4 (5) | run 60 (8) |
|---|---|---|
| (c) as published (28.8 mm, bench k_w) | 1.001 ± 0.005 (rms 0.011) | 0.968 ± 0.012 (rms 0.033) |
| (c) with the 28.6 mm gap | 1.008 ± 0.018 | 0.975 ± 0.021 |
| (b) no bench factor, 28.6 mm, production duration | 0.968 ± 0.018 | 0.937 ± 0.020 |
| (b) range over four duration estimators | 0.96 to 1.07 → 1.02 ± 0.06 | 0.93 to 1.04 → 0.99 ± 0.06 |
| (a) bench scale, bench estimator on both sides | 0.932 ± 0.021 | 0.902 ± 0.028 |
| (a) range over four duration estimators | 0.91 to 1.03 → **0.97 ± 0.06** | 0.88 to 0.99 → **0.94 ± 0.06** |

For run 60 there is no local copy of the events, so its rows take the CF4 estimator factors. The run 60 rows read 3 %
below the CF4 rows in every convention.

> **PLACEHOLDER (WS4): the CF4 rows refitted with the Magboltz D_p.** The coordinator will send these numbers. A change
> of D_p moves w, so it multiplies every CF4 entry above by the same factor. On the CO2 rows the same change moved w by
> 0.65 to 1.6 %.

## 6. What each choice means for the three papers

- **Keep (c).** The papers keep 0.98 ± 0.03. We do not recommend this. The number mixes two gaps, its ± is an rms,
  and the estimator uncertainty is missing.
- **Choose (a).** Paper II §7.1 states the test as a check of the bench calibration: 0.97 ± 0.06 in CF4, limited by the
  column duration in the beam. The question in Paper II §4 (does k_w transfer?) gets the answer "yes, within about
  6 %". Paper I §4 and App. A3 replace "the angle scale therefore remains correct" with "the angle scale at 25.4° agrees
  with the bench calibration within about 6 %". Paper III §5 cites Paper II for the same number. Its slope ratios
  (1.08 to 1.13) compare two fits on the same planes, so they do not change.
- **Choose (b).** Paper II quotes a reference-free number, 0.97 with the production duration (0.96 to 1.07 over the
  estimators), and says that the bench reads 1.03 on the same quantity. Paper I's sentence about the angle scale then
  has no direct support, because Paper I uses the bench calibration. It would still need (a).

## 7. Recommendation

We recommend convention (a), quoted as 0.97 ± 0.06 in CF4 and 0.94 ± 0.06 during the gas change, with one sentence
saying that the column duration in the beam limits the test to about 6 %. Convention (a) tests exactly what Papers I
and III use the result for, which is the bench-calibrated angle at a larger angle. In convention (a), the gap and k_w
cancel, so the result does not depend on the 28.6 mm or the 30.48 mm. The CF4 number should lead, because the gas is
known. The run 60 number can follow as a consistency check.

## 8. What this does not settle

- We have no measurement that fixes which duration estimator is right in the beam. The simulation only shows the
  direction of each bias.
- The run 60 rows were not refitted with the bench estimator. They take the CF4 correction factors.
- The convention (a) assumes that chamber E's gap was the same on the bench and in the beam. The two geometric
  measurements agree within 0.5 mm, and this 1.7 % is in the uncertainty.
- The beam angle used here is the median over each setting. The test says nothing about the resolution.
