# Charge lost along the drift at SPS: the fixed fit of Paper I Figure 13 (2026-12-17)

## Why this folder exists

Paper I v5 Figure 13 (`fig:attach_charge`) shows the drift column of a head-on track. It is flat on the bench and falls
with drift time in the beam. The first version of the figure (`rerun/paper1_spsfigs/attach_charge.py`) overlaid a gas
model that fitted the data very closely. Dylan worried that it looked overfitted. A review (a Fable 5.2 advisor, this
session) confirmed that it was largely an in-sample fit:

- The four-parameter shaper was fitted on the three run71 RAW fields, the drawn stack included. At 27.9 mm it sat on
  its order bound and went negative before the pulse.
- The 27.9 mm gap was chosen by χ² on the same stacks. The geometric gap is 28.6 ± 0.5 mm (`rerun/det4_gap`).
- The Ar/CO₂ panel used a zero-suppression correction borrowed from run71, and its group χ²/ndf was about 10.
- O₂ was quoted to three digits with no error, although the absolute ppm scale rests on Magboltz's three-body
  attachment, uncertain by a factor of a few.

This folder keeps the look of the figure and fixes the fit underneath it. It also holds the model-free measurement of
the loss that defends the figure in the technical report (`app:attachmentfit`).

## The fixed fit (`attach_charge.py` → figure `attachment_charge_tmpl`)

- **Electronics:** the impulse template measured on the bench (`cloud_basics/results/template_det3_x.json`), with no
  fitted shaper.
- **Gap:** the geometric 28.6 mm. The run71 fields are then 245 / 157 / 96 V/cm.
- **Panel (b), Ar/CF₄ run71 at 245 V/cm:** the water is set by the length of the drawn column. The O₂ is fitted to the
  157 and 96 V/cm columns (X and Y), which are not drawn. On the drawn points only the time offset and amplitude are free.
- **Panel (c), Ar/CO₂ run55 at 245 V/cm, X view:** built the same way (O₂ from 210 / 175 / 140 V/cm). No borrowed
  zero-suppression correction.
- **Panel (a):** the same model with the bench gas, chamber A's gap (28.19 mm) and no O₂.
- **Dashed "same water, no O₂":** drawn at the solid curve's time offset.

| drawn stack | water (%) | O₂ (ppm) | rms with O₂ | rms no O₂ |
|---|---|---|---|---|
| (b) CF₄ 245 V/cm X | 1.58 ± 0.01 | 230 ± 15 | 3.0 % | 8.3 % |
| CF₄ 245 V/cm Y (not drawn) | same | same | 3.7 % | 8.2 % |
| (c) CO₂ 245 V/cm X | 1.70 ± 0.03 | 463 ± 10 | 3.6 % | 26.9 % |
| CO₂ Y, own composition (not drawn) | 1.86 ± 0.07 | 228 ± 15 | 3.7 % | 21.2 % |
| (a) bench A 248 V/cm | 0.97 | 0 | 2.5 % | |

- rms is in % of the plateau. Neighbouring points are 0.89 correlated, so χ²/n is not a goodness of fit.
- The errors are jackknife only. The CF₄ O₂ per field is 172 / 213 / 258 ppm. The text quotes 210 ± 50 ppm.
- The gap arm (28.1 / 29.1 mm, `results/gap_arms/`) moves the CF₄ water to 1.65 / 1.52 % and leaves O₂ at 227 / 229 ppm.

## The model-free loss rate (`s02_slope.py`, `s07_rates.py`, `attach_rate.py` → figure `attachment_rate`)

The loss rate r is the slope of a straight line through ln(strip sum) inside the column. The window is frozen at
[start + 350 ns, end − 300 ns], or [start + 350 ns, 3700 ns] when the column leaves the record. The quoted rate is the
mean of the X and Y views, with a jackknife error over 20 time-ordered blocks.

- **run71 RAW:** 0.26 ± 0.03, 0.23 ± 0.03, 0.28 ± 0.03 µs⁻¹ at 245 / 157 / 96 V/cm. One rate, 0.25 ± 0.02 µs⁻¹,
  fits all three (χ² 1.3/2) while the drift velocity changes by a factor of 2.8. A loss per unit length is excluded
  (χ² 40/2).
- **X against Y:** they agree at each field.
- **Undershoot:** the signal 360–900 ns after the column end is (0.5 ± 1.2) % of the plateau. An electronics droop of
  this rate would leave −41 %.
- **Bench (`s04_bench.py`, `s05_bench_slope.py`):** chamber A at five fields and chamber E (6-24 long run) together give
  −0.05 ± 0.07 µs⁻¹, below 0.07 at 95 % CL.
- **Estimator closure (`s08_closure.py`):** the template alone gives a flat column a slope of +0.01 to +0.04 µs⁻¹. After
  this correction the attachment rate is 0.23 ± 0.03 µs⁻¹, a lifetime of 4.4 ± 0.6 µs.
- **Out of sample (`s06_oos.py`):** fitting one field and predicting the others gives 3.6–7.9 % rms, against 14–19 %
  with no O₂.

## Appendix A3 (`s13_groups.py`, `attach_groups_fig.py` → figure `attachment_tmpl`)

Every gas-fit group of `rerun/sps_gasfit` was refitted with the same fixed model. The water is 1.6–1.9 %. The O₂ is
160–230 ppm in Ar/CF₄. In Ar/CO₂ it is 220–450 ppm, and that range is the difference between the X and Y views.

## Limitations

- **Ar/CO₂ X and Y disagree.** The X loss rate is 1.3–2.2 times the Y rate in all seven zero-suppressed CO₂ columns
  (`s09_zs.py`). Zero suppression alone does not explain it, because the zero-suppressed CF₄ run agrees between views.
  There is no RAW Ar/CO₂ run. No new data can be taken.
- **Panel (b) falls slightly faster than the data after ~1 µs.** The 245 V/cm column alone prefers 174 ppm. Magboltz
  predicts a 20 % fall of the rate from 245 to 96 V/cm, which the data do not show.
- **The loss-rate windows were chosen after looking at the data.** They are now frozen.
- **Saturated tracks are cut** (6–8 %; keeping them halves the rate). A lower amplitude cut was not tried.
- **The template is the r06 chamber A X template**, not a pass-1 one.
- **The bench limit is ±0.07 µs⁻¹**, limited by the short bench records (32 samples). The 177 V/cm bench column was tried
  in panel (a) and dropped: 60 tracks, and its end is outside the record.
- **The absolute O₂ scale** is that of Magboltz and is uncertain by a factor of a few. The attaching molecule is not
  identified. Oxygen is the plausible one.

## Data

Scripts read `$PAPER1_ATTACH_DATA`, default `$WORK_DATA/paper1_attach`:
- `stacks/`: copies of EOS `/eos/user/d/dneff/x17rerun/sps_gasfit/stacks/` (`gas_stacks.py`).
- `bench/`: the S4 head-on caches of chamber A's 6-27 drift scan and chamber E's 6-24 long run (`rerun/calib/s4`, rr1
  decode), their box fits (`fit_v2/`), and `bench_stacks.npz` (`s04_bench.py`).

## Files

- Figures in `figures/`, copied to `papers/paper1_v2/figures/` by `papers/make_figures.py paper1_v2` (manifest
  `papers/paper1_v2/figures.toml`): `attachment_charge_tmpl`, `attachment_tmpl`, `attachment_rate`.
- Numbers in `figures/fit_summary.json` and `results/`.
- `s11_explore.py` and `s12_co2.py` are the explorations behind the choices for panels (b) and (c).
