# WS4. The known-angle rows refitted with the Magboltz D_p (decision D4)

Paper II update, 2026-12-21. Brief: `papers/paper2/PLAN_2026-12-21.md` § WS4. Audit item: `papers/paper2/AUDIT_2026-12-21.md` D4.

## The answer

We refitted the 13 known-angle settings of chamber E with the Magboltz diffusion constant of their gas. Before, they
were fitted with chamber E's bench value. The Magboltz value is D_p = 0.0054 to 0.0058 mm/√ns. The bench value is
0.020 mm/√ns, so it is about 3.5 times too large for the beam gas.

The fitted slope of the inclined view (Y) increases by 0.65 % on average over the 13 settings. Per setting the change
is between −0.2 % and +1.5 %. The known-angle ratio therefore moves from 0.981 ± 0.030 to **0.987 ± 0.031** (mean and
rms over the 13 settings, in the current convention). This shift is small relative to the spread between the settings,
and it is much smaller than the open question of the convention (D2, WS3).

| group | settings | ratio, bench D_p (0.020) | ratio, Magboltz D_p | slope change of the Y view |
|---|---|---|---|---|
| pure Ar/CF₄/iC₄H₁₀ 88/10/2 (run 62 d600, d700; run 63 d575, d625, d675) | 5 | 1.001 ± 0.010 | **1.006 ± 0.010** | +0.54 % (+0.41 to +0.73 %) |
| run 60, during the change from the CO₂ mixture (ov01, ov07–09, ov11–14) | 8 | 0.968 ± 0.031 | **0.976 ± 0.034** | +0.72 % (−0.17 to +1.47 %) |
| all 13 | 13 | 0.981 ± 0.030 | **0.987 ± 0.031** | +0.65 % (−0.17 to +1.47 %) |

The ± is the rms over the settings, as in `known_angle.json`. The error of the mean is 0.005 (pure CF₄), 0.013 (run 60)
and 0.009 (all 13).

"Current convention" means the one of `rerun/paper1_spsfigs/tan_known.py`. The tan is the fitted slope w divided by
chamber E's bench k_w (Y: 0.961) and by the column velocity v_col = 28.8 mm / T, where T is the box-fit duration of the
charge column. The ratio is |tan| divided by tan 25.4°. The diffusion constant changes only w. The column duration T is
measured on the data and does not depend on the fit, so every convention moves by the same factor. In the convention
without k_w (convention (b) of the audit, here still on the 28.8 mm gap) the 13 settings move from 0.943 to 0.949.

## What we did

**1. How the CO₂ rows were done (2026-11-20).** The CO₂ rows were refitted with `papers/paper2/hits_daq/sps_dp_scan.py`
(commit `b7ddb2a0`) on the window pickles of `sps_extract.py`. That script refits 200 planes per view with the pass fitter
(`wft.reco.fit_plane`) at a list of D_p values. Everything else is kept as in the pass. The Magboltz D_p comes from
`sps_resim.gas_dp` (commit `932ad7fb`): D_p = D_T √v, with D_T from Magboltz at the gas-fit composition and v the
row's own drift velocity (median |w| / tan 25.4°). The slope move was quoted as the ratio of the median |w| at the gas
value to that at 0.020. The result was +1.6 % at d550 (191 V/cm, v = 7.5 µm/ns) and +0.65 % at d700.

**2. The Magboltz D_p of the 13 settings** (`gas_dp_cf4.py` → `results/gas_dp.json`). We use the same recipe as for
the CO₂ rows. The grids are those of `cloud_basics/results/air_merged`. We checked that all 990 `beam` files are
Ar/CF₄/iC₄H₁₀ 88/10/2 and all 432 `co2` files are Ar/CO₂/iC₄H₁₀ 93/5/2 (water and air replace argon). None of them is
the old 95/3/2 grid. The water and air content come from the SPS gas fit (`rerun/sps_gasfit/results/verdict.json`):
group `cf4_run62_ladder` for run 62 and `cf4_run63_ladder` for run 63. The field is the registry value (HV / 28.8 mm).

Run 60 needs one more step, because its gas is a mixture of the two mixtures and no Magboltz grid exists for that. We
take D_T as a linear combination of the CO₂ value (gas-fit group `co2_run59`) and the CF₄ value (group
`cf4_run62_ladder`). The weight is the fraction of the CF₄ mixture in the chamber, from the flush model measured on
run 60 itself (switch at 20:45, transport lag 1.72 h, τ = 3.49 h; `GAS_FLUSH_TIMELINE.md` §4a). This fraction is 0 for
ov01 (still inside the transport lag) and rises from 0.56 (ov07) to 0.82 (ov14). The two end members differ by only
0.0003 to 0.0004 in D_p. As shown below, this difference moves the slope by less than 0.05 %.

| setting | E [V/cm] | v (w / tan) [µm/ns] | D_T [µm/√cm] | D_p [mm/√ns] |
|---|---|---|---|---|
| run 62 d600 / d700 | 208.5 / 243.2 | 11.1 / 13.2 | 168 / 158 | 0.0056 / 0.0058 |
| run 63 d575 / d625 / d675 | 199.8 / 217.1 / 234.5 | 10.7 / 11.8 / 12.9 | 171 / 166 / 161 | 0.0056 / 0.0057 / 0.0058 |
| run 60 ov01 … ov14 | 243.2 | 10.1 … 12.6 | 169 … 160 | 0.0054 … 0.0057 |

**3. The size of the job, and where it ran.** The CF₄ and run-60 rows had no window pickles, so the planes had to be
rebuilt first. This is not a re-reconstruction of the rows. A refit of a few hundred planes per row was enough, so the
job ran locally on the desktop and needed no condor. `fetch_inputs.py` copies the pass tables, the bundle, the column
durations and the FEU 03 files of the 11 sub-runs that hold the plateaus (about 13 GB) from EOS, with adler32
checksums. `cf4_dp_refit.py` then rebuilds each row exactly as `sps_extract.py` and `sps_reco.py` do (3000 events per
plateau, the hot-channel probe, the H4 channel layer, the row's v and K, no bench bow, v map or w0). It refits the first
300 planes per view that pass the pass's own cuts (`<view>_ok`, `<view>_quality_ok`, and t_wall ≥ 91170 s on ov07),
at D_p = 0.020 and at the row's Magboltz value. `run_all.sh` runs the 13 rows. It took about 50 minutes on 14
processes.

Two checks hold on every row:
- At D_p = 0.020 the refit reproduces the pass. On 10 of the 13 rows the fitted w is identical to the pass table on
  every plane. On the other three rows it agrees to better than 6·10⁻⁶ relative, except one plane of run63 d625
  (1·10⁻³). These differences are at the level expected between machines (CLAUDE.md: compare with a tolerance).
- No fit failed: 0 of 19,200 fits (planes × D_p values).

**4. How the shift is computed** (`summarize.py` → `results/results.json`). The slope factor s is the median of the
signed w at the Magboltz D_p divided by the median at 0.020, over the same planes. We use signed medians because the pass's
known-angle tan is the median of the signed tan, and about 8 % of the inclined planes fit with the opposite sign. The
statistical error of s is a bootstrap over the planes (0.2 to 0.4 %). The new ratio is the pass ratio (all 2,500 planes)
times s. Two other estimators give the size of the method error. The ratio of the median |w| gives +0.82 % on average,
and the median of the per-plane ratio gives +0.38 %. So the slope change is +0.65 ± 0.2 % whichever estimator we use.

## Per setting

All values are in `results/results.json` (`rows`), old and new, with their sources. It holds the median w of both views,
k_w, v_fit, T_box of both views and v_col, tan with k_w and without k_w, the ratio, the slope factor and its error, and
the χ² comparison. WS3 can redo its conversions from these numbers. The new w, tan and ratio are the old ones times s.

| setting | E [V/cm] | D_p new | median w_Y, old → new [µm/ns] | T_box X / Y [ns] | v_col [µm/ns] | tan_Y (with k_w), old → new | ratio, old → new | slope change [%] | planes preferring the new D_p, X / Y |
|---|---|---|---|---|---|---|---|---|---|
| run62 d600 | 208.5 | 0.0056 | 5.228 → 5.250 | 2560 / 2440 | 11.52 | 0.4723 → 0.4743 | 0.995 → 0.999 | +0.41 ± 0.24 | 70 / 91 % |
| run62 d700 | 243.2 | 0.0058 | 6.250 → 6.296 | 2140 / 2040 | 13.78 | 0.4720 → 0.4755 | 0.994 → 1.001 | +0.73 ± 0.28 | 70 / 89 % |
| run63 d575 | 199.8 | 0.0056 | 5.047 → 5.072 | 2680 / 2590 | 10.93 | 0.4805 → 0.4829 | 1.012 → 1.017 | +0.50 ± 0.27 | 71 / 81 % |
| run63 d625 | 217.1 | 0.0057 | 5.566 → 5.594 | 2400 / 2270 | 12.33 | 0.4697 → 0.4720 | 0.989 → 0.994 | +0.50 ± 0.26 | 68 / 86 % |
| run63 d675 | 234.5 | 0.0058 | 6.072 → 6.105 | 2250 / 2140 | 13.12 | 0.4816 → 0.4842 | 1.014 → 1.020 | +0.55 ± 0.29 | 74 / 85 % |
| run60 ov01 | 243.2 | 0.0054 | 4.742 → 4.811 | 2900 / 2880 | 9.97 | 0.4950 → 0.5023 | 1.042 → 1.058 | +1.47 ± 0.38 | 81 / 75 % |
| run60 ov07 | 243.2 | 0.0055 | 5.366 → 5.400 | 2400 / 2230 | 12.44 | 0.4489 → 0.4517 | 0.945 → 0.951 | +0.64 ± 0.24 | 79 / 82 % |
| run60 ov08 | 243.2 | 0.0055 | 5.402 → 5.421 | 2440 / 2250 | 12.28 | 0.4578 → 0.4594 | 0.964 → 0.968 | +0.35 ± 0.19 | 76 / 81 % |
| run60 ov09 | 243.2 | 0.0055 | 5.438 → 5.429 | 2430 / 2310 | 12.15 | 0.4658 → 0.4650 | 0.981 → 0.979 | −0.17 ± 0.39 | 73 / 80 % |
| run60 ov11 | 243.2 | 0.0056 | 5.655 → 5.690 | 2250 / 2080 | 13.30 | 0.4425 → 0.4453 | 0.932 → 0.938 | +0.63 ± 0.25 | 71 / 80 % |
| run60 ov12 | 243.2 | 0.0056 | 5.754 → 5.801 | 2260 / 2130 | 13.12 | 0.4564 → 0.4602 | 0.961 → 0.969 | +0.82 ± 0.23 | 71 / 81 % |
| run60 ov13 | 243.2 | 0.0057 | 5.841 → 5.903 | 2210 / 2120 | 13.30 | 0.4571 → 0.4619 | 0.963 → 0.973 | +1.06 ± 0.42 | 72 / 76 % |
| run60 ov14 | 243.2 | 0.0057 | 5.927 → 5.984 | 2200 / 2050 | 13.55 | 0.4553 → 0.4596 | 0.959 → 0.968 | +0.96 ± 0.36 | 71 / 76 % |

The median w here is the |median| of the signed w of the whole pass row (2,500 planes). v_fit is 33.0 µm/ns on run 60
and the registry v on the CF₄ rows. It does not enter the ratio. v_col = 28.8 mm / mean(T_box X, T_box Y), on the
registry's 28.8 mm gap. The gap error and the choice of gap (28.6 ± 0.5 mm) are WS3's.

## What else we see

**The slope hardly depends on D_p near the gas value.** On two settings we refitted at five values of D_p
(`slope_vs_Dp` in `results.json`). The slope changes by less than 0.2 % between D_p = 0.0045 and 0.010. It changes by
0.3 to 0.5 % between 0.010 and 0.020. Therefore the uncertainty of the Magboltz D_T, and the gas mixture of run 60,
do not matter here. The shift comes from removing the factor 3.5 in D_p, not from the exact gas value.

**The slow gas shows the larger effect.** The CO₂ rows moved by +1.6 % (v = 7.5 µm/ns) and +0.65 % (v = 10 µm/ns). The
CF₄ rows (v = 11 to 14 µm/ns) move by +0.4 to +0.7 %. Setting ov01 (v = 10 µm/ns, still the CO₂ mixture) moves by
+1.5 %. This is the expected order, since a slower gas means a longer drift time over which the wrong diffusion acts.

**Here the summed χ² also prefers the Magboltz value.** On every setting 68 to 81 % of the X planes and 75 to 91 % of
the Y planes fit better at the Magboltz D_p than at 0.020. The summed χ² of the Y view falls by 5 to 22 % on all 13
settings. The summed χ² of the X view falls on 11 of 13 settings and rises by 6 to 8 % on run 62 d700 and run 60 ov07.
This is different from the CO₂ row of §4 (d550), where the summed χ² favoured the bench value. The sentence in §4,
"a constant fitted on a summed χ² in a beam would therefore come out too large", is therefore true of the CO₂ row
and not of these rows. WS6 should keep it tied to the CO₂ row.

**The view at normal incidence moves more in relative terms.** The median tan of the X view (−0.007 to −0.010 on
run 60, −0.031 to −0.034 on the CF₄ rows) falls in size by 10 to 36 % at the Magboltz D_p. In absolute terms this is
at most 0.005 in tan (0.3°). The known
angle does not use the X view. Any SPS statement built on the X tan, such as a tilt of the chamber, carries the bench
D_p and would move by this much.

## What this does not settle

- The convention of the known-angle test (k_w carried over or not, the gap of v_col, the gap error) is D2 and belongs
  to WS3. It moves the ratio by 3 to 5 %, which is much more than this 0.6 %.
- The refit uses 300 planes per view and row, not the full rows. The bootstrap error of the slope factor is 0.2 to
  0.4 % per setting, and 0.1 % for the mean over 13 settings.
- The run-60 D_p rests on a mixture model (the flush fraction), not on a Magboltz run of the actual mixture. Since the
  slope changes by less than 0.2 % between D_p = 0.0045 and 0.010, this does not matter for the slope.
- Only D_p was changed. The other constants of the rows (the bench σ0, D_RC, k_w, templates) are as in the pass.
- The SPS tiers rows of §6 (the CO₂ rows, DAG 4646000) still carry the bench D_p. This work does not touch them.

## Proposed answer to the `\askDylan` in §4 (`04_forward_model.tex`, the box on D_p)

The box asks whether to re-reconstruct the CF₄ known-angle rows with a Magboltz D_p, or to state the bench value as
used. We have now refitted them, so we propose to replace the box with text, and to quote the known angle at the
Magboltz D_p.

Proposed text (for WS6; to be fitted to the convention Dylan chooses in D2):

> The rows at the known angle (\cref{sec:knownangle}) were refitted in the same way with the Magboltz value of their
> gas, $D_p = 0.0054$ to $0.0058$. This increases the fitted slope of the inclined view by 0.65\,\% on average
> (between $-0.2$ and $+1.5$\,\% per setting). The known-angle ratio therefore changes from 0.981 to 0.987. On these rows
> 75 to 91\,\% of the inclined planes fit better at the gas value, and the summed $\chi^2$ also favours it.

In §7.1 the ratio is then quoted at the Magboltz D_p: 0.987 ± 0.031 over the 13 settings in the current convention,
1.006 ± 0.010 on the 5 pure-CF₄ settings and 0.976 ± 0.034 on the 8 settings of run 60. The value with the bench D_p
(0.981) can stay in one clause. If Dylan chooses another convention in D2, every number above moves by the same factor
per setting (`s_y` in `results.json`).

## Files

- `fetch_inputs.py`: copies the inputs from EOS over xrootd with adler32 checks (run with `~/.venvs/xrd/bin/python`).
- `gas_dp_cf4.py`: the Magboltz D_p per setting, and the check of the grid mixtures → `results/gas_dp.json`.
- `cf4_dp_refit.py`: rebuilds one row as the pass did and refits its planes at a list of D_p values.
- `run_all.sh`: the 13 rows (300 planes per view, D_p 0.020 and the gas value; 5 values on run63 d625 and run60 ov11).
- `summarize.py`: the slope factors, the old and new ratios per setting and per group → `results/results.json`.
- `results/refit/<key>.parquet`: the refitted planes (1.4 MB; also in `$WORK_DATA/paper2_update/ws4/refit/`).
- Working copies on the desktop: `$WORK_DATA/paper2_update/ws4/` (pass tables, bundle, vbox, logs). The 12 GB copy of
  the FEU 03 files was deleted after the run. `fetch_inputs.py` brings it back.
