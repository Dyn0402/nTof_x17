# Flash charge per pulse across the July-August configurations (HV-supply current, all runs)

Written 2026-12-03. Code: `fetch_hvmon.py` (EOS copy), `reduce_all.py` (reduction), `compare_lib.py`, `make_comparisons.py`
(comparisons, controls, timeline), `extra_checks.py` (rate dependence), `make_tables.py`. Tables: `results/`. Figures:
`/media/ucla/work/nTof_x17/gamma_flash/out/charge_configs/`. The dataset is final; nothing here proposes new data.

## 1. Summary

1. The reduction now covers **every sub-run with an `hv_monitor.csv`**: 160 runs, 2,671 sub-runs, 10,614 (sub-run x chamber) rows
   (`results/flash_charge_all_subruns.csv`; 34 sub-runs have under 20 samples and are dropped). It reproduces the old product on
   the 1,464 rows they share to +1.0 % (my pulse count excludes samples outside an HV plateau).
2. Chambers B and D carry 1-5 and 0.4-1 uA of leakage in most runs and A in July, so only C (and A in August) is a clean plain
   estimate. A, B and D need the detrended estimator. **I corrected a bias in the existing detrended estimator** (section 2).
3. **At matched gas, resist HV and drift HV, every configuration change moves the flash charge per proton by at most about
   a factor 1.5 (target in/out) and 20-25 % (Pb, B4C), and by nothing measurable for the lead removal (0.99 +- 0.05).**
   The "gain drift" systematic is 5 % in the stable August production gas, but 9-37 % in July, and the July comparisons are
   limited by it.
4. Table of the combined ratios (4 chambers, per 1e12 protons; error = stat/scatter between chambers and sub-runs/bootstrap over
   runs, plus the gain-drift systematic from the matching control, quadrature):

| comparison | ratio | 68 % range | what it says |
|---|---|---|---|
| (a) 3He / no target, Ar/iso 95/5, drift 800 V | 1.54 | 1.04 - 2.29 | at least ~45 % (1 sigma) of the charge is present with no target in the beam; gas-drift limited |
| (b) Pb 20 mm in / out, 3He, 95/5 | 0.79 | 0.69 - 0.90 | Pb removes ~20 % (1.9 sigma), same in all four chambers; Pb out again later: 1.04 |
| (c) B4C 2.5 mm / 3He, 90/10 | 0.81 | 0.73 - 0.90 | B4C ~20 % lower (1.9 sigma), all chambers 0.71-0.89; Marex / 3He = 1.03 |
| (d) lead removed / before, production point | 0.995 | 0.944 - 1.048 | no change; wide version (all production runs) 1.00 +- 0.05 |
| (e1) Marex / no target, 95/5 | 1.45 | 0.99 - 2.13 | consistent with (a); only A, B, C, chambers disagree (A 1.66, B 0.97, C 1.09) |
| (e3) mesh circuit On / Off, run_71 | C 0.818 +- 0.011, A 0.93 +- 0.04, B, D 1.00 +- 0.08, 0.02 (controls) | | circuit changes the measured charge on the chamber it is wired to (C) |
| (e4) drift HV 200-700 V | A, C, D flat within 7 %, 26 %, 15 % | | charge hardly depends on drift field |

## 2. Method

Per sub-run and chamber (resist channel `5:1..4`), as in `HANDOFF_FLASH_CHARGE_2026-08-09.md`: `Q/pulse = (mean(imon) - baseline) / f_pulse`.
Pulses come from `beam_intensity_<date>.csv` (intensity above 100e10 protons). Additions made here:

* **Pulse counting restricted to the samples kept.** Samples more than 1 V from the modal resist setpoint are dropped (HV
  ramps), and only pulses within half a sample period of a kept sample are counted; the duration is `n_kept x` the mean sample
  period. The mean protons per pulse is the mean logged intensity of those pulses, so `Q per 1e12 protons = Q/pulse / (mean e10 / 100)`.
  The handoff (section 8.5) shows charge is proportional to protons (4 % over a factor 2 in intensity on chamber C); per proton is therefore the quantity compared.
* **Two estimators.** Plain: `mean - median`. Detrended: `mean - rolling baseline` (241-sample window, 16-sample stride).
  `imon_response.rolling_baseline` takes the rolling 20th percentile, which lies 0.84 sigma_noise below the true baseline. On a
  leaky channel (sigma 0.01-0.04 uA) that adds 0.01-0.03 uA, i.e. 20-100 % of a ~0.04 uA signal. I tested this on **1,204 beam-off
  (rate < 0.003 Hz) sub-run x chamber pairs** (`results/null_test_beamoff.csv`, where the answer must be 0): the old estimator returns
  +0.020 uA at 0.3-1 uA leakage and +0.054 uA above 3 uA; plain returns 0.001 +- 0.010. The estimator used here estimates sigma from the lower
  tail, `sigma = (p20 - p5) / 0.8033`, and takes `baseline = p20 + 0.8416 sigma`; it returns +0.003 +- 0.004 uA (0.3-1 uA)
  and +0.0015 +- 0.0085 (1-3 uA). Consequence: **the "detrended 143-164 nC" for chamber A in run_79 in the handoff is ~15-20 % too
  high**; with the corrected baseline A in run_79 gives 125 nC against 145 nC for the clean A of run_158 (per-sub-run medians), the remaining 14 % gap being
  the leakage drift of July A (2 uA).
* **Errors** are block bootstraps (30-sample blocks, since the readback is smoothed over ~1 s).
* **Estimator choice and quality** (column `quality`): `ok` = clean channel (leak < 0.30 uA, no drift flag), plain estimator, S/N > 3 and error < 30 %;
  `detrended` = leaky or drifting channel, detrended estimator, same S/N cut; `noisy` = S/N below cut; `bad` = beam off (< 0.02 Hz), < 30 pulses, HV ramp,
  or plain and detrended disagree on a clean channel. Counts: ok 1,586, detrended 3,660, noisy 3,122, bad 2,246. The CSV carries both
  charges, the leakage, the drift of the baseline, pulse rate, mean protons per pulse, `q_per_1e12p_nc`, V read back, gas, target
  (config with overrides: runs 1-24 none, 25-37 Marex, 38-40 B4C, 41+ 3He; run_38's config still says Marex), filter, trigger mode, date, `lead_shield` (pre/post 2026-08-04 08:45).
* **Comparisons** (`compare_lib.py`). For each chamber, all usable sub-runs of both configurations with the same drift HV (+-30 V),
  inside the **overlap of the resist-HV ranges** (+-2 V), are fitted with `ln Q = a_config + s (V - V0) + c (V - V0)^2/100`, slope and
  curvature common to both configurations (curvature only when the range exceeds 45 V, needed on C and D which saturate),
  with Huber weights and 7 % intrinsic scatter added per point. The ratio is `exp(a_1 - a_0)` at the middle of the overlap (at fixed voltage when
  a configuration was taken at a single setpoint). Its error is the larger of the fit error (scaled by sqrt(chi2/dof)) and a
  **cluster bootstrap** (resampling runs, or blocks of 6 sub-runs when there are under four runs). Chambers are combined by an
  inverse-variance mean of ln(ratio); the error is the larger of the propagated error and the chamber-to-chamber scatter of the mean;
  the gain-drift systematic below is added in quadrature.
* **Gain-drift systematic** from **controls**: the same configuration compared at two different times, treated exactly like a comparison
  (`results/controls_ratios.csv`). The rms of ln(control ratio) is used: 5 % (August production), 9 % (hours apart, 90/10 3He and B4C), 12 % (hours apart, 95/5),
  35 % (95/5 no target, run_19 vs run_23/24, noisy on C, D), 37 % (the gas-settling day of the Marex scan, run_32/33 vs 34-37, where all four chambers rose by
  1.3, 1.5, 1.6, 1.4). Comparison (a) is days apart across a gas change and uses the last one.

Chamber-to-chamber ratio as a handle: the controls show that a gain change is **common mode** (Marex control: the four ratios spread by only 9 %). The tables list the chi2 of the four
chamber ratios around their mean: values near 3 (the 3 degrees of freedom) mean the chambers move together; (b), (c) (d) are within 6.5.
(e1) has chi2 = 20 for 2 dof.

## 3. Comparisons

**a_target_vs_none_95_5**

| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |
|---|---|---|---|---|---|---|
| 3He (run_43-45) / no target (run_14-24) | 1.58 ± 0.14 | 1.00 ± 0.23 | 1.51 ± 0.25 | 1.93 ± 0.39 | **1.54** [1.04, 2.29] (stat 7%, scatter 14%, sys 37%) | 4.7 / 0.28 (4 ch.) |

status: 

Matching:

| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no target (run_14-24) | 14-24 | 2026-07-08 09:09 | 2026-07-10 17:18 | Ar/Iso 95/5 | none | none | 800 | flash+random/ps_pickup/self | 94/75/72/54 | 0.25 | 6.8 |
| 3He (run_43-45) | 43-45 | 2026-07-16 00:59 | 2026-07-16 13:40 | Ar/Iso 95/5 | 3He | none | 800 | flash+random/scint | 27/22/40/25 | 0.25 | 7.2 |

**a2_target_vs_none_late3He**

| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |
|---|---|---|---|---|---|---|
| 3He (run_43-45,50,51) / no target (run_14-24) | 1.58 ± 0.14 | 1.31 ± 0.25 | 1.58 ± 0.27 | 1.76 ± 0.35 | **1.56** [1.07, 2.27] (stat 7%, scatter 6%, sys 37%) | 1.3 / 0.12 (4 ch.) |

status: 

Matching:

| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no target (run_14-24) | 14-24 | 2026-07-08 09:09 | 2026-07-10 17:18 | Ar/Iso 95/5 | none | none | 800 | flash+random/ps_pickup/self | 94/75/72/54 | 0.25 | 6.8 |
| 3He (run_43-45,50,51) | 43-51 | 2026-07-16 00:59 | 2026-07-17 15:29 | Ar/Iso 95/5 | 3He | none | 800 | flash+random/scint | 42/36/57/35 | 0.25 | 7.2 |

**b_pb_filter**

| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |
|---|---|---|---|---|---|---|
| Pb out later (run_50,51) / Pb out (run_44,45) | n/a: too few usable points [19, 4 | 1.05 ± 0.11 | 1.06 ± 0.05 | 0.91 ± 0.11 | **1.04** [0.91, 1.18] (stat 4%, scatter 5%, sys 12%) | 1.3 / 0.09 (3 ch.) |
| Pb in (run_46-49) / Pb out (run_44,45) | 0.82 ± 0.06 | 0.72 ± 0.09 | 0.81 ± 0.05 | 0.71 ± 0.09 | **0.79** [0.69, 0.90] (stat 4%, scatter 4%, sys 12%) | 1.7 / 0.08 (4 ch.) |

status: 

Matching:

| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pb out (run_44,45) | 44-45 | 2026-07-16 08:58 | 2026-07-16 13:40 | Ar/Iso 95/5 | 3He | none | 800 | flash+random/scint | 19/14/32/20 | 0.25 | 7.2 |
| Pb in (run_46-49) | 46-49 | 2026-07-16 18:52 | 2026-07-17 08:08 | Ar/Iso 95/5 | 3He | Pb 20 mm (be | 800 | flash+random/scint | 47/31/56/18 | 0.30 | 6.1 |
| Pb out later (run_50,51) | 50-51 | 2026-07-17 12:11 | 2026-07-17 15:29 | Ar/Iso 95/5 | 3He | none | 800 | scint | 15/14/17/10 | 0.27 | 5.6 |

**c_b4c_vs_3he**

| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |
|---|---|---|---|---|---|---|
| B4C 2.5mm (run_38-40) / 3He (run_41,42) | 0.71 ± 0.04 | 0.84 ± 0.08 | 0.84 ± 0.04 | 0.89 ± 0.07 | **0.81** [0.73, 0.90] (stat 3%, scatter 5%, sys 9%) | 6.5 / 0.09 (4 ch.) |
| Marex (run_32-37) / 3He (run_41,42) | 1.09 ± 0.08 | 1.12 ± 0.12 | 0.88 ± 0.12 | 0.95 ± 0.10 | **1.03** [0.93, 1.15] (stat 5%, scatter 6%, sys 9%) | 3.1 / 0.11 (4 ch.) |

status: 

Matching:

| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3He (run_41,42) | 41-42 | 2026-07-15 12:10 | 2026-07-15 19:23 | Ar/Iso 90/10 | 3He | none | 800 | flash/flash+random | 19/7/46/43 | 0.25 | 7.0 |
| B4C 2.5mm (run_38-40) | 38-40 | 2026-07-14 22:04 | 2026-07-15 09:38 | Ar/Iso 90/10 | B4C2.5 | none | 800 | flash/scint | 19/16/35/31 | 0.32 | 6.1 |
| Marex (run_32-37) | 32-37 | 2026-07-12 12:23 | 2026-07-14 13:15 | Ar/Iso 90/10 | Marex | none | 800 | flash+random/scint | 127/90/179/171 | 0.32 | 6.3 |

**d_lead_removal**

| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |
|---|---|---|---|---|---|---|
| lead removed (run_139) / lead (run_130,132) | 0.98 ± 0.03 | 0.97 ± 0.04 | 0.98 ± 0.03 | 1.03 ± 0.03 | **0.99** [0.94, 1.05] (stat 2%, scatter 1%, sys 5%) | 1.6 / 0.02 (4 ch.) |

status: 

Matching:

| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lead (run_130,132) | 130-132 | 2026-08-03 18:08 | 2026-08-04 08:37 | Ar/Iso 90/10 | 3He | none | 700 | scint | 15/15/16/16 | 0.24 | 6.4 |
| lead removed (run_139) | 139-139 | 2026-08-04 22:01 | 2026-08-05 08:06 | Ar/Iso 90/10 | 3He | none | 700 | scint | 11/11/11/11 | 0.22 | 6.0 |

**d2_lead_removal_wide**

| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |
|---|---|---|---|---|---|---|
| after (run_139-162) / before (run_118-132) | 0.98 ± 0.02 | 1.05 ± 0.04 | 1.01 ± 0.02 | 0.97 ± 0.03 | **1.00** [0.95, 1.05] (stat 1%, scatter 2%, sys 5%) | 3.3 / 0.03 (4 ch.) |

status: 

Matching:

| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| before (run_118-132) | 118-132 | 2026-08-01 22:28 | 2026-08-04 08:37 | Ar/Iso 90/10 | 3He | none | 700 | beam_off_cosmic/scint | 58/55/59/59 | 0.31 | 6.1 |
| after (run_139-162) | 139-162 | 2026-08-04 22:01 | 2026-08-10 09:04 | Ar/Iso 90/10 | 3He | none | 700 | beam_off_cosmic/scint | 124/122/125/126 | 0.26 | 7.0 |

**e1_marex_vs_none**

| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |
|---|---|---|---|---|---|---|
| Marex (run_25-27) / no target (run_19-24) | 1.66 ± 0.09 | 0.97 ± 0.19 | 1.09 ± 0.10 | n/a: too few usable points [22, 0 | **1.45** [0.99, 2.13] (stat 5%, scatter 16%, sys 35%) | 19.6 / 0.28 (3 ch.) |

status: 

Matching:

| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no target (run_19-24) | 19-24 | 2026-07-09 22:54 | 2026-07-10 17:18 | Ar/Iso 95/5 | none | none | 800 | flash+random | 58/40/44/23 | 0.27 | 6.8 |
| Marex (run_25-27) | 25-27 | 2026-07-10 18:32 | 2026-07-10 20:20 | Ar/Iso 95/5 | Marex | none | 800 | flash+random | 16/3/4/0 | 0.27 | 6.7 |

**e2_gas_3he**

| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |
|---|---|---|---|---|---|---|
| 3He 95/5 (run_43-45) / 3He 90/10 (run_41,42) | 12.39 ± 1.81 | 13.09 ± 13.51 (no overlap!) | 10.64 ± 0.69 | 2.56 ± 1.23 | **10.68** [5.72, 19.95] (stat 6%, scatter 50%, sys 37%) | 9.9 / 0.87 (3 ch.) |

status: 

Matching:

| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3He 90/10 (run_41,42) | 41-42 | 2026-07-15 12:10 | 2026-07-15 19:23 | Ar/Iso 90/10 | 3He | none | 800 | flash/flash+random | 19/7/46/43 | 0.25 | 7.0 |
| 3He 95/5 (run_43-45) | 43-45 | 2026-07-16 00:59 | 2026-07-16 13:40 | Ar/Iso 95/5 | 3He | none | 800 | flash+random/scint | 27/22/40/25 | 0.25 | 7.2 |

**Controls (same configuration, different time; ratio later/earlier)**

| control | A | B | C | D |
|---|---|---|---|---|
| ctl_95_5_none_early_late (run_23,24 / run_19) | 1.04 ± 0.07 | 1.27 ± 0.15 | 0.85 ± 0.29 | 1.88 ± 0.66 |
| ctl_95_5_3He_44_vs_45 (run_45 / run_44) | 1.18 ± 0.09 | 0.84 ± 0.13 | 1.03 ± 0.10 | 1.10 ± 0.25 |
| ctl_95_5_Pbin_46_47_vs_48_49 (run_48,49 / run_46,47) | 1.03 ± 0.07 | 0.87 ± 0.21 | 1.13 ± 0.08 | 0.91 ± 0.11 |
| ctl_90_10_3He_41_vs_42 (run_42 / run_41) | 0.85 ± 0.13 | 1.10 ± 0.20 | 0.98 ± 0.04 | 0.97 ± 0.05 |
| ctl_90_10_marex_32_33_vs_34_37 (run_34-37 / run_32,33) | 1.29 ± 0.05 | 1.49 ± 0.06 | 1.60 ± 0.07 | 1.38 ± 0.10 |
| ctl_90_10_B4C_38_vs_39_40 (run_39,40 / run_38) | 0.91 ± 0.08 | 0.88 ± 0.10 | 0.96 ± 0.05 | 1.00 ± 0.05 |
| ctl_prod_before_130_vs_132 (run_132 / run_130) | 0.92 ± 0.04 | 0.95 ± 0.06 | 0.95 ± 0.04 | 0.93 ± 0.04 |
| ctl_prod_runs_100_to_112 (run_110-118 / run_100-108) | 1.03 ± 0.02 | 0.99 ± 0.03 | 1.02 ± 0.02 | 0.99 ± 0.02 |

Figures (`/media/ucla/work/nTof_x17/gamma_flash/out/charge_configs/`): `a_target_vs_none_95_5.png`, `a2_target_vs_none_late3He.png`, `b_pb_filter.png`,
`c_b4c_vs_3he.png`, `d_lead_removal.png`, `d2_lead_removal_wide.png`, `e1_marex_vs_none.png`, `e2_gas_3he.png`, `e3_mesh_injection.png`,
`e4_drift_field.png`, controls `ctl_*.png`, overview of all curves `overview_all_curves.png`, ratios `ratios_overview.png`.
Each has log Q vs resist HV for the configurations, with the fitted common curve (dotted line = evaluation voltage).
Per-chamber tables: `results/comparison_ratios_per_chamber.csv`; combined: `results/comparison_ratios_combined.csv` (also the per-pulse versions, `per = pulse`).

### Matching quality and reading, one comparison at a time

**(a) no target vs 3He, 95/5.** Not clean. Gas, drift HV (800 V) and pulse rate (0.25 Hz) match, and the beam mix is similar (6.8 vs 7.2 Mp per pulse). But the two sets are 6-8 days apart, and
Ar/iso 90/10 was in the chambers in between (Jul 12-15); the 3He runs 43-45 started at the first 95/5 run after that change (the true flush time is not in the configs),
whereas the no-target runs were taken in the first two days after the Jul 8 09:09 switch to 95/5. Within the no-target set the gain is not stable (run_19 vs run_23,24: 1.04, 1.27, 0.85, 1.88).
The ratio is 1.54, with A, C, D at 1.5-1.9 and B at 1.0 (B leaks 2-5 uA); the four chambers are consistent with a common factor (chi2 4.7 for 3 dof), which is what a gas-gain change would also look like. The 1 sigma interval is 1.04-2.29. Adding the later 3He runs 50,51 gives 1.56 (1.07-2.27).
So: **the flash charge does not disappear without a target.** At 1 sigma at least ~45 % of it (1 - 1/2.29) is present with no target in the beam; a target-induced share anywhere from 0 to ~55 % cannot be ruled out. This is the weakest of the comparisons and I would not quote a target contribution beyond this.

**(b) Pb filter.** The best-matched of the July comparisons: same gas, drift HV and target, hours apart, 95/5 (gas age 8-13 h for "out", 18-31 h for "in", 35-38 h for the later "out"). Beam: the "in" runs have a lower mean intensity (6.1 vs 7.2 Mp) and a higher pulse rate (0.30 vs 0.25 Hz). I measured a beam-rate trend of the charge per proton (section 5) of -0.4 to -1.0 per Hz, so about 3 % of the 21 % drop could be rate, giving ~0.81 after correction.
In order out / in / out the charge goes 1 / 0.79 / 1.04, so a monotonic gas drift cannot produce it; the control scatter inside "Pb in" (run_46,47 vs 48,49) is 0.87-1.13 and out 44 vs 45 is 0.84-1.18.
The four chambers agree (0.82, 0.72, 0.81, 0.71; chi2 1.7 for 3 dof). Result 0.79 +- 0.13: **20 mm of Pb in the beam line removes about 20 % of the charge** (1.9 sigma). Chamber D has very little slope in this window (e-fold >100 V) and its curve is noisy.
Rough guide, not computed here: 20 mm of Pb stops most photons of ~1 MeV that travel along the line (transmission of a few 10 %), whereas it removes only ~25 % of fast neutrons by inelastic and elastic scattering. A 20 % decrease is therefore closer to the second behaviour. This is an inference from textbook cross-sections, not a simulation, and the 1.9 sigma significance is modest.

**(c) B4C vs 3He, 90/10.** Matched in gas, drift HV and V range (460-560 V), 6-12 h apart (Jul 14 22:00 - Jul 15 09:40 vs Jul 15 12:00 - 19:20), same flash-scan structure (run_38 and run_41 both scan 560 -> 400 V in 5 V steps). The B4C runs have a higher pulse rate (0.32 vs 0.25 Hz): ~5 % of the 19 %.
Ratio 0.81 (0.73-0.90), chambers 0.71, 0.84, 0.84, 0.89. The earlier Marex runs (gas settling: their own gain rose by 1.3-1.6 within a day, section 2) average 1.03 relative to 3He, so B4C is lower than both its neighbours in time, which a monotonic drift would not give.
Controls for this pair (run_41 vs 42; run_38 vs 39,40) are 0.85-1.10 and 0.88-1.00. B4C is about 20 % below 3He (1.9 sigma). Note run_38's config says Marex; I took run_38 as B4C following `ntof_b4c_target/README.md`.

**(d) lead removal.** The cleanest comparison: same sub-run template (stat090, drift 700 V, A540 B540 C525 D520), 90/10, a single resist setpoint per chamber, same week, and the August production gain is stable to 5 %. Result 0.995 (0.944-1.048); wide version (all production runs 118-132 vs 139-162) 1.00 +- 0.05; the four chambers 0.97-1.03. **No change in the charge per proton when the lead was removed, to +- 5 %.** The charge per pulse changes by +15 % in the wide comparison because the mean pulse intensity rose (6.1 to 7.0 Mp); per proton it is flat. Beam-rate effect: the "after" set has a lower rate (0.26 vs 0.31 Hz), worth +3 % on "after"; corrected ratio ~0.97. The timeline (section 4) shows post/pre medians 1.03, 1.04, 1.06, 0.99 (A-D) from all production sub-runs, without a rate correction.

**(e1) Marex vs no target (same evening).** Short Marex runs (run_25-27, 11 sub-runs): only A has 16 usable points; B 3 and C 4, D none. A 1.66, B 0.97, C 1.09, chambers disagree (chi2 20), so no statement.

**(e2) gas.** 95/5 vs 90/10 charge at the same resist HV differs by ~10 (C 10.6 +- 0.7, A 12.4, D 2.6; B has no overlapping voltage and is not used) because the gain curves are 80-100 V apart; this quantifies only that **the gas moves the charge by an order of magnitude at fixed voltage, which is why every other comparison had to be done at a matched gas.** D's value is distorted by saturation.

**(e3) mesh charge-injection circuit.** Run_71 (circuit wired to chambers A and C only), On(n)/Off(n+1) pairs 15 min apart over 8 repeats of the grid: C 0.818 +- 0.011 (36 pairs), A 0.933 +- 0.035 (30 pairs); B 0.996 +- 0.08 and D 1.002 +- 0.021, which have no circuit, are the controls and are consistent with 1. So the measured charge on C drops by 18 % with the circuit On (and by ~7 % on A, 1.9 sigma). Run_32 (blocks flash/rand/scint, On and Off blocks hours apart, so gain drift enters): C 0.75-0.80, D 0.70-0.79, B 0.54-0.70, A 0.89-1.25, i.e. on that run all four chambers show a lower charge On, which is the signature of drift, not of the circuit; I do not use run_32 for the circuit (`results/mesh_run32_summary.csv`). The circuit on C slightly reduces the charge that the HV supply sees; I do not know whether it removes charge from the resistive layer or only shifts the monitor reading.

**(e4) drift field.** Run_58/60-64 at resist 530-580 V: Q(drift) / Q(700 V) is 0.93-1.05 on A for drift 200-600 V, 0.74-1.13 on C, 0.85-1.12 on D (`results/drift_field_dependence.csv`, `e4_drift_field.png`).
B reads 0.3-0.6 below 600 V but B has 2-5 uA leakage and is not trusted. So the flash charge depends only weakly on the drift field (about +-15 %), over a range where the drift-gap primaries would be collected very differently (67 V/cm to 230 V/cm). Together with the lead and the weak target dependence, this suggests that the charge is not dominated by ionisation of the drift gas that the drift field collects; it cannot say where it is made. Caution: the sub-runs of a drift scan were taken at different times and the scatter between neighbouring drift values (e.g. C at 450 V: 1.13) is a measure of the true uncertainty (~10 %).

## 4. Campaign timeline (`timeline_production.png`, `results/timeline_production_runs.csv`, `timeline_summary.csv`)

Production setpoint (drift 700 V, A540 B540 C525 D520, 90/10) in all usable sub-runs from run_69 on (A 316, B 332, C 346, D 337 points, 42 runs).
Charge per 1e12 protons: A 21.0, B 15.8, C 14.6, D 51.7 nC (run medians). The run-to-run rms of ln Q is 7.3 % (A), 12 % (B), 6.8 % (C), 8.3 % (D); the within-run sub-run scatter is 4.6 %, 15 %, 3.4 %, 3.1 %.
That sets the August systematic at ~5 % (controls give 5 %) and shows that the flash charge per proton is stable to a few % over 17 days, before and after the lead removal (post/pre 1.03, 1.04, 1.06, 0.99).
Excursions: runs 126, 128 and 135 (Aug 3-4) read +15-35 % on A, B, D (single sub-runs at 0.09-0.11 Hz, a pulse rate three times below normal), which is the beam-rate trend of section 5.
Chamber D carries 2.4-3.5 times the charge of C at its setpoint (it is on its own HV grid, 520 V, 0.8 uA leakage, with the flattening saturation seen in (c)).

## 5. A beam-rate dependence the previous analysis explained away

The charge per proton at the production setpoint falls with the pulse rate of the sub-run: d ln Q / d rate = -0.64 +- 0.08 (A), -1.0 +- 0.2 (B), -0.40 +- 0.06 (C), -0.74 +- 0.06 (D) per Hz,
n = 311-341 sub-runs (`results/rate_dependence.csv`, `rate_dependence_production.png`). From 0.3 to 0.1 Hz that is +8 % (C) to +20 % (B). The handoff (section 8.7) attributed the 15-25 % low-rate excess in run_157 vs 158 to the dedicated/parasitic mix; here the charge is already per
proton, and the excess persists. It is either a real rate dependence (charging of the resistive layer at higher rate would give this sign) or a residual estimator bias at low rate (fewer pulses, more weight of the baseline). I have not separated the two.
It enters the comparisons only through the rate differences listed (Pb: -3 %, B4C: -5 %, lead: +3 %), all small compared with the quoted errors.

## 6. What this does not establish

* **Not the particle type and not the origin.** The supply current integrates all avalanche charge of a whole cycle, so it cannot split photons, charged particles and neutrons, nor the prompt flash from the later tail. The Pb result is consistent with a mostly non-photon component but it is a 1.9 sigma, ~20 % effect, not a measurement of a composition.
* **Not a clean target-in / target-out result.** (a) is limited by gain drift across a gas change (37 % systematic from the settling-day control; the true drift could be larger). No-target data exist only in 95/5, 88/10/2 and 70/30; there is no no-target run in 90/10 (the gas of all production data), and 3He in 95/5 is the only matched partner. The charge ratios at 70/30 and CF4 gas were not used.
* **Chambers B and D (and A in July) rely on the detrended estimator**; the null test bounds its bias to a few 1e-3 uA, i.e. a few nC per pulse at 0.25 Hz, which is 10-30 % of the lowest charges used. D is also saturating at high voltage and its curve in 95/5 is almost flat in the Pb/no-target windows.
* **Common-mode gain changes (gas composition, water, T, P) are not separable from a flux change that is common to all chambers.** The chamber-to-chamber ratio test only detects differential changes; all comparisons except (e1) are consistent with a common factor. A geometric change would have to differ between chambers A-D, and none does.
* **Fixed-V ratios depend on the voltage chosen** whenever the configurations were not taken at a single setpoint, because the curves have different shapes; I evaluate at the middle of the overlap and give the common slope in the CSV (e-fold 17-27 V in 95/5 and 90/10, ~35 V for D).
* The beam-rate dependence (section 5) is unexplained. I normalise by logged protons assuming linearity (4 % on C in the handoff); the pulse intensity of the compared configurations differs by up to 15 %.
* Time since gas change is known only as the start of the first run with that gas string (no gas-system log was used). Water content and temperature/pressure are not in this data.
* Run_29 does not exist, runs 1-13 (CO2 and CF4 gas) are reduced but mostly flagged `noisy`/`bad` (low gain and 2-7 uA leakage) and are not compared.
* The pulse intensities come from `beam_intensity_*.csv`; I did not re-check that the intensity logged equals the protons delivered to the n_TOF target for the early July pulses.
