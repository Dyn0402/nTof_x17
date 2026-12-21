# WS7: follow-up analyses for the rewritten Paper II (2026-12-21)

Four analyses that the audit had left open. They use existing data and simulation. Large files are in
`$WORK_DATA/paper2_update/ws7/` and can be regenerated with `run_queue.sh` (about 30 min on 14 cores).

## 1. The tail of the waveform fit in the beam and the far hits (`far_hits.py`, `results/far_hits.json`)

A far hit is a leading-edge hit more than four pitches from the fitted track in the plane of strip and time. The split was
quoted in the paper without a script. The new values, over the five CO2 settings:

| far hits in the Y view | share of planes | within 5° of the stage | X view has charge > 4 pitches from its largest strip |
|---|---|---|---|
| 0 | 35-40 % | 93-95 % | 12-18 % |
| 1 | 27-29 % | 88-91 % | 18-22 % |
| 2 or more | 34-38 % | 51-56 % | 38-42 % |

The older text said 92-93 / 86-90 / 51-56 %. We could not reproduce its first two ranges exactly with either variant of the
definition (`FAR_NEED_OUT=1` also asks for 180 ns off the robust line and gives 90-92 / 84-88 / 54-58 %). The X view is new. The
charge away from the track often appears in both views, at a median of 7 to 8 pitches. This does not decide between a second beam
particle and a delta electron, and a larger total charge also raises the number of hits in both views.

## 2. The CO2 settings at the diffusion of the beam gas (`sps_gasdp_refit.py`, `sps_gasdp_score.py`, `results/sps_gasdp.json`)

The table of Paper II uses D_p = 0.020 mm/sqrt(ns), the bench value of chamber E. We refitted the Y planes at the Magboltz value
(0.0049-0.0054): all 3000 for d550, every third plane for the other four settings. A control at 0.020 reproduces the pass
(median difference 0; one of the 200 planes went to another minimum).

- The slope rises by 1.0 to 1.6 % (statistical error 0.1-0.2 %), and 82-84 % of the planes have a lower chi2.
- The summed chi2 is 10-26 % higher, because the planes with charge away from the track get worse.
- s68 of the waveform fit goes from 1.0-1.1° to 0.9-1.0°, and the planes within 5° from 76-79 % to 72-76 %.
- The hit line reads 0.7-1.2° steep instead of 1.0-1.5°. Without far hits it is 2-4 % steep in slope instead of 3-5 %.

The older scan had +0.65 % at d700 on 200 planes per view at D_p 0.006. With 1000 planes at 0.0054 we find +1.59 ± 0.20 %. The hit-list
fit (H2c) was not repeated (about 4 s per plane), so `tables/tiers.tex` stays at the bench D_p and the text gives the change.

## 3. The Y view of the floor simulation (`ladder.py` with `FD_GENRC=1`, `y_budget.py`, `results/ytoy_rc.json`, `results/y_budget.json`)

The earlier Y simulation generated X-like events and fitted them with the Y model, so its chi2/dof was 240 and its s68 0.48-0.51°.
Section 5 therefore gave the Y remainder as a range of 0.3-0.6°. `FD_GENRC=1` now spreads the charge along the resistive strips in the
generation too, with the chamber's own D_RC in 20 ns steps (1500 events per point; 3, 9, 16°; chambers A and B).

| | floor X | floor Y | Y simulation with every measured imperfection | Y remainder, clean events |
|---|---|---|---|---|
| A | 0.342° | 0.325 ± 0.008° | 0.357 ± 0.010° | 0.43 / 0.46° (was 0.29 / 0.32 to 0.45 / 0.47) |
| B | 0.334° | 0.317 ± 0.008° | 0.360 ± 0.008° | 0.58 / 0.62° (was 0.45 / 0.50 to 0.59 / 0.63) |

The two values are the calibration and the headline run. The resistive spreading does not make the floor worse, and the remainder has a
similar size in X (0.48-0.53°) and Y. The known event conditions are 11-27 % of the squared difference (was 12-39 %). With the pillar term of
WS2 (X simulation) subtracted, 0.37-0.55° remain in Y. Limits: the footprint of the generation is a Gaussian in Y, and the
chi2-selection shares for Y still compare with the older simulation.

## 4. Computing time (`cpu_cost.py`, `results/cpu_cost_*.json`)

One thread of a Ryzen 7 5800X, one window per plane, mean CPU time:

| | hit line | hit-list fit | waveform fit |
|---|---|---|---|
| bench X / Y (32 samples, 24 bins) | 0.2 ms | 0.9 / 1.4 s | 0.15 / 0.27 s |
| beam X / Y (64 samples, 55 bins) | 0.2-0.3 ms | 3.2 / 3.8 s | 0.6 / 1.2 s |

With 14 jobs on the 8 cores of this machine, a plane takes 2 to 3 times longer.

## Figure

`papers/paper2/figs/make_known_angle.py` redraws fig. known_angle with the 13 settings of the text only.
