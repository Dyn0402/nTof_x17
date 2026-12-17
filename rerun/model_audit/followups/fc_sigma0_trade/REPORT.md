# FC — FOLLOWUPS items 5 (σ0 X vs Y) and 6 (width–tilt after all corrections), 2026-10-27

(Written by the coordinating session from the workstream's final message; the workstream could not write this file.
Commit cef45df.)

## Detector description changed on 2026-12-14: what this folder still carries

- `stackup_induction.py` hardcodes the insulator of the shipped model (70.5 µm of Kapton and glue, eps 3.4) and quotes a single grounded plane with a Cauchy width of 70.5 µm. The production insulator is 53 µm effective (44 to 58). The stored results in `results/` and the figure carry the old value.
- Estimate (`MX17_Geant/design/report/PRODUCTION_INSULATOR_2026-12-14.md`): a thinner insulator couples the resistive layer more strongly to the pads (prompt capture 0.853 to 0.860). The effect on the equivalent σ0 of the induction has not been computed.
- Still to do: rerun `stackup_induction.py` with the 53 µm stack (and 44 and 58 µm for the bracket) and report both. The fitted σ0 of 0.30 ± 0.02 mm (items 5 and 6) comes from data and does not change. Only the induction term it is compared with does.
- Not affected: `analyse_fc_headon.py`, `common_sigma0.py` and the SPS det4 run_71 fits.
- Ledger: `docs/detector_spec/CHANGES_2026-12-14.md`.

## Item 5 — one σ0 for both views: 0.30 ± 0.02 mm
"Y 0.32 vs X ≤ 0.29" was not a view difference: σ0_X trades with Dp_X (Dp_X forced to Y's value → σ0_X 0.38; Dp_X free
→ 0.29).

SPS det4 head-on RAW run_71, 800 clean views/view/field, Y RC free, X with and without a bounded across-strip RC term
(errors: event bootstrap; χ²/dof 8–9 is model-limited, so Δχ²/dof scaling would overstate):

| field | σ0 X (prod X model) | σ0 Y | Y − X (with X term) | common σ0 | cost of one σ0, % χ² (prod X / X term) |
|---|---|---|---|---|---|
| 243 V/cm | 0.332 ± 0.023 | 0.293 ± 0.011 | −0.026 ± 0.024 | 0.295 | 0.10 / 0.001 |
| 156 V/cm | 0.285 ± 0.022 | 0.288 ± 0.011 | −0.015 ± 0.024 | 0.287 | 0.0 / 0.05 |
| 96 V/cm | 0.331 ± 0.018 | 0.299 ± 0.006 | −0.020 ± 0.019 | 0.297 | 0.12 / 0.002 |

The X across-strip term improves X χ² ~1 % at every field and brings Dp_X − Dp_Y to +0.001…+0.003 (most of the "X widens
at 2× Magboltz" anomaly). Adding the one-sided copy moves σ0_X −0.03…−0.05 (remaining X ambiguity). A single shared
sheet D for both views costs 0.6–1.1 % χ² (disfavoured): across-strip spread 1e-4 vs along 3e-4 mm²/ns.

Bench head-on (|tan| < 0.05, unsaturated) Y − X: det2 +0.06 ± 0.03, det3 +0.018 ± 0.006, det4 +0.07 ± 0.06, det6 −0.10 ±
0.06, det7 0.00 ± 0.04 → mixed signs; one σ0 costs 0.05–0.6 % χ². Bench σ0 0.19–0.27 on small samples (49–289 views) —
below SPS, unexplained.

**Physics** (stack-up in `docs/detector_spec/spec.py`, `stackup_induction.py`): both views read the same L4 pads (0.68
mm on 0.78 mm pitch, ~70 µm under the resistive strips), routed by vias to X (L6) / Y (L5) strips → readout depth has no
lever. Static induction (grounded pads, 70.5 µm kapton, 150 µm gas): 0.07 mm Gaussian-equivalent; avalanche ~0.025 mm →
truly prompt ≤ 0.1 mm. **The fitted 0.3 mm is mostly resistive-sheet spreading within the first 60 ns sample**
(2Ds = 0.026–0.075 mm² → σ 0.16–0.27 mm with each chamber's D). That is the only view-dependent part: along the strips (Y)
it keeps growing (RC kernel); across (X) it stops at the strip edge (w²/12 = 0.020 mm² for the 486 µm strips, reached in 16–45 ns; 0.025 mm² and 20–57 ns for the 550 µm assumed before 2026-12-16).
Production has no X term, so σ0_X and Dp_X shared it. The physical X ≠ Y is bounded (σ0 0.30 → 0.34) and would make X
*wider*; with it modelled, data show none. Pitch quantisation is the same bounded box. The strips are on the 780 µm pad pitch with the gaps over the pad centres
(locked 2026-12-16), so there is no 31.2 mm beat to look for; that no beat is seen (cloud_basics §42) agrees with this.

## Item 6 — the trade survives at the ~1 % level
1320 held-out events/chamber, t0 pinned at the latency, per-event σ0 off; fixed σ0 arms 0.24/0.31/0.38/0.45 (both views)
and X 0.27/Y 0.33; bow map measured on half (eid parity) applied to the other; 20 ns arm K = 72. "Before" = audit
production arm, same events. C = steep scale (|tan| 0.22–0.45) / shallow (0.08–0.16) − 1; B = brightest / faintest third − 1.

| view | C before → after % | B before → after % | s68 before → after ° |
|---|---|---|---|
| det2 X / Y | −0.2 → +0.1 / +1.5 → −1.1 | −0.9 → 0.0 / +3.0 → +5.7 | 1.10 → 1.01 / 1.33 → 1.07 |
| det3 X / Y | 0.0 → +0.1 / −0.1 → −0.5 | −0.6 → +0.6 / +1.2 → +1.7 | 1.09 → 1.03 / 1.04 → 0.88 |
| det4 X / Y | −2.0 → −1.4 / −2.4 → −4.1 | −5.4 → +2.0 / −1.6 → +1.6 | 1.53 → 1.61 / 1.58 → 1.35 |
| det6 X / Y | −7.7 → −2.2 / −0.9 → −1.5 | −8.0 → −3.2 / −7.5 → +0.1 | 1.70 → 1.45 / 1.89 → 1.41 |
| det7 X / Y | −2.3 → −1.7 / −2.5 → −4.5 | −6.5 → −5.6 / −12.2 → −4.0 | 1.52 → 1.48 / 1.66 → 1.36 |

(±1–3 % on C, B.) Residual compression common −1.2 ± 0.5 % (χ² 7.7/9 about the mean); det4 Y −4.1 ± 2.1 and det7 Y −4.5 ±
2.1; det4 Y moved with nothing (its "7 %" reads 4 ± 2 here); the bow map removed det6 X's −8 %. Brightness: the fixed σ0
removed most of it (det7 Y −12 → −4, det6 Y −7.5 → 0, det4 X −5.4 → +2); t0 pin alone did nothing; left: det6 X −3.2 ± 2.3,
det7 X/Y −5.6/−4.0 (pooled ~−4 ± 1.3 % on the two chambers saturating 70–85 % of events); det2 Y opposite +5.7 ± 2.0.
The trade itself: σ0 0.24 → 0.45 lowers the global scale 3.5–4 % (det4 X 7.5 %; kw absorbs on the bench) and raises C by
2–9 points; C = 0 at σ0 0.31–0.38 on det2/det3/det4 X, ≥ 0.45 or never on det4 Y/det6/det7 Y → no single σ0 zeroes it
everywhere. Two σ0 vs one: angles equal (X 0.02–0.04° worse with 0.27 on det3/det4). 20 ns: s68 −1…−3 % det2/3/4,
neutral det6/7, C/B unchanged, χ²/dof −3…−10 %. Pinned vs free t0: angles, C, B unchanged. Fixed σ0 vs production + bow
map: 7/10 views better or equal (det6 Y 1.48 → 1.41°); det3 X, det4 X −0.05…−0.06° worse, det2 Y −0.02°.

## Spec for FE
1. `sigma_p0_x = sigma_p0_y = 0.30` in every bench and n_TOF bundle; drop `sigma_p0_prof_x/y`; quote ±0.02 (SPS) and the
   bench 0.19–0.26 as systematic (~1.1 % angle scale per 0.07 mm, absorbed by kw/v on the bench).
2. Gate pinned t0 + FB's bow `angle_map` together on full finalize tables (caches hold ~20 tracks/view above |tan| 0.28).
3. 20 ns: `model.DT = 20`, K × 3 after `use_calibration` (`fc_arm.py`); ~3× cost; gate on n_TOF and SPS 25.6° tracks.
4. X across-strip term (`rcb_D_x`, `fc_headon_grid.py`) study override only (strip width / insulator thickness "open").
5. Systematics: −1.2 % compression, −4 % det6/det7 bright tracks, −4 % det4 Y.

## Risks
SPS = det4 only, other gas; bench σ0 below SPS unexplained (small, unsaturated-selected samples); 70.5 µm insulator
of the shipped model (the strips are measured since 2026-12-16: 486 on 780 µm); 1320 events/chamber → single-view residuals < ~4 % not significant; bow map from the same arm's
events (half cross-validation); "before" arms ran older code with the per-event choice on.

## Addendum 2026-12-14: the insulator is thinner than 70.5 µm
Bertrand Mehl sent the production stack-up of the readout board (`docs/detector_spec/stackup_3498A/README.md`). The
insulator between the resistive strips and the pads is 25 µm of Upilex and 28 µm of prepreg, which is 44 to 58 µm
effective, not the 70.5 µm used here. `results/stackup_induction.json` already holds the 50 µm case: the static
induction footprint is 0.051 mm instead of 0.069 mm. This does not change the conclusion, since both values are far
below the fitted 0.3 mm and below the 0.78 mm pitch. `wft.model.CORE_SIGMA` (0.07 mm) is not changed for the same
reason. The numbers above are left as they were computed.

## Addendum 2026-12-16/17: the head-on arms with the 486 µm strips
Paper IIa quotes σ0 = 0.30 mm for all chambers and both views "from the beam measurement at normal incidence", which is item 5.
The X arms with the across-strip term bound the spread by the strip box w²/12, and they ran with w = 0.55 mm. We reran the three SPS
fields on lxplus (condor 4883146, 36 jobs, all exit 0, no retries; code 646a530): X and Y with w = 0.486 mm, and X again with w = 0.55 mm
on the same code. The same 800 events per view were selected. `rerun_w486.py` → `results/fc_headon_w486.json`.

| SPS field | model | October (0.55) | today's code, 0.55 | today's code, 0.486 |
|---|---|---|---|---|
| 243 V/cm | σ0 common, production X (prod_c) | 0.295 | 0.337 | 0.337 |
| | σ0 common, X with the across-strip term (c_all) | 0.295 | 0.333 | 0.337 |
| | σ0 X with the term (free) | 0.296 | 0.303 | 0.309 |
| 156 V/cm | prod_c | 0.287 | 0.342 | 0.342 |
| | c_all | 0.289 | 0.320 | 0.323 |
| | free X | 0.232 | 0.337 | 0.341 |
| 96 V/cm | prod_c | 0.303 | 0.327 | 0.327 |
| | c_all | 0.278 | 0.310 | 0.313 |
| | free X | 0.295 | 0.294 | 0.301 |

**The strip width does not matter.** Going from 0.55 to 0.486 mm on the same code moves the common σ0 by 0 to +0.005 mm and σ0 of X
with the term by +0.004 to +0.007 mm. The production arms do not use the box. The χ² gain of the across-strip term falls from 0.8–1.2 %
to 0.5–0.8 %. So the geometry leaves the quoted 0.30 mm unchanged.

**The code does matter, and this is not understood yet.** On today's code the same arms give a common σ0 of 0.31 to 0.34 mm, against
0.28 to 0.30 in October. The events are the same. The reference fit of each event now places t0 on a different 60 ns sample in about
half of the events (quartiles of the shift −60 and +60 to +555 ns on X), at the same χ² (median ratio 1.000). The grid re-optimises t0
only within ±5 ns, and σ0 trades with Dp through the drift time, so the t0 label moves σ0 (Dp_y falls from 0.0075 to 0.005). The
±0.02 mm quoted for σ0 therefore does not include the choice of t0 on head-on tracks. The production value 0.30 mm is not changed by this.

## Resolution 2026-12-17: the change is the fitter, and σ0 is only defined together with t0

### Summary
The October and December values differ because the outer fitter changed. Commit 3597bcc9 (2026-10-28) made the
Levenberg-Marquardt fitter (`FITTER = 'lm'`) the default in place of Nelder-Mead (`'nm'`). The new fitter keeps t0
within ±180 ns of its start (`LM_T0_RANGE`). On SPS head-on tracks, which have no trigger pin, the χ² keeps falling
as t0 moves earlier than the start of the charge column. Nelder-Mead follows that slope a long way. The LM fitter stops
at its ±180 ns guard. An earlier t0 gives the charge more drift time and therefore more diffusion, so the fit needs a
smaller σ0. This is why October found 0.28–0.30 mm and December 0.31–0.34 mm on the same events.

Neither fitter gives a physical t0. The earlier t0 is bought with empty depth bins next to the mesh, and a beam track
that crosses the whole gap always ionises there. When t0 is placed at the start of the charge column, chamber E in the
beam gives σ0 = 0.35 ± 0.01 mm at all three fields. On the bench, with t0 pinned at the measured trigger latency (as
the bench pass does), the five chambers give 0.17 to 0.32 mm, 0.26 on average, and chamber E gives 0.32 mm. The
production constant 0.30 mm sits inside this range. No production product needs to be redone for this, but the
uncertainty of σ0 is larger than the ±0.02 mm quoted in item 5.

### 1. Which commit
The October head-on grid ran from the code snapshot `/eos/experiment/ntof/data/x17/cosmic_bench/x17rerun/followups/fc/code1`.
Every `wft/` and `common/` file in it is identical to git at cef45df1 (the commit of the October results). The
December rerun used 646a530.

`ref_t0_probe.py` runs only the reference fit of `fc_headon_grid.py` (REF hyper point, free t0) with the `wft` of a
given commit (git worktrees, nothing in the main checkout changed). We ran it on the first 40 selected events of the
243 V/cm field (80 planes) and compared t0 with the t0 stored in the October and December grid outputs.

| code | fitter | t0 equal (within 2 ns) to October | to December |
|---|---|---|---|
| cef45df1 (October) | nm | 80 / 80 | 13 / 80 |
| 7fae55b2 (parent of 3597bcc9) | nm | 80 / 80 | 13 / 80 |
| 3597bcc9 | lm | 13 / 80 | 80 / 80 |
| 646a530 (December) | lm | 13 / 80 | 80 / 80 |
| 646a530 with `WFT_DIAG=model.FITTER=nm` | nm | 80 / 80 | 13 / 80 |

So the whole change comes from 3597bcc9, and within it from the choice of fitter. Nothing else in `wft/` between
October and December moves the head-on reference fit. The strip width (0.55 or 0.486 mm) does not matter either
(addendum above).

### 2. Is t0 degenerate?
t0 is not flat, but on SPS head-on tracks it has no minimum where it should have one.

- **The late side is a wall.** With σ0 = 0.30 mm and Dp = 0.005 (Magboltz for the SPS gas), moving t0 80 ns later
  than the leading edge raises χ² by about 800 (X) to 1000 (Y) on the median plane. Here the leading edge ("lead") is
  the earliest 30 % constant-fraction crossing among the strips above 8σ, which is the estimator of the bench latency
  (`wft.calibrate.measure_latency`).
- **The early side keeps falling.** Moving t0 600 ns earlier than the lead lowers χ² by about 110 (X) and 230 (Y) on
  the median plane. The χ² per plane is about 1700 for 441 degrees of freedom.
- **The early t0 empties the first depth bins.** At t0 = lead, bin 0 carries charge on 94 % (X) and 90 % (Y) of the
  planes. At lead − 80 ns this falls to 54 % and 64 %. At lead − 600 ns the first charged bin is bin 8 (X) and bin 4 (Y)
  on the median plane, so the model then says that the first 5 to 10 mm of gas next to the mesh were not ionised. This
  cannot be true for a beam track that crosses the gap. The fit uses the empty bins only to widen the footprint with
  diffusion. (`column_start_probe.py`, 80 planes per view at 243 V/cm.)

The two fitters handle this slope differently (all 800 planes per view and field, `fc_headon_t0scan.py`):

| field | view | LM t0 at its −180 ns guard | NM t0 more than 180 ns before its start | NM t0 − start, 5th percentile | Σχ² NM / LM |
|---|---|---|---|---|---|
| 243 V/cm | X / Y | 57 % / 41 % | 39 % / 30 % | −1960 / −1191 ns | 0.853 / 0.843 |
| 156 V/cm | X / Y | 47 % / 36 % | 33 % / 27 % | −1587 / −1198 ns | 0.836 / 0.872 |
| 96 V/cm | X / Y | 42 % / 34 % | 26 % / 21 % | −1629 / −976 ns | 0.896 / 0.870 |

So Nelder-Mead finds a lower χ² (by 10–16 % in total) by walking t0 up to 2 µs before the start of the column. The LM
fitter is stopped by its guard on 34–57 % of the planes. Neither is a coding error: both are local searches on a
surface whose minimum is unphysical. Which basin each one reaches decides σ0.

`fc_headon_t0scan.py` (condor 4883221, 48 jobs, all exit 0, no retries; code 529b9a7 + the new scripts) evaluates the
same σ0 × Dp × D grid as `fc_headon_grid.py` at each fitter's own reference point and at fixed t0 = lead + δ.
`t0scan_analysis.py` → `results/fc_headon_t0scan.json`. The grid at each fitter's point reproduces both earlier runs.
The common σ0 of the production X model (prod_c) is 0.294 / 0.287 / 0.301 mm at the NM point (October: 0.295 / 0.287 /
0.303) and 0.337 / 0.341 / 0.326 mm at the LM point (December: 0.337 / 0.342 / 0.327), for 243 / 156 / 96 V/cm.

| t0 used | 243 V/cm | 156 V/cm | 96 V/cm |
|---|---|---|---|
| NM fit (October) | 0.298 ± 0.008 | 0.292 ± 0.009 | 0.281 ± 0.005 |
| LM fit (December) | 0.337 ± 0.016 | 0.323 ± 0.010 | 0.313 ± 0.010 |
| lead − 300 ns | 0.313 ± 0.016 | 0.290 ± 0.023 | 0.284 ± 0.019 |
| lead − 100 ns | 0.334 ± 0.010 | 0.350 ± 0.016 | 0.338 ± 0.016 |
| lead − 40 ns | 0.344 ± 0.012 | 0.357 ± 0.015 | 0.343 ± 0.013 |
| lead | 0.350 ± 0.011 | 0.362 ± 0.013 | 0.348 ± 0.011 |
| lead + 20 ns | 0.355 ± 0.013 | 0.373 ± 0.011 | 0.358 ± 0.011 |

(Common σ0 of the physical model c_all, in mm, with the event-bootstrap error. The prod_c values are 0.00–0.03 mm
higher, the same pattern. Dp in the best c_all point moves from 0.0075 to 0.005 between lead − 140 and lead − 100 ns on
two fields, which makes the steps there.)

On the bench the t0 question has an answer, because the bench trigger fixes t0. `bench_pinned_sigma0.py` (condor
4883219, 5 jobs, all exit 0) fits the same head-on planes as the October bench arms (|tan| < 0.05, peak ≤ 3500 ADC) with
t0 at the pass-1 bundle's latency `t0_abs` (C − 10 ns · ftst), and scans σ0 × Dp at t0 = pin + δ, δ from −100 to
+100 ns. The summed χ² is lowest at δ = 0 on eight of the ten views and at δ = −20 ns on the other two. So on the bench
the latency and the χ² agree, as ws_t0 found. The bench has a short window (24 depth bins), which closes the early
side as well.

| chamber (bench name) | planes X / Y | σ0 X | σ0 Y | one σ0 | dσ0 / 10 ns of t0 |
|---|---|---|---|---|---|
| A (det3) | 171 / 286 | 0.291 ± 0.010 | 0.260 ± 0.010 | 0.275 ± 0.007 | +0.010 |
| B (det2) | 146 / 222 | 0.202 ± 0.015 | 0.241 ± 0.016 | 0.218 ± 0.013 | +0.013 |
| C (det6) | 49 / 121 | 0.120 ± 0.022 | 0.226 ± 0.047 | 0.171 ± 0.030 | +0.009 |
| D (det7) | 29 / 111 | 0.353 ± 0.036 | 0.309 ± 0.021 | 0.324 ± 0.018 | +0.008 |
| E (det4) | 160 / 238 | 0.334 ± 0.018 | 0.306 ± 0.009 | 0.316 ± 0.008 | +0.006 |

(t0 at the pin, Dp fixed at each bundle's value. The spread between chambers, rms 0.07 mm, is larger than the
statistical errors. Chamber C's X view rests on 49 planes.)

The answer to the question is therefore: t0 and σ0 are degenerate on head-on tracks to the extent that nothing but
diffusion fixes t0. On the bench, moving t0 by 10 ns moves σ0 by 0.006 to 0.013 mm. On the SPS beam data, with the much
smaller diffusion of the SPS gas, the slope near the column start is 0.001 to 0.002 mm per 10 ns, but a fitter can move
t0 by hundreds of ns there. Neither the October nor the December value is a measurement of σ0 at a defined t0. The
±0.02 mm of item 5 is a statistical error only.

### 3. Consequences for the production products
- **σ0 is a fixed input of every production pass.** All pass-1 bench bundles carry `sigma_p0_x = sigma_p0_y = 0.30`
  (`docs/PARAMETERS.md` §2; the det3 bundle checked). The SPS pass uses chamber E's bundle, so also 0.30. n_TOF bundles
  inherit it. No pass fits σ0.
- **Bench pass 1** (code 6a0bb1f, 2026-10-30) already ran with the LM fitter, and with t0 pinned (prior σ 0.05 ns). The
  ±180 ns guard does nothing under the pin, and the LM fleet gate (`algo_review/REPORT_LM.md`) showed the same angles as
  Nelder-Mead on pinned bundles. So the fitter change does not touch the bench products. The only question is whether
  0.30 is the right constant. The pinned bench fits above prefer 0.17–0.32 mm. The item 6 arms (pinned t0, `results/fc_trade.json`)
  show what that costs. Between σ0 = 0.24 and 0.31 mm, s68 changes by 0.00–0.08° (E X 0.08°, the others ≤ 0.05°) and
  the angle scale by 0–4 % (D X 4 %). The kw calibration absorbs the scale, since w0 and kw were measured with the same σ0. So bench angles are
  consistent as produced.
- **SPS pass 1** runs with free t0 (the bench latency is dropped in `sps_reco`) and the LM fitter from the start. It is
  consistent with itself, because it was never mixed with Nelder-Mead fits. On head-on planes the guard decides t0, as
  here. Angles do not depend on the t0 label (REPORT_LM.md: same angle when t0 hops one bin). A position taken at the
  mesh, p0, moves by w · Δt0 when t0 moves. On the reference fits of this study the October and December p0 differ by
  a median 0.03–0.07 mm on X and 0.005–0.006 mm on Y (the three fields). We have not checked whether an SPS position residual quoted in the papers
  uses p0 at the mesh or a position at a fixed plane.
- **n_TOF passes 1 and 2** pin t0 per trigger class with a prior of σ 15 ns, and run the LM fitter. A prior of 15 ns
  costs 16 χ² units for one 60 ns bin. On SPS head-on planes the χ² gain from moving t0 earlier is of that size per bin
  (110–230 over 600 ns on the median plane). So the pin may not hold t0 on every n_TOF plane. This is the known
  t0 relabelling (`rerun/ntof/NTOF_PASS_PLAN_2026-11-02.md` R13) and was not quantified here.
- Nothing has to be reprocessed for this finding. If Dylan wants σ0 changed in the bundles, the cost is a new pass.
  The item 6 arms suggest that the angles would not change beyond the kw recalibration.

### 4. What Paper IIa should quote
The forward model needs σ0 only as the width of the charge at the moment it lands. That width is defined together with
the time origin, so σ0 has to be quoted at the t0 convention the reconstruction uses. The bench pass pins t0 at the
trigger latency, and the latency agrees with the χ² on the bench. At that convention the five chambers give 0.17–0.32 mm
(mean 0.26, rms 0.07). Chamber E in the beam, with t0 at the start of the charge column, gives 0.35 ± 0.01 mm. The value
0.30 mm used in production lies between the two. We propose to keep 0.30 mm and to quote it as 0.30 ± 0.05 mm, where
±0.05 mm covers the bench mean and the beam value. The spread between chambers is larger than this, and C and B sit
below the band.

Proposed wording for §4 (replaces the first sentence of item "Footprint and diffusion"; not edited in the paper):

> $\sigma_0 = 0.30$\,mm for all chambers and both views. On tracks at normal incidence $\sigma_0$ cannot be separated
> from the time origin: an earlier $t_0$ gives the charge more drift time and therefore more diffusion, and the fit
> then needs a smaller $\sigma_0$. We therefore measure $\sigma_0$ with $t_0$ fixed. On the bench, with $t_0$ fixed by
> the trigger latency, the five chambers give 0.17 to 0.32\,mm. In the beam, with $t_0$ at the start of the charge
> column, chamber~E gives 0.35\,mm. We use 0.30\,mm with an uncertainty of 0.05\,mm. Moving $t_0$ by 10\,ns moves
> $\sigma_0$ by 0.006 to 0.013\,mm on the bench. A change of $\sigma_0$ by 0.07\,mm changes the angle scale by up to
> 4\,\%, which the angle calibration $k_w$ absorbs, and the angular resolution by at most 0.08°.

`docs/PARAMETERS.md` (σ0 row, source column) should then say "fixed; bench at the latency 0.17–0.32, beam at the
column start 0.35 (FC 2026-12-17)". It was not changed here.

### Limits
- The beam value rests on one chamber (E), one run (run_71) and the SPS gas. It is 0.03 mm above chamber E's own bench
  value at the latency. We cannot say whether the gas, the field or the choice of the column start makes that difference.
- The column start is defined through the leading edge, at δ = −40 to 0 ns, where bin 0 carries charge on 81–94 % of
  the planes. A choice between −100 and +20 ns moves the beam value between 0.334 and 0.373 mm.
- Dp is on a grid of 0.0025 (SPS) and 7.5–12.5 % steps (bench), and σ0 trades with it. On the bench, freeing Dp moves
  σ0 by up to 0.11 mm on single views (C, X). The bench numbers above use each bundle's Dp, as the pass does.
- The chamber-to-chamber spread on the bench (0.17–0.32) is not explained. The C and D samples are small (49 and 29 X
  planes). This was already the "bench below SPS, unexplained" risk of item 5. Compared with the October free-t0 bench
  arms (prod_c 0.19–0.26 mm, Dp free), the values at the latency are higher by 0.03–0.08 mm on A, B, D and E and lower
  by 0.05 mm on C.
- The SPS scan stops at lead − 300 ns. Half the planes have their χ² minimum at that edge, so the "profile" rows of
  `results/fc_headon_t0scan.json` are not a global profile and are not used above.

Outputs: EOS `/eos/experiment/ntof/data/x17/cosmic_bench/x17rerun/followups/fc/headon_t0scan_2026-12-17/` (48 SPS
pickles, `bench_pinned/bench_det*.pkl`); submit files `lxplus:~/x17rerun/fc_t0scan/`; local copy
`$WORK_DATA/sigma0_t0/` on the desktop (scratch, to delete). Ops page run `x17/fc_t0scan`.

## Files
Scripts: fc_headon_grid.py, analyse_fc_headon.py, common_sigma0.py, stackup_induction.py, fc_arm.py, make_fc_dag.py,
trade_analysis.py, make_fc_figures.py; 2026-12-17: ref_t0_probe.py (bisection), column_start_probe.py,
fc_headon_t0scan.py, bench_pinned_sigma0.py, t0scan_analysis.py.
Results: results/{fc_headon,common_sigma0,stackup_induction,fc_trade,fc_headon_w486,fc_headon_t0scan}.json.
Figures (force-added; captions in figures/captions.txt): fc_sigma0_xy, fc_sigma0_profiles, stackup_mechanisms,
fc_trade_response, fc_trade_sigma, fc_trade_arms. EOS `/eos/user/d/dneff/x17rerun/followups/fc/{trade,headon}/`,
mirror `~/x17/cosmic_bench/model_audit/fc/`.
