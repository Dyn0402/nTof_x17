# Parameters of the reconstruction and the bench/SPS analysis

What every model and analysis parameter means, where it is set, and where it is used. These are the values of the from-scratch
pass (`Analysis_pass1`, code `6a0bb1f`; the 01–04 stages `b5a29af`; SPS run71 `a72b889`). When a value changes, change this file in the same commit.

**Detector description changed on 2026-12-14.** The readout board (0.53 mm), the insulator under the resistive strips (53 µm effective) and the mesh (Asada MS-400/19, calendered to 23 µm) changed in our description. On 2026-12-16 the resistive strips followed: 486 µm wide on a 780 µm pitch, the pad pitch, with the gaps over the pad centres (was 550 on 800 µm). The reconstruction reads none of these numbers, so no value in this file changes. The shipped response kernels (70.5 µm insulator, 2 MΩ/□) are inputs of simulations only; no sheet-resistance value is decided for the papers. What changed in which simulation: `docs/detector_spec/CHANGES_2026-12-14.md`. What is decided, stated or still open about the detector, from primary sources: `docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md`, the reference since 2026-12-17.

**Where parameters live**, from the most physical to the most procedural:

| layer | file | per |
|---|---|---|
| physics inputs, measured outside the reconstruction | `rerun/calib/physics_inputs.json` | chamber |
| calibration bundle (`bundle.json` + `arrays.npz`) | `<row>/wft/calib_bundle/`; class `wft/calib.py:CalibrationBundle` | chamber × run condition (golden), row (vrefit) |
| pass registry: which row inherits what | `rerun/pass_registry.csv` (`rerun/make_registry.py`), `rerun/sps_registry.csv` | row |
| algorithm constants (no per-row values) | top of `wft/reco.py`, `wft/model.py`, `wft/seed.py`, `wft/compat.py` | global |
| stage arguments (alignment, efficiency, angles) | `mx_june_wft/01–04_*.py`, `cosmic_bench_analysis/cosmic_micro_tpc_analysis.py` | global |

Frame: detector-local x/y from the strip maps (pitch 0.78 mm, plate 0–400 mm), z = drift depth from the mesh. +y is up
(`COORDINATES.md`).

Storage: the analysis outputs that were under `/eos/user/d/dneff/x17rerun/` and `/eos/user/d/dneff/x17/` moved to the n_TOF EOS area
(`/eos/experiment/ntof/data/x17/cosmic_bench/x17rerun/`, `.../analysis/`) on 2026-10-31. The old paths are FUSE symlinks but are
not readable through `root://eosuser`; use the new paths with `root://eosexperiment.cern.ch` (`rerun/EOS_MOVE_2026-10-31.md`).

---

## 1 · What the fit measures per event and view

Each view (x, y) of an event is fitted independently. The model is a **straight line of charge**. Charge arriving at time t0 + u comes from transverse position

  p(u) = p0 + w · u

for drift time u after t0. The free parameters are p0, w and t0, and the charge in each of K depth bins of 60 ns (a linear sub-problem, solved exactly for each (p0, w, t0)).

| column | meaning | unit |
|---|---|---|
| `p0` | track position **at the mesh** (the first-arriving end of the column), not the charge centroid | mm |
| `w` | transverse speed of the arriving charge along the strips | mm/ns |
| `t0` | arrival time of the charge from the mesh | ns |
| `tan_theta` | track slope, from w through the angle mapping (§3), with the bow applied | – |
| `q_sum` | total fitted charge | ADC units |
| `q_u50`, `q_u90` | drift time after t0 by which 50 / 90 % of the charge has arrived | ns |
| `q_uend` | last depth bin above 5 % of the profile peak: the **column duration** | ns |
| `chi2`, `dof` | over every sample of every strip in the window (so χ²/dof is large and grows with signal) | – |
| `p0_err`, `w_err`, `t0_err`, `tan_err` | 1-D curvature errors; `tan_err` includes the per-chamber `tan_floor` | |
| `n_strips` / `n_seed` / `n_dropped` | strips in the fit window / in the seed cluster / in competing clusters | |
| `n_flagged_strips`, `n_band_strips`, `n_sat_strips` | of `n_strips`: dead/hot wildcards, noise-band strips (censored), strips reaching the ADC rail | |
| `ok` | a fit was made | bool |
| `quality_ok` | χ²/dof ≤ `CHI2DOF_REL` (5) × the median of this view over this table (§5) | bool |
| `slope_reliable` | \|tan\| ≥ `TAN_MIN_SLOPE` (0.08); below that the timing carries no slope information | bool |
| `isochronous` | the column arrives all at once (head-on): angle poorly constrained | bool |
| `x_bow_h`, `y_bow_h` | the chamber bow's mesh height at this track (§3.3); the position at the nominal plane is p0 − tan · h | mm |
| `n_tracks`, `n_splits`, `n_candidates` | multi-track bookkeeping (`wft/MULTITRACK_*.md`, `wft/TWO_TRACK_FIT_2026-09-16.md`) | |
| `timestamp`, `acq_tag` | DREAM timestamp and acquisition, for v(t) | |
| SPS only: `ref_x`, `ref_y` | det4's **own** charge centroid over its seed window, **not** an external reference (§8) | mm |

---

## 2 · The forward model (footprint and electronics): `hyper` and friends

Charge drifting for a time u lands with a Gaussian footprint, then spreads along the resistive strips:

  σ²(u) = σ0² + Dp² · u + (w · 60 ns)²/12  then, on Y only, σ² += 2 · rc_D_y · s   (s = time since landing; the middle
  term is the track's own extent within one 60 ns depth bin)

and every increment of charge on a strip is seen through the electronics template (`wft/model.py:build_matrix_rc`).

| parameter | where | value (pass 1) | meaning | source |
|---|---|---|---|---|
| `sigma_p0` (σ0) | `hyper` | 0.30 mm, both views, all chambers (fixed, not fitted) | prompt footprint: the effective width of the charge at the start of the first 60 ns sample. Not the avalanche (~0.025 mm) or the static induction through the 53 µm insulator (0.05 mm). On X it is the image of the resistive strips, each over the border of two pad columns (Gaussian-equivalent 0.26–0.34 mm if charge landing in a gap stays there, 0.32–0.44 mm if it moves to the strip; `papers/paper2/hits_daq/coupling`, technical report §2.6); on Y the spread along the resistive strip within the first sample (σ²=2·rc_D_y·60 ns: 0.16–0.29 mm), shared with rc_D_y | fixed input; defined only together with t0: bench at the latency (t0 pinned) A 0.275, B 0.218, C 0.171, D 0.324, E 0.316; beam (E, run_71) at the column start 0.35 ± 0.01 (FC 2026-12-17, `fc_sigma0_trade/REPORT.md` §Resolution; Paper II update WS5 2026-12-21) |
| `Dp` | `hyper` | det2 0.025, det3 0.023, det4 0.020, det6 0.018, det7 0.0225 mm/√ns | transverse drift diffusion (Dp² = D_T² v) | unsaturated head-on stack; agrees with Magboltz on det3/det4 |
| `rc_D_y` | `hyper` | det2 5.1e-4, det3 3.8e-4, det6 4.6e-4, det7 6.8e-4 mm²/ns; det4 2.2e-4 (stated, H4) | RC spreading along the resistive strips (Y view) | fitted in the calibration (DRC node, pinned t0, unsaturated planes) |
| `rc_D_x` | `hyper` | 0 | the same across the strips: none | physics |
| `rc_tmpl` | `hyper` | 1 (= 'x') | the X-derived electronics template drives both views (Y's own carries RC undershoot) | TEMPLATE_STUDY T14/T15 |
| template (`grid`, `tmpl`) | `arrays.npz` | measured per chamber | electronics impulse response | `measure_templates` on the calibration cache |
| `gain` | `arrays.npz` | 1.0 everywhere | per-channel gain | no gain map (GA: not needed) |
| `t0_abs`, `t0_prior_sigma` | bundle | t0 = C − 10 ns · ftst; σ 0.05 ns | **pinned** trigger latency: t0 is fixed by the scintillator trigger up to the 10 ns ftst clock phase | `measure_latency` (det3 C = 318.6 X / 326.5 Y ns). **Bench only**: dropped on transfer to SPS / n_TOF |
| `sat_adc` | bundle | 3550 ADC | the ADC rail. Saturation uses the locked simple model (K1–K9) | `rerun/calib/saturation/DECISION_2026-10-29.md` |
| `n_depth_bins` (K) | bundle / registry | bench 24 (30 at drift ≤ 500 V); SPS 50–57 | number of 60 ns depth bins: the longest column the fit can represent | registry rule; SPS K from v_span + 15 bins |
| `sample_ns`, `depth_subdiv` | bundle | 60 ns, 1 | DREAM sampling period; depth bins per sample (3 = the 20 ns grid, not adopted) | |
| `pitch_mm` | bundle | 0.78 | strip pitch | |
| `share_mode` | bundle | 'delay' | legacy sharing-kernel switch; inactive when `rc_D_y` is set (the physical RC kernel replaces c1/c2/kY/τ_s/σ_s) | |
| `dead` | bundle | e.g. det3 x [307, 398, 400], y [510] | no signal rate: **censored** (unknown charge, not zero), and the seeder bridges them | `rerun/channel_layer/` census + shorts |
| `hot` | bundle | mostly empty | signal-carrying noisy channels: kept in the fit with noise ×10 (`HOT_NOISE_INFLATION`), never seeded on | |

**Recorded tension, not a change (2026-11-09, `papers/paper2/hits_daq/REVIEW_COUPLING_2026-11-09.md`):** the depth-resolved
stacks of near-normal det3 tracks (`hits_daq/coupling/depth_ratio.py`) grow in lateral width at a rate that prefers `Dp` ≈ 0.021
(D_T ≈ 350 µm/√cm) over the pass's 0.023, and the same-time footprint at the mesh is wider on X (Gaussian-equivalent 0.33–0.37 mm)
than on Y (narrower than 0.28 mm, with a flat same-time floor of ~10 % on the far neighbour). One `sigma_p0` for both views is a
compromise. The pass is unchanged; the kw angle calibration absorbs the angle-scale part.

**SPS rows carry the bench `Dp` (found 2026-11-18, not changed):** every SPS pass row is fitted with chamber E's bench
`Dp` = 0.020. For the wet Ar/CO2/iso of run57/59 (93/5/2, `docs/GAS_MIXTURES.md`) Magboltz gives **0.0049–0.0054** per row
(`sps_resim.gas_dp`: D_T 169–179 µm/√cm at the gas-fit composition, times √v with the row's own v of 7.5–10.1 µm/ns; the old
95/3/2 grid gave 0.0055–0.0060, used as 0.006 until 2026-11-20). Refitted at the row's value, 74–83 % of planes have a lower
χ² than at 0.020 and the inclined-view slope moves by 1.6 % (191 V/cm) and 0.65 % (243 V/cm); at 0.006 it was 75–82 % and
1.4 / 0.6 % (`papers/paper2/hits_daq/sps_dp_scan.py`, `SPS_EXCESS_2026-11-18.md`). The CF4 rows were not checked.

The old copy-amplitude parameters (`c1`, `c2`, `kY`, `tau_s`, `sigma_s`) are retired. A bundle that still has them must have c2 < c1
(`wft.calib.check_kernel_ordering`), and on an r06 bundle the ratio is in `c2_over_c1` (read it with `wft.calib.effective_c2`).

---

## 3 · From w to an angle: `v_drift`, `w0`, `kw`, the bow

### 3.1 The constant mapping

  tan θ = (w · 1000 − w0) / (kw · v)        (w in mm/ns, w0 in µm/ns, v in µm/ns)

**Sign (bench), pinned to external facts:** tan θ = +d(strip coordinate)/dz_up in both views. The facts: M3's z points up
(ray files `Z_Up` = 1302 mm on the top plane L0, `Z_Down` = 24 mm; cosmic muons go down) and the alignment maps positions
and M3 tangents with the same rotation and handedness. On pass 1, w rises with the M3 tangent (corr > 0, kw > 0) on
245 of 247 (row, view) pairs with ≥ 200 planes, both slots; the two exceptions are det2 6-17 (half-dead X, broken angles,
excluded). So charge that arrives later comes from higher up: the readout board is down and electrons drift down onto the
mesh (`rerun/paper1_charge/report.html`, first stated in `rerun/model_audit/followups/fb_bow_maps/REPORT.md` "Sign").
**SPS:** not pinned. Normal-incidence positions are blind to it and a yaw enters the position alignment only through
cos φ (`DET4_URW_MAPPING_2026-08-01.md`), so no existing measurement fixes the sign of an SPS tangent; only |tan| is used.

| parameter | per | meaning |
|---|---|---|
| `v_drift` (v) | golden row: the chamber's input; own-v rows: their own | drift velocity. Golden rows carry the **input**, the timing v = gap / column duration (`physics_inputs.json`: det2 39.3, det3 35.8, det4 33.0, det6 24.17, det7 36.8 µm/ns). Own-v rows (registry `refit = v`) carry v_golden × the mean of their two measured kw (`set_w0kw --fold-kw`, e.g. det6 6-26 longer_run 24.17 × 0.824 = 19.9). Rows with `refit = none` take their `calib_key`'s |
| `w0` | row × view | **tilt**: the transverse speed of a perpendicular track (drift field or mount not exactly along z). A pure offset in angle |
| `kw` | row × view | **scale**: multiplies v, measured on each row against the M3 reference angles. After the fold, an own-v row's kw is the X/Y split around 1 (0.96–1.04); a golden row's kw is unfolded (0.93–1.08, in both directions; X/Y: det3 1.037/1.015, det2 0.980/0.978, det6 1.075/1.080, det7 1.000/1.009, det4 0.933/0.961) |

**Why both v and kw.** For the angle they are degenerate: only kw · v enters. They are kept apart because they do different jobs:
- **v sets the reconstruction's windows.** The fit itself works in time (w in mm/ns, depth bins in ns), so v only sizes things inside the reconstruction:
  - the plausible column length 30 mm / v (`wft.reco.u_window`, 0.30–1.60 × that);
  - the position lever arm 15 mm / v;
  - the start guess for w;
  - the registry's K.
- **kw is the angle scale measured against M3.** It absorbs two things:
  - the row's real drift velocity relative to the bundle's v: drift field, or gas exchange in a night;
  - on golden rows, mostly the error of the gap in the timing v. The timing v is gap / column duration with the timing-free gap of `physics_inputs.json` (det3 28.08, det2 31.12, det4 30.48, det7 29.44 mm; det6 28 mm adopted, not measured). kw · v is Paper I's angle-scale velocity, so kw ≈ (angle-scale v × T) / gap, the ratio of Paper I's velocity-times-duration gap to the input gap (det3 1.011, det2 1.011, det6 1.051, det7 0.998, det4 0.969; `rerun/paper1_gap/audit/gaps_all/gaps_summary.csv`). The golden kw (0.93–1.08, mean of X/Y det3 1.026, det2 0.979, det6 1.078, det7 1.005, det4 0.947) follows that ratio (correlation 0.93 over the five chambers); a remainder of up to 3 % (det2 −3 %, det6 +3 %) is not traced. The bench angle does not depend on the gap, since kw · v is measured against M3 (Paper II update WS5, 2026-12-21).

**How the pass uses them (vrefit, `make_pass_dag.py vrefit --keep-v`).**
1. Reconstruct 8000 events with the golden bundle.
2. Measure w0 and kw on them against M3.
3. **Fold** the mean kw into v (v_row = v_golden × mean kw).
4. Reconstruct the row with that bundle.

So every own-v row is reconstructed with its own effective drift velocity, and its windows match its column. Before the fold, the measured
kw is the ratio to the golden v (det3 drift scan 0.06–1.09 against field; det6 6-26 night 1.08 → 0.73 as the gas changed). The
provenance keeps both (`kw_folded_into_v`: v_was, kw_mean), and `w0kw.json` lists the unfolded `kw` next to `kw_folded`.

**What remains:**
- v drifting *within* a row: one v per row in the tables. On the 6-26 night v **rises** with clock time in both det6 (17.3 → 31.5 µm/ns, +20 % inside the
  golden long_run) and det7 (+24 %, +4 % inside long_run), the same time-shape (the gas). Post-correction `r(t) = v_rel` per event, applied as v → v·r(t)
  in the angle mapping: `rerun/vt_within_rows/` (det6/det7 6-26 only; corrected tables in `/eos/experiment/ntof/data/x17/cosmic_bench/x17rerun/vt_correction/`).
- The low-field rows, whose column overruns the 32-sample window whatever v is (100 V, stated limitation).
- `refit = none` rows, which inherit their `calib_key`'s folded v.

| also | meaning |
|---|---|
| `tan_floor` | per-view model floor of the per-event angle error (det3 0.0185 X / 0.0163 Y in tan, ≈ 1°); enters `tan_err` |
| `angle_map`, `v_map` | position- and time-dependent mappings: present in the bundle class, **empty in pass 1** (FA's v(x,y) not adopted). v(t) is applied to the tables afterwards, not in the bundle: per row `vt_map.json` = the `v_map['t']` block (`t_h` = hours since 2026-06-26 00:00 from acq_tag stem + DREAM timestamp × 10 ns, `v_rel`), `rerun/vt_within_rows/`. Every row: `rerun/vt_all/` (`VT_PLAN_2026-10-30.md`), clock hours since **2026-06-01** 00:00 (stated in each file) |
| n_TOF v(t) on stage 3 (`v_t`, `<col>_vt`, `in_acceptance_vt`, `gated_vt`) | (acquisition, arm, trigger class) | table-level drift-velocity correction, no rerun (Dylan 2026-11-17). `v_t` = `v_fit` of `vt_smooth.parquet` (EOS `Analysis_pass1/vt_table/`; smooth spline + water + mixer T, a TIMING v = the bundle's gap / column duration, gap 28.08 / 28.0 / 29.44 mm for A / C / D, `vt_table.GAP`; not 30 mm). `tan{x,y}_vt = tan{x,y} · v_drift_um_ns / (κ_{x,y} · v_t)`; every angle-derived column has a `_vt` twin from build_tracks' own functions; positions at the mesh have none. **κ = v_angle / v_t**, per chamber and view, from the A–C cosmic line on ~240 beam-off sub-runs with the slope fixed at 1 (free slope 0.84–0.97): A 0.968 x / 0.973 y, C 0.978 / 0.979, D 1 (no line). κ depends on the chamber distance (+2.1 % at 239.6 mm) and leaves out the bundle's `kw`, so the drift gap the data imply is κ · kw · gap (`rerun/ntof/pass2/distance/insitu_gaps.py`). `$X17_KAPPA_FILE` selects the fit; a fit made at another `W_STRIP` is refused. **Chamber distance:** `ntof_tracking/reco/geometry.py` `W_STRIP` (window face → strip plane; **default 35.1 mm since 2026-12-20** = 239.6 / 239.1 mm from the axis, n_TOF pass 2; `$X17_W_STRIP=30.1` = 234.6 / 234.1 mm, pass 1 and every product before it). `pass1_tracks.stage3_dir()` refuses tables whose sidecar `geometry.w_strip_mm` differs from it. Without κ the correction overshoots (run_149 C 1.04 → 0.98). Acceptance **true \|tan_vt\| < 0.5** (the 0.6 reco cut at frozen v reaches only ~0.52 true at the fastest times); B: `gated_vt` = `gated`. `tan`, `in_acceptance` (0.6) and `gated` stay on the frozen v. `rerun/ntof/stage3/vt_join.py`, `vt_score/vt_kappa.json`, `vt_score/report.html` |
| n_TOF analysis view (`stage3_pass1` = `$WORK_DATA/ntof_pass1/stage3_vt/`) | per sub-run table | what downstream reads (2026-11-20): stage-3 `<col>_vt` under the plain name `<col>` (`tanx`, `gated`, `target_y_mm`, ...), the frozen value as `<col>_frozen`; `tan_raw_x/y` = the v(t) tans (k = 1); beam-off sub-runs and run_104 stat090_0016 padded with null flash / stage-1 columns. `rerun/ntof/stage3/vt_view.py`; reader `sept26_prelim_analysis/pass1_tracks.py`; names `paths.STAGE3` (`X17_STAGE3`), `paths.RECO` (`X17_RECO`, `reco_pass1` = `reco_tree.py`, canonical stage 2 merged per sub-run and arm) |
| n_TOF in-situ angle map (`rerun/ntof/stage3/angle_map/angle_map_r3.json`, spline map r3, Dylan 2026-11-24) | chamber (A, C, D) × view, a smooth function of (`x_local`, `y_local`) | The map corrects the angle of every A, C and D track for the local distortion of its chamber. It describes the measured tan as t = (1 + s_p) t_true + a_p, so the corrected tan is t' = (t − a_p)/(1 + s_p). Here a_p is the tilt of view p and s_p is its relative scale. The tilt is the gradient of one potential (a_x = ∂φ/∂x, a_y = ∂φ/∂y), and φ is a cubic tensor B-spline with knots every 20 mm. Each view has its own scale, which is a cubic tensor B-spline with knots every 40 mm. A thin-plate penalty keeps the fields smooth, and its two strengths are chosen by 5-fold cross-validation over runs. A and C are fitted on the A–C cosmic lines only. D is fitted on the B–D cosmic lines together with the horizontal capsule pointing of the late beam tracks (25 mm cells, a systematic floor, and nuisance terms that are not applied). A position outside ±200 mm is moved to the edge, and each field is clamped to its 0.1–99.9 % range over the training lines. A track with no position is not corrected. The map is applied to the local tans by `rerun/ntof/stage3/map_view.py`, which recognises a spline file by `meta.model = "spline"` and evaluates it with `spline_map.py`. Then `gated` is recomputed (true \|tan\| < 0.5). The sidecar of each table records the map file, its md5 and its model. The map is fitted by `rerun/ntof/improve/spline_map_fit.py fit`, and `spline_map_fit.py heldout` gives its run-parity validation. The held-out width of clean cosmic lines is 15.7 / 16.5 (A), 18.2 / 22.0 (C) and 25.6 / 26.0 (D) × 10⁻³ in tan, against 24.0 / 21.8, 27.3 / 31.9 and 35.5 / 36.3 with no map. To refit after a new reconstruction pass, `rerun/ntof/improve/run_r3_chain.sh` rebuilds the lines, refits the map into a scratch file (`MAP_OUT`) and rebuilds the view. A refit never overwrites the committed file. The earlier cell map (`angle_map_r2.json`, 50 mm cells for A and C and 100 mm cells for D, `angle_map.py`, `bd_map.py`) still works through the same `map_view.py`. Study: `rerun/ntof/improve/reaudit/report.html` §2.2–2.3 |
| n_TOF pass-1 single-track resolution | arm × view × \|tan\| bin | against the run_149 A–C line (single gated track per chamber, lines within 60 mm): bias, σ (1.4826 MAD), tail (\|res\| > 0.15). A x 0.026–0.033, y 0.023–0.066; C x 0.028–0.042, y 0.032–0.079 (larger near normal). `rerun/ntof/stage3/resolution_line.py` → `resolution/resolution_pass1.csv`; used by `same_chamber_physics` on pass 1 |
| n_TOF stage-3 bow partner (`x/y_bow_a`, `x/y_bow_h`, `x/y_split_child`) | per candidate pair | since 2026-11-22 stage 3 recomputes every A/C/D paired candidate's tangent from its own (w, p0) pair with the bundle's bow block (`wft.reco.bow_pairs`; the reco re-mapped the two plane winners together, audit finding 21). `bow_a` = the v-independent tilt term, `bow_h` = the mesh height (not applied to positions: no pointing gain on run_145, audit 2.5). v(t) rescales only the speed part: tan_vt = (tan + a)·r − a. `rerun/ntof/stage3/ntof_stage3.py` (`bow_patch`), `vt_join.py` |
| n_TOF context columns (`t_since_flash_ns`, wall/plastic/coinc, `ntof_run`, `bunch`) | per trigger | from EVERY slim file of a sub-run (77 of 293 production sub-runs span two n_TOF runs; until 2026-11-22 only the first was read and 14.7 % of tracks had no time). Products: `$WORK_DATA/ntof_pass1/context_r2/{trigtime,slim,stage1}`; `bunch` is unique only with `ntof_run`. Beam-off = registry class `cosmic` (`pass1_tracks.cosmic_tags`), never a null time |
| n_TOF quality flags (`quality_join.py`) | per track | `amp_norm` = min over views of q_sum/n_strips ÷ that run and chamber's median (late ≥ 30 ms, wall, < 50 % censored). `d_faint` (D): amp_norm < 0.25 or x window ≥ 0.8 censored, **in `gated`**. `low_charge` (A/C ringing fits), **in `gated`** when a rule is chosen with `--low-charge`: `none` (default, all False); `q600` = min(x_q_sum, y_q_sum) < 600 ADC (usable on pass 1); `r28` (Dylan's rule of 2026-11-23) = the track fails the waveform test (min over views of `n_sig5` < 1), or it is before 8 ms and min q < 600 ADC (needs `n_sig5`, i.e. a reconstruction with the code of 2026-11-24 or later, and is meaningful with the ringing correction on). `b_box` (B): x_local −52…−44 mm, y_local −200…−160 mm, runs ≤ 132 (a noisy channel group makes fakes; in `gated` only with `--b-box-cut`). `d_hole` (D): 0 ≤ x_local ≤ 60 mm, a flag for the region where D's efficiency is 9–13 % of its neighbours for the whole campaign (never in `gated`; exclude it in D efficiency and shape analyses). Flags only: `t0_railed` (\|t0 − pin\| ≥ 175 ns), `xy_time_ok` (\|dtc\| ≤ n_TOF p98: A 151, C 296, D 535 ns; bench 197/456/726), `xy_balance_ok` (A/C, \|ln qx/qy − run median\| ≤ 4 σ(t)). `dca_source_mm` about `SOURCE_XZ_MM`. `gated_precut` keeps the gate before this step |
| n_TOF analysis view r4 (`stage3_r4/`, select with `X17_PASS1_VIEW=<path>`; 2026-12-26) | per sub-run table | Every column of the previous view (`stage3_vt`) with the same names, plus the columns of the next rows. Three things change. The coincidence flags are rebuilt. `gated` also requires `hv_ok` (A, C, D) and is redefined for B (below); the old gate is `gated_r3`. `ntof_run` is always filled, and the times of run_104/stat090_0016 are filled. Built by `rerun/ntof/pass2/r4/build.py` (columns in `trackcols.py`, calibration files in `cal/`, their md5 in the sidecar's `r4` block). `t_since_flash_ns` is on the n_TOF clock in the track tables and on the DREAM clock in the trigger list; they differ by 1e-4 of the time, so join on the event id |
| `hv_ok` (r4; `pass1_tracks.hv_ok(t_wall, arm)`) | per track, or (wall-clock time, chamber) | False while a drift or resistive voltage of A, C or D was not nominal: drift < 690 V or off, or resistive strips > 10 V from the set value, for ≥ 5 s (margins 2 s before, 5 s after). `cal/hv_exclude.csv`, from the HV log of all 543 sub-runs. In production the only loss with triggers is A, 2026-08-10 05:52:38–06:02:13. B is never excluded |
| Neutrons per pulse for absolute predictions | evaluated EAR2 flux of 2021 × 0.96 (E ≤ 0.1 eV) or × 0.98 (above); error 7 % thermal, 6 % to 10 keV, 8 % above. Not for predictions normalised to our own captures | `ear2_beam/flux.py`; evidence `rerun/ntof/holistic2/roles/protons/FINDINGS.txt` |
| Plastic response of the n_TOF bars (`ntof_calorimetry/scint_cal.py`, `scint_cal_tables/plastic_tube.csv`; 2026-12-29) | per bar and run period; **`run=` or `period=` is required** | mV = R F(k L / R), F(u) = u (1 + (u/s)^p)^(-q/p). `k` = small-signal gain [mV/MeV of light], `s`, `p`, `q` = compression of the photomultiplier at a fixed pulse height at the tube, `R` = fan-out factor (1 until 17 July 2026). Periods, with borders measured in the raw data: `none` 224345-354, `pre` 224450-467, `jul17` 224490-492, `jul18` 224493-505, `jul19` 224507-513, `prod` from 224516 (DREAM run_60 on), `beamoff` (same voltages without beam, C1 has 10 % less gain). Errors: energy scale 2.5 % common to all bars and periods; total 2.7-3.8 % at 3 MeV and 2.8-5.2 % at 7 MeV in production, 4-5 % without target; position of the bend 5 % (C1 10 %); `R` is only good to 2 % (A1), 5-9 % (A2 B1 B2 C2 D1 D2) and 15 % (C1) (`R_err`), because a law fixed at the tube describes the change of path only to that level. In run 224457 the bars A1, B2 and D2 are fitted as well by a straight line, so this run does not test their law. `none` has no check besides the line that sets its gain. C2 and D2 in production lie up to 4 % below the law above 300 mV (D2 mainly in the first 6 ms). Test: `ntof_calorimetry/test_scint_cal.py` (measured lines, `plastic_checks.csv`). Former curve: `X17_SCINT_CAL=old` or `scint_cal.use('old')`, with `edges.csv` instead of `edges_tube.csv` |
| Chamber B, beam runs (r4: `b_quality`, `b_clean`, `b_v_cathode`, `b_v_state`, `b_v_sd`, `b_tanx`, `b_tany`, `b_sig_tanx`, `b_sig_tany`, `b_since_recharge_s`, `b_miss_mm`) | per track of B, null for A, C, D | From role `bdrift` (round 2). The drift cathode of B was not connected; it was recharged by sparks and then discharged within minutes. The drift velocity is therefore known per pulse. `b_quality` is its class: I ≥ 24, II 14–24, III 8–14, IV 5–8, V < 5 µm/ns on the pointing scale (`b_v_state`; true velocity = `b_v_state`/0.958). **`gated` of B = class I–III and `b_clean`.** The old gate assumed 42.6 µm/ns and rejected about half of the good tracks (`gated_r3`). **`tanx`/`tany` of B stay null, as before; read `b_tanx`/`b_tany`**, the tangents corrected with the velocity of the pulse. The uncorrected tangent stays in `tan_raw_x/y_frozen`. `b_sig_*` is the error B adds to A's spread. Rows of B with a bad fit in one view or without a time have no class and are not gated. `b_clean` keeps only the first track of an event, so **`gated` never gives two tracks in B**; use `b_quality` with other cuts for that. Beam-off runs are not covered: there `gated` is the old gate and `b_quality` is null. `b_since_dip_s` = time since the last supply dip the HV monitor saw (it misses about one recharge in three) |
| n_TOF coincidence flags (`wall_/plastic_/liq_/coinc_<arm>`, `coinc_this_arm`, `trig_<arm>`, `trig_arm`, `trig_this_arm`) | per trigger | `sept26_prelim_analysis/ntof_center.py`, used by `candidate_filter.arm_flags`. Every hit time is put on one flash reference per bunch and centred on the latency of its channel. `wall_` … `coinc_` = a hit within ±25 ns of the arm that made the trigger. `trig_<arm>` = wall group sum and plastic bar above 0.85 × (26, 35, 38, 37) and (112, 136, 151, 130) mV and within 6 ns of each other: the arm that made the trigger. These values only recognise the arm; energies and true edges come from `ntof_calorimetry/scint_cal.py`. Until 2026-12-26 the ±25 ns window was centred on 0 for every arm, which missed about 15–17 % of the late A triggers, and the +100 µs control window was counted (false plastic flag in 1.5–2.2 % of the triggers). The old flags stay as `coinc_<arm>_old` and `coinc_this_arm_old` |
| `q_rel`, `ln_gain`, `gain_src` (r4) | A, C, D, beam runs | `q_rel` = (x_q_sum + y_q_sum) / √(1 + tan²x + tan²y) / exp(`ln_gain`). `ln_gain` = acquisition + 8 mm position map + time since the flash (from 8 ms). `gain_src` 1 = measured in that acquisition (≥ 80 tracks), 2 = interpolated. D has no measured early term and uses the mean of A and C. D's map is not constant at x = 0–48 mm (3–5 % of its tracks): `q_rel` there is (23 ± 4) % lower from run 133 on |
| `t_arr_ns`, `t_arr_err_ns` (r4) | A, C, D | arrival time of the track against its trigger, from t0 and the 5–95 % charge times of both views (weights in `cal/arrival.json`); 0 = in time. The 68 % resolution is 38 (A), 57 (C) and 64 ns (D). The error is a table in charge and compactness. **Early tracks are compressed**: a track 150–300 ns before its trigger reads only about 115 ns early (late tracks are right to 10 ns), so a 90 % cut rejects 98 / 95 / 86 % (A, C, D) of tracks 150–300 ns late but only 89 / 62 / 62 % of the early ones (ref_tables 2026-12-26). Take a random rate from the late side only. Do not use it for `point_like` tracks. In digitised simulation the start time is drawn from data tracks, so the simulated single-track width is about √2 too large |
| `x_f`, `y_f`, `f_min`, `point_like` (r4) | per track | share of the fitted charge in the densest 180 ns of the drift column, per view, and the smaller of the two. `point_like` = `f_min` ≥ 0.85: an absorbed X-ray or another local deposit. It removes 0.45 (A) and 0.15 % (C) of simulated single electrons. A flag only, never in `gated` |
| `corner_fake`, `d_early`, `x_/y_chi2_ex`, `chi2_ex` (r4) | per track | Flags only. `corner_fake` = areas where noisy strips make false tracks, own scintillators in 20–50 % (`cal/corners.csv`, A and B). `d_early` = chamber D before 26 ms. `*_chi2_ex` = ln(χ²/dof) minus its median at the same charge of that view and chamber (`cal/chi2_ref.csv`); `chi2_ex` is the larger of the two |
| n_TOF analysis view r5 (`stage3_r5/`; `rerun/ntof/pass2/r5/merge_live.py`) | per sub-run table | r4 with the D rows from 18 to 30 ms taken from the reconstruction with `--ringing live_cm` (pedestal, noise and common mode from the channels that work in that trigger; blocked channels are censored). All other rows are those of r4. |
| `live_src`, `d_shape_ok`, `gated_r4` (r5) | per track | `live_src` 1 = row from live_cm. `d_shape_ok`: D before 30 ms, abs(ln(q_x/q_y) + 0.07) < 1.2 and at most 60 strips per view; it removes 3.1 ± 0.2 % of the good late tracks. `gated` = `gated_r4` and `d_shape_ok`. `d_early` is D before 20 ms for live rows, before 26 ms for the others. |
| `acc_blocked` (r5) | A, C, D, beam | Expected share of tracks on working channels in both views, from `r5/cal/acc_blocked.csv` (chamber, pulse class, time), relative to late times. Divide a rate by it. Null for D rows of pass 2 before 30 ms. |
| early efficiency of A and C | A, C, beam | Tracking efficiency of pass 2 relative to tracks after 30 ms, per ms from 1 to 20 ms and pulse class: `r5/cal/early_efficiency.csv` (role `eeff` of `holistic2`, with the all-run channel table). It already contains `acc_blocked`: divide a rate by one of the two, never by both. Use it for rates from 4 ms (parasitic) and 6 ms (C) or 7 ms (A) in dedicated pulses. |
| early efficiency of D | D, beam | Same file, 18 to 30 ms: tracks of D that point to the source divided by those of A, relative to 30–74 ms (`r5/check_r5.py`), with an assumed 3 % for a change of the true ratio with time. Use it instead of `acc_blocked` for rates of D. |
| `--ringing live_cm_ac` | A, C | live_cm for A and C; tested and not used (no more real tracks in A, +21 ± 9 % at 4–8 ms in dedicated pulses in C) |
| `LIVE_LN_GAIN` = −0.054 (`merge_live.py`) | D live rows | The median charge of D is 5.4 ± 0.7 % lower with live_cm (tracks after 30 ms, 37 acquisitions). It is taken out of `ln_gain` and `q_rel`, not of the charges. |
| `SUPPORT` (`rerun/ntof/ringing/live_cm.py`) | D with live_cm | A fit whose column crosses blocked strips needs two working strips above 3.5 σ and one above 5 σ within 2 mm of the column, otherwise it is not plausible. |
| n_TOF trigger list (`pass1_tracks.read_triggers`, `denominators`; `$X17_TRIGGERS`) | per recorded trigger | all 25,567,702 triggers of the 293 production sub-runs. 291,328 have no Micromegas hit (`no_mm_hit`), almost all after 20 ms, and these have no n_TOF flags. `denominators(edges_ms, arm=…)` gives recorded and dead-time-free triggers, pulses and protons per slice from 1.05 to 74 ms, with the voltage exclusions of that chamber taken out (`cal/live_fraction.csv`). Since 2026-12-26 the live fraction between 1.2 and 11 ms is corrected by the share of scintillator coincidences with a recorded trigger (`r4/live_early.py`, factor 0.87–0.98; the first values are in `live_fraction_model`). Rates per proton before 11 ms rise by its inverse, tracks per trigger do not change |
| capsule source (`pass1_tracks.SOURCE_XZ_MM`) | global x, z [mm] | (−10.9, −4.5): x from the A/C late band crossings, z from D (±1). Miss distances in focus scans, `capsule_point`, `dca_source_mm` and the pose fit's z (`capsule_pose.Z_BD`) use it; `$X17_SOURCE_XZ` overrides |
| band crossing (`capsule_tof.crossing`) | per sample | MAD-clipped line fit, then refit twice within `WINDOW_MM` 100 mm of the crossing (robust to 40 % background on A/C, audit 3.1). `tilt`: D at ≥ `D_MIN_MS` 25 ms with the wall. `FOOT_SIM` A 16.35, C 17.3 (was 16.4). Pose `chi2_x` adds each toy crossing's library error in quadrature to `SIG_X_SYS` 1.0 |
| VT gate (`rerun/vt_all/vt_bench.py`) | `N_PER` 300 kw-window tracks per block and view, `N_MIN` 150 (a row with < 300 gets no time measurement); a row is `correct` when the joint line moves \|Δv\| ≥ `GATE_DV` 2 % over the row at ≥ `GATE_Z` 3σ, on ≥ 3 blocks, with x and y agreeing; `unstable` when the line's χ²/dof > `GATE_CHI2` 3 (dof ≥ 5). SPS: both views ≥ max(2 %, 3√2 σ_win), σ_win = 1.4 % per 1000-event window (run63 flat700 control). n_TOF: k per sub-run where one k per run fails (χ² p < 10⁻³ or 2 % at 3σ) |
| corrected tables (`vt_correction`) | one location for every corrected bench row: `/eos/experiment/ntof/data/x17/cosmic_bench/x17rerun/vt_correction/<run>/<subrun>/<det>/{events_vt.parquet, vt_map.json}`; which rows: `rerun/vt_all/results/vt_corrected_rows.csv` (source of truth, `crosscheck/vtc_manifest.py`; 51 rows on 10-31: the 48 det6/det7 6-26 rows of the night model + det2 6-22 long_run, det4 6-23 long_run, `g_det4` on the line model). `v_rel` is the **M3 ladder's** (an angle scale: right for `*_tan_vt`/`*_theta_deg_vt`/`*_mid_vt`). The timing v (column duration) is `v_rel_col` / `z_end_vt_col` where present (the three line rows); det4 and det2 agree with the ladder, det6 does not (ladder ≈ 2× column on g_det6_long, opposite sign on longer_run: `rerun/vt_all/CROSSCHECK_2026-10-31.md`), so det6's `z_end_vt` is not a depth correction. Clocks differ: night-model rows hours since 2026-06-26, line rows since 2026-06-01 (each `vt_map.json` states it) |

### 3.2 Where w0/kw come from
`rerun/w12/set_w0kw.py` fits w = w0 + kw · v · tan_ref over the row's M3-matched events (03_angles `per_event.npz`). With a bow block it fits
**after** subtracting the bow shape. In `w0kw.json`, `kw` is the measured scale relative to the input v, and `kw_folded` is the same divided by
the mean of the two views (the fold, §3.1), which is what the bundle carries (det3 480 V: 1.0312 → 1.0151 X, 1.0005 → 0.9849 Y).

### 3.3 The chamber bow (`bundle['bow']`)
This is a static block per chamber, measured on its golden row and inherited by every row of the chamber. It is bench only and never sent to SPS or n_TOF.
Coordinates: U = (u − 200 mm)/100 mm and W = (w − 200 mm)/100 mm, where u = p0_x + 15 mm · tan_x and w = p0_y + 15 mm · tan_y, i.e. the track at mid-gap
(`BOW_MID_MM` = 15). A view whose point is off the plate (|U| or |W| > `BOW_UW_MAX` = 2.2) counts as missing (U or W = 0).

| term | meaning | unit |
|---|---|---|
| `a_x`, `a_y` (cu, cw, auu, aww, auw) | **drift-tilt surface in tan form**: tan = (w − w0)/(kw · v · S) − a(U, W). This is the form that transfers across drift fields | tan |
| `s_x`, `s_y` (su, sw) | scale gradient: S = 1 + su · U + sw · W | – |
| `h_x`, `h_y` (gu, gw, kuu, kww, kuw) | **mesh height** surface (the mesh is not flat): position at the nominal plane = p0 − tan · h | mm |
| `A_x`, `A_y`, `B_*` | the older µm/ns form; `a_*` takes precedence | |
| `phi` | **per-mounting spline angle map** (`wft/bow_phi.py`, optional; bench re-finalization 2026-11-24). A tensor cubic B-spline potential Φ(U, W) (K × K coefficients) whose gradient is the tilt, A_x = ∂Φ/∂U + cx, A_y = κ ∂Φ/∂W + cy, and two scale maps S_x, S_y (KS × KS coefficients, S not 1 + S). All in tan units: tan = (w·1000 − w0)/(kw · v · (1 + S_p(U, W))) − A_p(U, W). **When present it replaces `a_*`/`A_*`, `s_*` and the bundle's `v_map` scale; `h`, `h_x`, `h_y` stay.** Fields: `version` (1), `units` ('tan'), `degree` (3), `K`, `KS` (0 = constant scale), `U_domain`, `W_domain`, `knots_U/W`, `knots_S_U/W`, `kappa`, `phi`, `cx`, `cy`, `sx`, `sy`, `provenance`, and optionally `outside`, `domain_x`, `domain_y`, `fallback` (interior-only use, see below); lists only, checked at bundle load and save (`bow_phi.validate`). One map per mounting (a map does not transfer between mountings); w0 and kw stay per row and are measured after the map is applied; cx, cy and the mean of S are absorbed by them. `bow_phi.from_a2_map` converts an `a2_final` json (µm/ns) with its `v_used`. | tan |

**Domain rule of `phi`.** The spline is fitted on the interior only (chamber A: U ∈ [−1.75, 1.75], W ∈ [−1.55, 1.55], ≥ 30 mm from the active edge). A track outside is **clamped** to the domain edge (the tilt and the scale are held at the edge value), after the `BOW_UW_MAX` guard above (a view beyond 2.2 counts as missing: U or W = 0). A pair with a non-finite position falls back to the block's other terms (`a_*`/`s_*`, none if absent) for that event. Both the scalar path (`apply_bow`, `tan_of`) and `bow_pairs` do this (`wft/tests/test_bow_phi.py`, which also pins the no-`phi` path bit for bit on the 14 pass-1 gate rows).

**Interior-only `phi` (`outside`, step 4 of the bench re-finalization, 2026-11-24).** Optional fields `outside` (`'clamp'` = the rule above, the default; `'block'`), `domain_x`, `domain_y` (`{'U': [lo, hi], 'W': [lo, hi]}`, default `U_domain`, `W_domain`; chamber D's X view has U ∈ [0, U_hi], i.e. x ≥ 200 mm) and `fallback` (`{'w0': {x, y}, 'kw': {x, y}}`, required with `'block'`). With `outside = 'block'` each view uses the map only when the RAW mid-gap position (U, W), computed with the bundle's own w0, kw (those measured with the map), lies inside that view's region (closed; NaN is outside). Outside it the view gets the plain bow block (`a_*`/`A_*`, `s_*`, `h`) with the `fallback` constants: U, W for that block are recomputed from the fallback w0, kw, so the angle, the mesh height and the `slope_reliable` flag are those of the pass-1 bundle exactly (the bundle's w0, kw cannot be used there: they were measured with the map and differ from pass 1 by up to a few tenths of a degree in tan). The two views of a pair are decided separately. `bow_pairs` also returns `phi_x`, `phi_y` (True where the map was used). Without `outside` nothing changes, and bundles without `phi` stay bit for bit as before (`wft/tests/test_bow_phi.py`).

Evidence that one block per chamber is enough: `rerun/calib/bow/results_pass1/GATE_RESULT_2026-10-30.md`. With per-row w0/kw, every row improves by
0.06–0.53° in angle and 0.01–0.05 mm in position. With the golden w0/kw as well, rows of another day get worse, which is why w0/kw stay per row.

---

## 4 · Pairing the two views and several tracks

| parameter | where | meaning |
|---|---|---|
| x–y gate | `wft.reco` (`xy_gate`, `tc_tol_ns` in the events meta) | an x and a y fit belong together if their column times (t0 + u50) agree within the tolerance (p98 from data, ~160–750 ns per chamber) |
| `xy_pairing` | bundle | median and robust width of x − y features (`lq` = ln qx/qy, `u50`, `u90`, `tc`) on clean singles, for pairing several tracks |
| `xy_pairing['select']` (`PAIR_SELECT_MODE` overrides) | bundle (written by `rerun/w12/set_w0kw.py --xy-select`, default `cost`; `rerun/ntof/ntof_bundle.py` sets `gate`) | how `wft.reco.select_tracks` forms tracks. **`gate`** (absent = this; n_TOF, SPS, every pass-1 table): greedy on (coincident, both `plausible`, summed dchi2), a pair after the first must be coincident **and** plausible, the cost re-pairs only two gated tracks. **`cost`** (bench, from 2026-11-02): with ≥ 2 candidates in both views, the x–y matching of least summed `xy_pair_cost`, then each pair gated as in `gate`, only coincident pairs kept; one candidate in a view → `gate`. The two-track split revert (`_n_gated`) always counts in `gate`, so the mode never changes a fit or winner. M3-tagged two-particle events, gate → cost: det2 76.5 → 96.8, det3 81.6 → 95.9, det4 88.8 → 94.0, det6 83.1 → 92.2, det7 72.8 → 90.1 %. Pass-1 bench tables re-selected in `cost`: `Analysis_pass1/<rel>/wft/pairing_cost/` (the pass-1 bundles keep no `select`, i.e. `gate`; `rerun/effbudget/single/stamp_select.py` stamps a copy). `rerun/effbudget/single/PAIRING_FIX_2026-11-02.md` |
| `dt_xy` | bundle | legacy t0x − t0y per ftst difference; superseded by the column-time gate |
| `xy_pairing['split_corrob']` (`SPLIT_CORROB_MODE` overrides); `CHARGE_CORROB_SUM_NSIG` (4), `CHARGE_CORROB_CHILD_NSIG` (3), `CHARGE_CORROB_CHILD_REL` (0.20), `CHARGE_CORROB_TC` (on) | bundle (written by `rerun/w12/set_w0kw.py --split-corrob`, default `charge`; `rerun/ntof/ntof_bundle.py` sets `count`); constants in `wft.reco` | how the other view corroborates a joint two-track split. **`count`** (absent = this; n_TOF, SPS, every pass-1 table): the other view has two coincident *plausible* candidates where this one has fewer plausible; split at F ≥ `TWO_TRACK_F_CORROB` (120) with **both** children plausible. **`charge`** (bench, from 2026-11-02): additionally, this candidate shares the trigger t0 with two other-view candidates (this view holding fewer candidates) and its charge is not above their sum by > 4 σ of the bundle's ln(qx/qy) balance; the split is then accepted at F ≥ 120 with the geometric guards unchanged (distinguishable at the 4-pitch floor, column shared), **one** plausible child, each child's charge within 3 σ (balance width ⊕ 20 %) of the other-view candidate it matches and coincident with it in column time (tc tolerance). Only adds splits to `count`. `rerun/effbudget/single/MERGED_PROJECTION_2026-11-02.md` |
| `TWO_TRACK`, `TWO_TRACK_F` (300), `MAX_TRACKS` (3), `two_track_min_sep_mm` | `wft.reco` | joint two-track fit and its trigger. See `wft/TWO_TRACK_FIT_2026-09-16.md` |
| `HEADON_RESCUE` | `wft.reco` | when one view has a track and the other no seed, look for a drift column at that t0 in the other view's full waveform; keep it only if ln(qx/qy) matches within 3 × the bundle's `xy_pairing` width (part of the algorithm since 2026-10-27) |

---

## 5 · Algorithm constants (the same everywhere; changing one means a new code hash)

| constant | file | value | meaning |
|---|---|---|---|
| `PIVOT_START` | `wft/reco.py` | True | start the fit from lines forced through the charge centroid (x_c, t_c), scanning w ± 0.032 mm/ns |
| `CHI2DOF_REL` | `wft/reco.py` | 5 | `quality_ok` if χ²/dof ≤ 5 × the **table's** median (relative: χ²/dof runs 4–740 by chamber). A flag for second deposits and showers, not a reconstruction filter |
| `TAN_MIN_SLOPE` | `wft/reco.py` | 0.08 | below it, `slope_reliable` = False |
| `U_MIN_FRAC`, `U_MAX_FRAC` | `wft/reco.py` | 0.30, 1.60 × (30 mm / v) | plausible column-end window |
| `SPARK_VETO_HITS` | `wft/seed.py` | 50 | more hits than this in the detector (x + y, after the floor) = the event is over the spark veto. Dropped before any fit (with the study switch `SPARK_RESCUE`, re-seeded instead: next rows) |
| `SPARK_RESCUE` | `wft/seed.py` | **False** (study switch `WFT_DIAG=seed.SPARK_RESCUE=1`) | the discharge-aware veto; off because its accepted tracks are 11–75 % right against M3 where ordinary events are 84–96 %. When on: bench driver only (`wft.reco.reconstruct_run`; the n_TOF seeder and the SPS driver never call it). An event over `SPARK_VETO_HITS` is re-seeded (`wft.seed.spark_rescue_seeds`): ringing chips dropped, floor re-applied, clusters wider than `SPARK_CLUSTER_MAX` not offered; no candidate left → the hard veto. Its fit is kept only if it passes the rescue gate (`SPARK_RESCUE_LQ_NSIG`); kept events carry `spark` = True and `spark_rescued` = True, rejected ones leave the tables and are listed in `events.spark_rescue.parquet`. Off = the all-or-nothing veto (ordinary events bit-identical either way). `rerun/effbudget/single/DISCHARGE_VETO_2026-11-02.md` |
| `SPARK_CLUSTER_MAX` | `wft/seed.py` | 40 | strips: in an event over the veto, a seed cluster wider than this is a deposit, not a single track, and is not fitted; its strips do not count in the other candidates' `n_dropped` (the footprint cluster's multiplicity, not the plane's) |
| `SPARK_CHIP_CM_SIG` | `wft/seed.py` | 0 (off) | in an event over the veto, a 64-channel chip whose raw common mode swings by more than this × its median strip noise is ringing (`wft.seed.ringing_chips`): its hits are dropped and its strips censored in the fit like dead strips. Off: on det6/det7 the ringing chips hold the muon in > 90 % of discharges (see the report) |
| `SPARK_RAIL_CENSOR`, `SPARK_RAIL_HI`, `SPARK_RAIL_LO` | `wft/seed.py` | True, 4000, 5 | in a rescued event only, samples whose raw ADC is on a rail are censored in the fit (the CM-subtracted saturation test misses them under a chip-wide swing) |
| `SPARK_RESCUE_LQ_NSIG` | `wft/reco.py` | 5 | the rescue gate (`wft.reco.spark_rescue_gate`): both views fitted and `quality_ok` (medians of the ordinary events), neither isochronous, \|tc\| ≤ the bundle's `tc_tol`, \|ln qx/qy − median\| ≤ 5 × the class width of `xy_pairing['lq_class']` |
| `SIG_REL_FLOOR` | `wft/seed.py` | 0.10 | per plane, strips below 10 % of the strongest are not counted toward multiplicity |
| `SEED_CAP_AFTER_VETO` | `wft/seed.py` (used in `ntof_tracking/wft_beam.py`) | **False** (test switch `WFT_DIAG=seed.SEED_CAP_AFTER_VETO=1`) | beam driver: where the cap of `N_CANDIDATES_BEAM` 5 seeds falls. False (pass 1): the 5 best clusters are taken first and the wide-isochronous veto is applied to them, so a vetoed noise band uses a slot. True: every cluster is ranked, the veto is applied, and the cap keeps the 5 best survivors. Used with `SEED_RANK=charge` (phase-4 configuration `seedrank`) |
| `TC_TOL_OVERRIDE_NS` | `wft/reco.py` | 0 (= the bundle's `tc_tol`) | > 0 replaces the bundle's x–y column-time tolerance. Set per job with `ntof_reco.py --tc-tol` (phase-4 configuration `tctol`: A 151, C 296, D 535 ns; the n_TOF bundles carry the bench 197, 456, 726 ns) |
| `WINDOW_SIG` (`n_sig5`, `q_sig5`) | `wft/reco.py` (`window_sig`) | 5 | per candidate: the number of strips of the fit window whose peak exceeds 5 × the strip's noise as the fit sees it (hot strips down-weighted), and the sum of those peaks. Written for every candidate since 2026-11-24 and carried to stage 3 as `x/y_n_sig5`, `x/y_q_sig5` (with `x/y_rescued`). With the ringing correction on it is the waveform test of roadmap 2.8. It changes no fit |
| **n_TOF pass-2 recipe** | `rerun/ntof/ntof_recipe.py`, applied by `ntof_reco.py --recipe` (default `pass2`) through `wft.diag.recipe` | A, C, D: `seed.SIG_FLOOR_LOCAL_MM` 30, `reco.TWO_TRACK_T0_PRIOR` True, `reco.STORE_PROFILES` True, `wft_beam.HEADON_RESCUE_BEAM` True; ringing correction `deflect_hits` on A and C only; B = pass 1 | The switches adopted from the phase-4 test campaign (Dylan, 2026-12-01; `rerun/ntof/improve/phase4/results/report.html`). They are a **dataset recipe**, not module defaults and not diagnostic overrides: the wft module defaults stay the pass-1 and bench values (floor plane-wide, no t0 prior on split children, no stored profile), because the bench bundles carry a t0 pin and the bench seeder refuses the local floor. Each table's meta records the recipe (`recipe`, and `reco_config.recipe`) and `diagnostic_overrides` stays empty. `--recipe pass1` reproduces pass 1. An explicit `WFT_DIAG` override of a recipe constant wins and is recorded as an override. Not adopted: `SEED_RANK=charge` / `SEED_CAP_AFTER_VETO`, `--tc-tol`, the D oscillating-channel bundles |
| `W_MESH` (`$X17_G4_W_MESH`) | `ntof_cosmics/g4_digi/digitise.py` | 30.1 mm | the mesh plane in the Geant4 chamber frame. The `ear2_L19p5` library has it at 35.1 mm; the digitiser refuses steps more than 0.3 mm beyond the mesh (with 30.1 the tangents of that library read 6–7 % steep, re-audit 2026-11-24) |
| band censoring (`band_nsig` 5) | `wft/model.py` | on bench and SPS windows ≥ 1800 ns | strips in a noise band in this event are censored and the event re-seeded without them |
| `MAX_DROPPED` | `wft/compat.py` | 2 | on load, a view with > 2 strips in competing clusters → not ok (efficiency: "hit, no reco") |
| `TAN_SANE`, `P0_SANE_MM` | `wft/compat.py` | 3, [−20, 420] mm | on load, a fit with \|tan\| > 3 or p0 off the plate is not a track → not ok (pass-1 review P1) |
| `BOW_UW_MAX` | `wft/reco.py` | 2.2 | an off-plate view does not set the other view's bow (applies to reconstructions after 2026-10-30) |
| `SAT_SOLVE` | `wft/model.py` | True | the locked simple saturation treatment; `SAT_RAIL` off (K4) |

---

## 6 · The pass registry (`rerun/pass_registry.csv`)

| column | meaning |
|---|---|
| `cls` | `golden_calib` (the chamber's calibration row), `golden_quoted` (largest clean run, candidate for quoting), `consistency`, `skeptical` (angle scale not calibrated or chamber suspect: positions/efficiency only), `excluded` |
| `group` | (det, run, drift V): rows sharing gas, night and drift field |
| `calib_key` | the row whose bundle this row uses |
| `refit` | `golden` = full calibration; `v` = own w0/kw against M3 (≥ `N_OWN_V` = 500 clean triggers; ~0.5 % on kw); `none` = inherits `calib_key`'s bundle |
| `align_key` | the row whose waveform alignment this row uses (§7) |
| `K` | depth bins (§2) |

Golden calibration rows: det2 6-22 longer_run (`o22_long_det2`), det3 6-27 long 490/1000 V (`sat_det3`), det4 6-24 long (`g_det4`),
det6/det7 6-26 long (`g_det6_long`, `g_det7_long`).

---

## 7 · Alignment (bench: detector strip frame ↔ M3 telescope)

`alignment.json` per row (01_alignment). The M3 ray is evaluated at z and compared with the detector position at the nominal plane (p0 − tan · h).

| parameter | meaning |
|---|---|
| `z_x`, `z_y` | height of the detector plane in the M3 frame, per view, from a scan of the residual width over ±60 mm (`Z_HALF_WINDOW`) around the nominal. ~713 mm on the top slot, ~242 mm on the bottom. The width is a fitted Gaussian core, falling back to 1.4826 × MAD (never the RMS) |
| `theta_deg` | rotation between strip frame and M3 (≈ 90°: the strip maps and M3 are swapped) |
| `x_offset`, `y_offset`, `centre_x/y` | translation, about the plate centre (200, 200) mm |
| `ref_x_sign` | +1: handedness of M3 x relative to the strip frame |

Checks (`rerun/pass1_ledger.py`): z within 5 mm of its night's median, z_x ≈ z_y, and reco_far ≤ 15 %.
These caught four rows whose scan had railed to the window edge.

---

## 8 · Analysis outputs (efficiency, resolution)

| quantity | file | definition |
|---|---|---|
| M3 reference track | `qa_config.py` | χ² < 1.0 and NClus = 4 (`M3_CHI2_CUT`, `M3_MIN_NCLUS`; pass explicitly) |
| `within_R` | `efficiency/efficiency_breakdown_cut.json` | % of M3 rays in the active box with an x+y waveform point within R = 5 mm. Denominator `n_rays` |
| `reco_far` / `hit_no_reco` / `no_hit` / `spark_cat` | same | reconstructed but > R away / fired but no accepted fit / nothing fired / discharge (> 50 hits) |
| active box | 02_efficiency | 0.5–99.5 percentiles of the row's own reconstructed positions (so absurd positions widen it, one reason for the sanity cut) |
| `core_sigma_mm` | same | robust width of the radial distance r between waveform point and M3 ray, over r < 15 mm |
| `s68_deg` | `angles/angular_resolution.json` | 68th percentile of \|Δθ − median Δθ\| (Δθ = detector − M3), per view. bow_finalize uses ½(p84 − p16) instead: close, not identical |
| `implied_v` | same | v that would make the angle scale exact, per \|tan_ref\| bin: a check on kw · v |
| fiducial `region` | `common/mx17_fiducial.py` (effbudget, `03_angles --fiducial`) | per M3 ray, footprint [mesh, mesh + 30 tan] in the raw strip frame against `TRUE_ACTIVE_BY_DET`: **interior** = ≥ `EDGE_OWN_MM` 30 mm from an unpassivated edge (X) and ≥ `EDGE_PASSIV_MM` 8 mm from a passivated one (Y), both views; edge bands 0–5 … 20–30 mm; outside = acceptance (never in a denominator) |
| `good_x` / **interior_good** | same | det7: X footprint on ch 256–511 only, footprint x ≥ `DET7_X_CARD1_MM` 199.3 mm (card 1 = ch 0–255 excluded: M1 badly seated, pogo shorts). Other chambers: everywhere. interior_good = interior AND good_x: the headline selection for Paper I |
| `interior_live` | effbudget | interior and not `hw_known`: det7 card 1 (as good_x) and det4's dead / low-gain bands (2 mm bins of x with the pre-pass C22 live ratio < 0.3, `outliers/an/live_det4.parquet`; a hardware map, same raw events) |
| `detected` (budget) | `rerun/effbudget/budget.py` | both views fitted, raw-frame \|r\| ≤ R (5 mm; 3 mm also reported) from the M3 ray, n_dropped ≤ `MAX_DROPPED` 2 in both views; denominator: measured (decoder-complete) M3 rays, one good ray per event, inside the table's event range |
| trigger-track rule (`detected_rule`) | `budget.cand_arms` | per view, among all ranked candidates (sidecar rank ≥ 0; the `plausible` flag is beam-tuned and not used), the most vertical (smallest \|tan_theta\|, ties to production rank); detected as above with the picked candidate's n_dropped. A downstream selection (Dylan 10-28), cosmic trigger only |
| multi-track credit (`detected_any`) | same | any candidate within R in both views (uses the reference: a credit, never a selection) |
| R = 5 mm, why | `rerun/effbudget/single/radius.py` | the knee of eff(R) on det3 (2026-11-02): 9 × the core σ (0.55 mm per view at the mesh), accidentals 0.07 % by event mixing; R ∈ [4, 8] mm moves the efficiency −0.5 / +0.6 pt (Paper I systematic). Tracks found 5–15 mm off are losses (δ-pulled, saturated blob, bent M3) |
| single-track sample (Paper I) | `rerun/effbudget/single/single_track.py` | all interior tracks except those with an *independent* second particle: ≥ 2 candidates in both views, the extra pair charge-matched (\|ln q_x/q_y − med\| < 5 σ of single tracks) and nowhere within 3 mm of the muon over a 28 mm gap in both views. Bench POS_TAIL and EDGE classes leave every denominator (reference / geometry) |
| noise band | `rerun/effbudget/pass1/band_census.py` (= `satstudy/bands.py`) | a channel's CM-subtracted window mean > 5 σ with RMS < 2 σ; a chip is banded when ≥ 8 of its 64 channels are; census reads ≤ 4000 triggers per decoded file |
| Paper I angle resolution (bench) | `rerun/paper1_res/res_rows.py` | 03_angles' `s68_deg` (68th percentile) on its interior_good sample, per view; also core σ = a Gaussian fitted to the histogram in the FIXED window median ± 2 s68 (no iterative clip), and the same per \|θ_ref\| bin (0–5–10–20–30–45°). Headline row per chamber: the quoted golden row (det2 6-22 long_run, det3 6-27 sanity long_run), else the calibration row (det4, det6, det7: in-sample). Skeptical rows are never quoted |
| v(t) arm (`vt`) | same | v → v·r(t) (r = `v_rel` of `vt_correction/<rel>/events_vt.parquet`, rows of `rerun/vt_all/results/vt_corrected_rows.csv`) in the angle mapping, then w0/kw re-folded on the corrected mapping as a DIFFERENCE: w0 + (w0(r) − w0(1)), kw · kw(r)/kw(1) (set_w0kw's ladder on the row's full-coverage events). Identical to the pass on a row without a map. Every Paper I resolution is quoted in both arms |
| Paper I position resolution (bench) | same | per view in the raw strip frame, p0 − M3 at the alignment z (`res_x/res_y` of the effbudget rays), interior_good, fit ok, spark veto (multiplicity > `SPARK_VETO_HITS`), \|r\| < `RES_MAX_MM` 15 mm; core σ as above; σ_DUT = √(core² − P²) with P the M3 four-plane pointing at the row's z (per-plane σ of `m3_self_resolution/results.json`), projected into the view through the alignment rotation. Multiple scattering is NOT subtracted: σ_DUT is an upper bound. Also at mid-gap: (p0 + 15 tan_fit) − (M3 + 15 tan_ref) (`MID_MM`), which depends on the arm |
| M3 per-track pointing (study, 2026-11-26; not in any production table) | `rerun/m3_pointing/` (`decompose.json`, `fit.json`, `posmap.json` on EOS `x17rerun/m3_pointing/`) | per ray and chamber view (view x ↔ M3 Y, view y ↔ M3 X): σ_i² = d0 + d1 t² + P_s² [a0 + a1 (μ_i/μ_0 − 1)] + κ_s E[k_i] + γ_s E[g_i], × a 4 × 4 position factor (M3 X, Y cells, edges ±100, 0). μ(t) = mean of the ordinary χ² at the slope t (plane resolution, 172 → 923 µm X, 228 → 728 µm Y for \|tan\| 0 → 0.32); k, g = posterior anomalous / ordinary parts of the matched coordinate's χ² (exponential-mixture decomposition); P_s the Gaussian pointing of the slot (s = top if z > 500 mm); a0, a1, κ, γ from the bivariate fit of the 6-22/6-23/6-26 pairs (cross term pins the floor): a0 0.91/0.89, κ top/bottom 1.32/0.77 (X view), 1.84/0.85 (Y view). d0, d1 per row (absorbs constants: not an intrinsic resolution). Matching d² = Σ ((r − bias)/σ_i)² ≤ n²: no gain over R = 5 mm inside χ² < 1; n = 8 keeps chamber A Run 1 at ~95 % up to χ² = 4 (acc ≤ 0.29 %). Report: `$WORK_DATA/nTof_x17/m3_pointing/report/report.html` |
| X-width systematic arms | `rerun/paper1_res/dp_arms.py` | D_T shifted by +100 µm/√cm (det3, sat_det3) and ±100 (det2, o22_long_det2) through Dp = D_T √v, in BOTH views (the model has one Dp): an upper bound on the X-width systematic (PASS_PLAN §4). Reco of the G1 events on the pass code 6a0bb1f; scored table-level (`dp_score.py`) |
| FD angle budget s68 (`fd_s68`) | `rerun/model_audit/followups/fd_floor_realism/fd_pass1.py`, `budget_pass1.py` | 68th percentile of \|Δθ − median\| over **\|Δθ\| ≤ 5° only** (the FD / ws_floor convention). It differs from 03_angles' `s68_deg` (no clip) where the tails are large: det4 X 1.66 against 2.41°, det6 Y 1.40 against 1.51°, ≤ 0.06° on det2/det3 (interior_good, pass 1). The budget's quadrature only adds up in this one. Also: tilt left after the bow = q(s68 after removing the global Δθ(tan_ref) line, s68 after the even/odd cross-validated 2D 40 mm cell-median correction). Paper text numbers vs pass 1: `rerun/PAPER1_NUMBERS_2026-10-31.md` |
| discharge / burst (§4) | `rerun/paper1_ops/spark_timeline.py` | a trigger the pass vetoes (chamber multiplicity over the per-plane floor > `SPARK_VETO_HITS` 50) is a **discharge** when at least one 64-channel chip has ≥ `CHIP_MIN` 8 strips over `DIS_ADC` 3000 ADC (band_census's test), else a **burst** (no strip near the rail: a coherent chip event or a shower). Epochs: discharges < 10 ms apart. Rates per trigger and per s from the rr1 hits; the loss = the budget's interior_good rays whose trigger is vetoed, split by the two |
| dead time per discharge | `rerun/paper1_ops/make_report.py` | pooled over a chamber's rows: observed / expected detections of non-vetoed interior_good rays in bins of the time since the previous discharge epoch (expected = each row's own efficiency on rays ≥ 1 s after one), lost fraction × bin width summed below `DEAD_MAX_S` 0.1 s, one-sided 95 % upper limit |
| det4 SPS gain (telescope denominator) | `rerun/paper1_ops/tel_gain.py`, `make_report.det4_gain` | on every strict four-view uRWELL track: q = summed strip peaks > 60 ADC from the feu-3 decoded file (oscillators 370–377, 508–511 out); live region = 1 mm bins of the back-uRWELL y (across det4's stripes) where det4 sees both views on ≥ 90 % of ≥ 30 tracks at the run's highest-HV plateau; 50th percentile with a missed crossing ranked lowest and a crossing at the 3550 rule ranked highest. The pass table's own events cannot give a gain at SPS: only events over det4's zero-suppression threshold reach it |
| bench gain without M3 (hits proxy) | `rerun/paper1_ops/hits_gain.py` | per trigger and view the strips over the per-plane floor; MIP-like = 3–30 strips in both views; the median lead (largest) amplitude per row, saturated leads ranked above; d ln / dV fitted on rows with f_sat < 0.3. Slope only (no absolute gain) |
| absolute gas gain at n_TOF (study, 2026-12-03; not in any production table) | `ntof_gamma_flash/abs_gain/` (`extract.py`, `analyse.py`, `heed/`; `results/gain_summary.csv`, `qtotal_conversion.csv`) | beam-off cosmics of run_149 (raw readout, 20 × 60 ns), clean single pass-1 tracks; per track the pedestal- and chip-common-mode-subtracted waveform area of all strips within 5 mm of the track in both views, corrected for the record window, × cos θ; ADC → fC with the nominal DREAM scale (600 fC range, 180 ns peaking: 1 fC = 34.8 ADC·sample at 60 ns) × 1.16 (bench electronics correction); collected fraction 0.85 (x + y; the weighting-potential solver of the insulator assumed before 2026-12-14 gives 0.853, and 0.860 with the production insulator, so the gain would be 0.8 % lower); primary ionisation from Heed (9.17 e/mm for 1–10 GeV muons in Ar/iC₄H₁₀ 90/10, 960 mbar). **G = 2.5e4 (A, 540 V), 2.3e4 (C, 525 V), ~1.6e4 (D, 520 V), +35 % / −25 %** (no pulser calibration exists). 1 pass-1 `q_total` unit = 5.3 ADC·sample ≈ 0.19 fC on the readout ≈ 1.2e3 avalanche electrons. Used by the γ-flash study (`ntof_gamma_flash/README.md`) |
| Paper I time resolution (`edge25`) | `rerun/paper1_timing/estimators.py`, `timing_row.py`, `matched_rows.py` | per trigger and view, the column START: a step of the row's own pass template (`tmpl_x`) fitted (1 ns grid + parabola) to colsum's strip sum S(t) up to the first sample above `EDGE_FRAC` 0.25 of its maximum, + 10 ns × ftst (each view's own FEU; ftst = DREAM timestamp mod 6). Clean triggers: both views ≥ 5 pulse strips, one cluster, unsaturated; quoted sample = M3-matched (pass table, both views ok, one track). σ_evt = s68((t_X + t_Y)/2) against the trigger, σ_xy = s68(t_X − t_Y)/√2, σ_common = √(σ_evt² − σ_xy²/2); trigger test = cov(start, end) of the column (end = last 30 % crossing), central 90 %. mm: v_S4 × T_golden / T_row. The wft fit's t0 is pinned to the trigger (`t0_prior_sigma` 0.05 ns): it carries no timing |
| n_TOF scintillator arm-to-arm σ_t (A–C cosmics) | `ntof_cosmics/ac_tof_beamoff.py` (+ `make_ac_tof_report.py`); result `ntof_cosmics/results/ac_tof/timing.json` (read by x17_facility_search) | beam-off run_149 (n_TOF 224678–687), SiPM-wall groups with both ends in A and C (2,579 muons), wall time = mean of ends; t_A − t_C fitted as ±T muon TOF (T from the beam-run A–C MM geometry) ⊗ Gaussian σ + per-group offsets + log-amplitude walk + flat accidentals, direction probability from the bars' top−bottom; cross-check: direction-tagged (\|d_C − d_A\| > 4 ns) peak cores. **Per arm = σ(A−C)/√2: walls 0.52–0.64 ns (reference 0.60), plastics 0.95 ± 0.04** (2026-11-19). Beam-run muons (`ac_tof.py`, MM line, TOF per muon) give ~6 ns: the pulse-fit floor under beam |
| bench water (Paper I §6) | `rerun/paper1_gas/pg_gas.py`, `gasinv.py` | timing v = gap / T of the head-on stack (S4 re-check recipe), E = V_drift / gap (gaps.GAP_GEOM, det3 28.19), inverted through Magboltz bench Ar/iso 95/5 + water on `GasGrid('bench', 'air_merged')`; the wet branch near the v maximum. Time-resolved on 6-26 from the M3 ladder scaled by k = timing / ladder on the attachment-free rows (det6 0.970, det7 0.984): the ladder does not see attachment, the stack does |
| bench attachment (6-26 det6) | `pg_gas.attachment_626` | visible column T / T_true (T_true = gap / (k v_ladder)); τ = T / ln 2 (box end ≈ half-height; ×2 model factor); O₂-equivalent = 1 / (τ · 1.55e-6 ns⁻¹ ppm⁻¹), the bench Magboltz η·v per ppm O₂ at 238–250 V/cm |
| SPS `ref_x/ref_y` | events table | det4's own window centroid. On RAW rows the window is mostly noise strips, so it is **not** a position reference. Use the uRWELL telescope or the other view |

---

## 9 · Calibration and pass gates

| gate | criterion |
|---|---|
| convergence (`rerun/calib/convergence.py`) | template L2 < 1 % of peak; latency ±2 ns; D_rc,y ±5 %; w0 ±0.02 µm/ns; kw ±0.5 %; bow h < 0.4 mm, a < 0.002; alignment 0.1 mm / 0.05° (z: one 1 mm step). Failing → one more CAL4 iteration |
| G1 (`rerun/calib/g1_gate.py`) | pass − audit: detection ≥ −0.5 pt, far ≤ +0.3 pt, s68 ≤ +0.03° per view, and converged |
| bow transfer (`rerun/calib/bow/bow_finalize.py --manifest`) | no row ≥ 2000 events worse in angle or position s68 beyond its error |
| ledger (`rerun/pass1_ledger.py`) | no row missing, no overrides, code = archive, alignment within its night, far ≤ 15 % |

---

## 10 · SPS (det4 at H4) specifics

| parameter | where | value | meaning |
|---|---|---|---|
| bundle | `make_pass_dag.py sps` | the pass-1 det4 golden bundle with bench bow, v map, w0 and t0_abs **dropped** | bench geometry and trigger do not transfer |
| v | `sps_registry.csv` `v_span_um_ns` | 11.5–14.0 µm/ns where measured; **34 rows have none** (angle scale uncalibrated: positions only) | |
| K | registry | v_span-based + 15 bins (50–57) | |
| seed window | `sps_build_cache.py` | brightest strip ± 16 strips per view, peak ≥ 300 ADC, ≥ 4 strips with samples | self-seeded, no uRWELL; on low-gain ZS rows (run53-like) the ≥ 4-strip cut keeps only the high-charge tail (`rerun/sps_audit`) |
| head-on estimators (per event, every SPS row since `c3e6a04c`) | `sps_reco.one`, `sps_cluster.py` | `x/y_p0` (fit, at the mesh); `x/y_p_mid` = p0 + `H_MID` (7.5 mm) × tan; `x/y_c_pos` charge centroid: strips > 50 ADC (`THR_ADC`) contiguous with the lead, amplitude = max within ±4 samples (`T_HALF`) of the lead's peak, censored strips bridged; footprint `_c_n_strips/_c_lead_frac/_c_nb_lo/_c_nb_hi/_c_q_sum`; `ftst` | p_mid's depth was chosen on run63 with the telescope and depends on v (meaningless on rows without v) |
| resolution sample | `rerun/sps_audit/tel_job.py`, `analyze_final.py` | telescope one cluster per plane-view; det4 seed ≥ 50 ADC both views (`--qmin 50`), no strip minimum (`--min-strips 1`); estimator defined; cross-view fiducial ±1.5 mm (`FID_MM`); core = Gaussian in a fixed ±1.2 mm window; telescope back plane f from the 3-zone fit where possible, else 0.301 | the pass's peak ≥ 300 / ≥ 4-strip cut and the χ² cut are NOT applied: they do not change the core width (`rerun/sps_audit/README.md` §3) |
| seed exclusion | `sps_build_cache.SEED_BAD`, `hot_in_blocks`, `hot_channels`, `live_neighbours` | ch 372, 510 always; per plateau, from a probe of the sub-run's plateau events (the row's count, ≥ 2000: `HOT_SCAN_MIN`), a channel seeding > 3 % (`HOT_FRAC`) of a 1000-event block (`HOT_BLOCK`) and > 10× (`HOT_RATIO`) the median of its **live** ±4 neighbours (not in the H4 layer's `dead_stripes`, `STRIPE`), in any block | oscillating Y strips (and ch 373, some X) won the seed: 41–44 % of run71 Y fits on ch 372 before 2026-10-30; `sps_reco` censors the hot ones in the fit (`hot_seed_channels` in the meta); since `3ac0e79` their samples are also blanked in the window. Until 2026-10-31 (`rerun/sps_junk`): one block of the first 2000 events and all ±4 neighbours, which missed run61 d210's partial oscillation and censored the stripe-edge X ch 172/173 (the beam's edge) on run55 |
| near oscillators | `sps_build_cache.near_oscillators` | a channel within 2 ranks (`OSC_NEAR`) of ch 372/510, ON (peak > 300 ADC) in ≥ 1 % (`OSC_MIN`) of the probe at ≥ 5× (`OSC_RATIO`) its live neighbours, not a copy of one already found (≤ 50 % shared ON events, `OSC_COPY`) → hot | ch 373 is ON in 4–11 % of the events at 8–21× its live neighbours on run55 d400–d600, run57, run59, run60 ov13 but seeds only 1–3 %, below the seed rule. A 1 % seed floor is unsafe in X (flags beam strips next to unlisted low-gain strips), so the extension is restricted to the known oscillator's neighbourhood (`rerun/sps_junk`) |
| coupled channels | `sps_build_cache.coupled_channels` → record `censor_x/censor_y` → `sps_reco.one` (`missing` rows), `sps_cluster` (bridged) | per plateau, for an oscillator (SEED_BAD, hot, near) whose ON rate is > 10× its live neighbours' (`COUPLE_OSC_RATIO`): a channel within ±4 ranks (`COUPLE_NB`) lit (> 100 or > 300 ADC, `COUPLE_LIT_ADC`) in ≥ 10 ON events (`COUPLE_MIN`) at > 10× (`COUPLE_RATIO`) its OFF rate, relative to the same ratio of the strips away from every oscillator; **per event**, when the oscillator is ON, those channels are kept out of the seed and the ref, blanked and censored | the oscillation's in-phase copies (run55 d700: 375 ×385 at 300 ADC, 371, 370, 376) won the seed when the real Y signal was weaker: 13 % of run55 d700's Y windows at 154–160.5 mm, 2–4 % on run57, run59, run60 ov01–13. Meta `coupled_channels`, `n_events_coupled_censored`; per event `x/y_n_coupled` |
| ZS rows: zeros | `sps_reco.py` | a suppressed sample = a measured zero (below threshold) | closest to the RAW answer (ws_sps) |
| RAW rows (run71): zeros | `sps_reco.py` | an absent sample = the FEU dropped it (~23 %): censored | |
| RAW baseline | `sps_build_cache._baseline` | per-channel pre-sample median, then the per-sample median of each 64-channel block excluding ±10 strips around each view's lead and channels 510/372 (`RAW_CM_MASK`, `RAW_CM_BAD`), then the pre-sample median again | without the common-mode step every strip carries ~260 ADC (pass-1 review P2) |
| ZS baseline | same | subtract 256 (the FEU's flat ZS offset) | |
| gas composition (water, O₂) per epoch | `rerun/sps_gasfit/` (`gas_stacks.py` → `gasfit.py` → `verdict.py`) | stacks: 4000 events/row from the pass's builder, head-on view only (X ±2, Y ±8 strips), saturated (≥ 3550) apart; model: cloud_basics `predict.current_field` + Magboltz `air_merged` grid (beam water 1.2–2.0 %, air 0–0.20 %; CO₂ water 1.0–3.0 %, air 0–0.25 %, 100–275 V/cm); shaper fitted on RAW run71 (3 fields, X+Y); ZS stacks + additive (RAW-emulated − RAW) distortion of run71 at the nearest field; **one gap for all groups, from RAW run71: 27.7 ± 0.1 mm, quoted at the profiled 27.9 mm (fields = HV / gap)**, 27.0–28.8 mm carried as a systematic; result: CF₄ water 1.68–1.85 %, O₂ 130–260 ppm; CO₂ (Ar/CO₂/iso 93/5/2 grid, 2026-11-20) water 1.56–1.75 %, O₂ 280–400 ppm (±90–130; 320–440 on the earlier 95/3/2 grid, a wrong label) | descriptive gas state, not used by the reconstruction (gas-dependent constants are measured per row); the absolute ppm scale rests on Magboltz's three-body O₂ attachment |
