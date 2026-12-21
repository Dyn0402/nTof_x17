# Paper II audit: lineage of inputs and figures (tag `lineage_figs`, 2026-12-21)

Scope: the twelve files in `papers/paper2/figures/`, the bench/SPS product lineage since pass 1 (`6a0bb1f`),
`rerun/history/LESSONS.md`, `docs/PARAMETERS.md` against the quoted constants, and the planned figures with no file.
Read-only. One light computation (the current chamber-A curve of `toy_floor`, and event 6693 in the map1 table).

## 0. The one lineage fact that drives most findings

**The canonical bench angle product changed on 2026-11-24, after Paper II's prose (11-18) and every Paper II figure.**
The bench re-finalization (commits `06074854`, `0e1ac932`, `dcf62bd3`, `5ea6cd4f`, `38696106`) added a per-mounting
spline angle map (`bow['phi']`, `wft/bow_phi.py`, PARAMETERS §3 line 184/188). It wrote map bundles and recomputed
angle columns for all 156 bench rows to EOS `Analysis_pass1/<row>/wft/map1/` (624 files; local copy
`/media/ucla/work/claude-jobs/d006ab29/map1/`). Dylan accepted every decision on 11-24 evening (HANDOFF.md:905-919).
Paper I (v2 → v5) quotes only the map1 angles since then.

- Bench angles: `Analysis_pass1/<row>/wft/map1/events.parquet` (columns `x/y_tan_theta`; the pass-1 value is kept in
  `x/y_tan_pass1`). Outside a map's domain, and on E, A 6-22, A 6-23, B 6-17 and the A 100/300 V rows, the value is
  the pass-1 bow-block value, bit for bit.
- Track ids and pairing: `Analysis_pass1/<row>/wft/pairing_cost/` (11-02; non-winner candidates only).
- Everything else (fits, positions, charge, chi2): the original `Analysis_pass1/<row>/wft/events*.parquet`.
- SPS: the pass-1 SPS rows (final oscillator rule 10-31, `ee1b9b5b`). No later SPS re-pass. They still carry chamber E's
  bench `Dp` = 0.020 (PARAMETERS line 92-96).

`rerun/PASS1_STATUS_2026-10-30.md` has an addendum for `pairing_cost/` but **none for `map1/`**. `rerun/history/LESSONS.md`
was last generated on 11-20. Its lesson 145 ("Bow = one block per chamber, no per-mount/per-run bow (Dylan)", status
"in the chain") is overtaken by the 11-24 per-mounting maps. Neither file is Paper II text, but both are where a
reader of Paper II's `\sectionstate` pointers would look.

Which Paper II producer reads what:

| producer | reads | map1? |
|---|---|---|
| `rerun/paper1_res/res_rows.py` (tab:fleet numbers, via `PASS1_RESOLUTION_2026-10-31.md`) | `Analysis_pass1/<rel>/wft/events.parquet` + v(t) arm | **no** (last change 11-03) |
| `rerun/paper1_floor/hits_arm.py` (fig. fleet, 10-31) | rr1 hits pkls (`Analysis_rr1/.../event_results_veto50.pkl`), pass-1 frames (`FLOOR_FRAMES`), effbudget rays | **no** |
| `rerun/paper1_floor` decomposition (§5 numbers 0.81/0.73, 0.69/0.54, 0.56–0.65, 59 ± 10 %) | pass-1 frames, FD convention | **no** |
| `papers/paper2/hits_daq/make_tiers_table.py` (tab:tiers) | `results/ana1106_*` (11-07), `sps_h2crow_score.json` (11-13) | no, on purpose: W "clip at 5°, no bow correction" (Paper I v5 04_angle.tex:96-97 cites this convention) |
| `papers/paper2/figs/make_event_waveforms.py` | `$WORK_DATA/paper2_hits/{windows,eos_tables/tiers_*,bundles/det3}`; bundle = pass-1 `sat_det3` (bow block, no `phi`) | no |
| `papers/paper2/figs/make_forward_model.py` | same bundle; model only | not relevant (no angle conversion) |
| `papers/paper2/figs/make_toy_floor.py` | `rerun/model_audit/ws_floor/results/*.json` (10-27) + `papers/paper1_v2/figs/out/angle_resolution_v2.json` | **the json is map1 since 11-24; the PDF (11-18) predates it** |

`wft/` changes since `6a0bb1f` (29 commits) that touch bench reconstruction: only `bow['phi']` (angle conversion, the
map1 above). The rest is off for the bench or does not change a winner fit: `57e25a9c` tan_max per dataset (bench
unchanged), `23c5db64`/`1d537b04` pairing `cost` (non-winners only, 2 085 of 215 831 events), `28ac36a0` split
corroboration (adds splits; pass tables not re-run with it), `4858cf31` SPARK_RESCUE (shipped off), and the n_TOF
switches `c3bbf02c`, `51b9f693`, `e86028b5`, `77fb1d31`, `6561d588` (default = pass 1, recipe-scoped to n_TOF). The LM
fitter (`3597bcc9`, 10-28) predates `6a0bb1f`, so pass 1 already used it. `d593777d` (486/780 strips) does not touch
`wft/`.

## 1. Findings

| # | Paper II location | what Paper II says | what is current (number + source) | class | action |
|---|---|---|---|---|---|
| 1 | `sections/09_fleet_outlook.tex:22-26` (tab:fleet) | A 0.99/0.90, B 1.05/1.13, C 1.26/1.51, D 1.23/1.46, E 2.41/2.08° | A 0.76/0.69, B 0.80/0.90, C 1.08/1.35, D 1.03/1.15, E 2.33/2.02 (map1, CV, railed C rescaled; `papers/paper1_v5/sections/11_conclusions.tex:26`; commit `38696106`) | STALE-NUMBER | Requote from Paper I v5. Caption: say the map of the mounting is used, and E has none. |
| 2 | `09_fleet_outlook.tex:5-6` | "A and B ... 0.9 to 1.1°; C and D 1.2 to 1.5°; E 2.1 to 2.4°" | A/B 0.69–0.90, C/D 1.03–1.35, E 2.02–2.33 (same source) | STALE-NUMBER | Rewrite with the row above. |
| 3 | `09_fleet_outlook.tex:7-8` | "flat in angle within 0.15° on A, B and D" up to 20° | A: 0.65–0.85° between −16 and +16°, 0.9–1.1° in the outer 4° (`paper1_v5/sections/04_angle.tex:58-60`) | STALE-NUMBER | Requote; B and D on map1 not quoted in Paper I, so recompute or drop them. |
| 4 | `09_fleet_outlook.tex:8-10` | "best at the low end of each chamber's gain scan and degrades by 30 to 50 % towards the top, as more of the charge saturates" | Chamber A, map1: "the angular resolution does not change ... 0.68–0.81° X, 0.62–0.74° Y up to 505 V, angle scale 0.995–1.005", while the saturated fraction rises 0 → 30 % (`papers/paper1_techreport/sections/T7_further_detail.tex:346-349`) | WRONG (for A; other chambers not requoted) | Replace with the TR statement for A; say whether B–D gain scans are quoted at all. |
| 5 | `09_fleet_outlook.tex:10` | "constant within 0.87 to 1.00° on chamber A for drift fields from 166 to 366 V/cm" | 0.68–0.78° X, 0.66–0.80° Y from 167 to 367 V/cm with the map; 0.92–0.97 / 0.87–1.00 is the bow-block value (`paper1_techreport/sections/T4_stability_timing.tex:35-38`) | STALE-NUMBER | Requote (and 166/366 → 167/367 V/cm). |
| 6 | `09_fleet_outlook.tex:31-37` + fig. fleet | W 0.73–1.56°, H0 2.0–2.6°, position 430–620 vs 550–805 µm, "these values are below those of tab:fleet because the mean dependence ... is removed" | W in fleet = pass-1 bow block in the FD convention: A X 0.806, Y 0.728 (`rerun/paper1_floor/results/fleet.json`, 10-31). Current tab:fleet for A is 0.76/0.69 (#1), i.e. **below** the fleet W. The explanatory sentence at lines 33-34 becomes false after #1. | NEEDS-RECOMPUTE | Rerun `hits_arm.py` with W from the map1 tables (see §3). Until then the sentence at 33-34 must go. |
| 7 | `05_physics_floor.tex:12-13` | "measured resolution of chamber A, 0.99° (X) and 0.90° (Y), is about three times this floor" | 0.76/0.69° (#1): about twice the 0.34–0.36° floor. Paper I v5 already says "1.5 to 2 times" (`paper1_v5/sections/04_angle.tex:84-85`) | STALE-NUMBER | Requote; "about twice". |
| 8 | `05_physics_floor.tex:14-27` | decomposition on calibration runs: 0.81/0.73 in FD convention, simulation 0.42/0.48, quadrature 0.69/0.54, "not position structure finer than the map (≤ 3 %)", remainder 0.56–0.65° on A/B/D X, 59 ± 10 % from the data residuals | All on pass-1 bow-block angles (`rerun/paper1_floor/README.md`, 10-31/11-01). The per-mounting map alone removes 0.61° in quadrature on A 6-27 X (0.922 → 0.687, `rerun/calib/phimap/map1/GATES.md`), comparable to the 0.69° "unexplained" difference, and lands below the FD value (0.69 < 0.81). The statement "not position structure finer than the map" refers to the 40 mm tilt map, not the spline map. Paper I v5 defers the remainder to Paper II "with its definition" (`04_angle.tex:93-97`). | NEEDS-RECOMPUTE | Redo the decomposition on map1 angles (§3) or state its footing explicitly (bow block, FD convention) and drop the "finer than the map" clause. Could move a headline. |
| 9 | `05_physics_floor.tex:39-44`, fig. toy_floor | measured markers of chamber A | The PDF (11-18) carries the pre-map curve, X ~0.91–1.07°, Y ~0.85–1.06° (`figs/out/toy_floor.json`). Its input json is now map1; re-read today: X 0.83, 0.74, 0.69, 0.68, 0.73, 0.78, 0.79, 0.82, 0.86, 1.01 and Y 0.70, 0.71, 0.66, 0.66, 0.68, 0.71, 0.72, 0.75, 0.93, 0.93° at |angle| 1–19° | NEEDS-RECOMPUTE | `make_toy_floor.py` (seconds). Caption: "map of the mounting". |
| 10 | `05_physics_floor.tex:4-5` ("the measured footprint") | toy uses the measured footprint | The toy (`rerun/model_audit/ws_floor/floor_toy.py:70-76`, 10-27) uses `s0 = 0.238` mm (the retired "phys" bundle, lesson 117), not the locked σ0 = 0.30 mm (PARAMETERS line 70; Paper II tab:calib). Diffusion sets the floor (REPORT.md: no-diffusion 0.02–0.09°), so the effect is probably small. | NEEDS-CAVEAT | State the toy's σ0, or rerun the det3 `full` / `full_bin20` configs with s0 = 0.30 (§3). |
| 11 | `02_signal_formation.tex:31-36`, fig. sharing_cartoon (`mx_june_cosmic_qa/engineer_package/figures/03-charge-sharing-schematic.pdf`, 07-16) | caption: diffusion, footprint and RC spreading | The drawing is the retired copy kernel: "(+ one-sample delay)", "shared onto j: c1 × (neighbour, delayed)", c1 ≈ 0.5, c2 ≈ 0.05–0.15 (measured ±1/lead 0.377/0.390, ±2/±1 0.19/0.26, same paper line 17-18). Panel (c) legend says the fit is "steeper ns/mm → velocity too LOW" while the drawn red line is shallower in ns/mm (44 vs 74 ns/mm). CLAUDE.md forbids the delayed-copy description. | WRONG | Drop it (already an `\askDylan`), or redraw on the physical RC picture (OUTLINE_PLAN item 7: a schematic that shows c2 < c1). |
| 12 | `09_fleet_outlook.tex:59-64`, fig. known_angle_geometry (= `sps_beam_test_26/analysis/angled_kernel/figures/geometry.png`, ZS 08-18) | caption: "Chamber E turned by 25.4° in the SPS H4 beam" | The PNG is not a geometry drawing. It is a ZS Y-view bar chart (±2/±1 peak, cluster extent, ±1 delay asymmetry) labelled 25.64°. Its flat ±2/±1 = 0.062 at 233 V/cm contradicts kernel_forms' Y 0.26 (RAW) in §2, because ZS removes the small neighbours. Already flagged in `collection/INDEX.md:100`. | WRONG | Replace with a real schematic, or remove the figure and the `\cref`. |
| 13 | fig. fleet (`rerun/paper1_floor/figures/fleet.pdf`, 10-31), fig. known_angle (`rerun/paper1_spsfigs/figures/known_angle.pdf`, 11-01) | axis/title labels "det2 det3 det4 det6 det7", "det4 at a known stage angle" | Public names A–E (A = det3, B = det2, C = det6, D = det7, E = det4); Paper I renamed every figure on 11-03 (`feb6534c`), after these two were made | STRUCTURE | Relabel on the remake (#6) and regenerate known_angle with chamber E. |
| 14 | `04_forward_model.tex:65-67` (calibration step 5) and `:69` | "the map of the mesh height over the board (its bow) is measured and applied"; bow converges at the first check | Since 11-24 the bench angle also uses a per-mounting spline map of the drift direction (`wft/bow_phi.py`, PARAMETERS line 184-188), fitted per mounting, interior only, cross-validated in time blocks; Paper I v5 cites Paper II for "1.0° without the map and 0.7–0.8° with it" (`04_angle.tex:82-83`) | STRUCTURE | Add the map as a calibration step (what it is, per mounting, interior only, CV), and say which numbers use it. |
| 15 | `03_hits_fail.tex:10-12`, `:26-27`, fig. event_waveforms | waveform fit 8.7° (X), 8.1° (Y); reference 9.0/8.3° | Same event (Run 1 6693) in the map1 table (`.../map1/mx17_det3_saturday_scan_6-27-26/long_run_resist_490V_drift_1000V/mx17_3/events.parquet`, `map_variant = full`): 8.40° / 7.96°; its pass-1 tan gives 8.87° / 8.38°. The figure's own 8.73/8.09 come from the tiers tables (no bow). The point of the figure (hits 10.4°) is unaffected. | NEEDS-CAVEAT | Say which angle conversion the display uses ("without the map"), or recompute with the map1 bundle. Low priority. |
| 16 | `04_forward_model.tex:106-116` + tab:tiers SPS rows + fig. known_angle | SPS rows fitted with bench Dp 0.020; CF4 rows unchecked | Unchanged: PARAMETERS line 92-96 ("found 2026-11-18, not changed"); no SPS re-pass since 10-31 | OPEN-FOR-DYLAN | Already an `\askDylan`; nothing newer to report. |
| 17 | `figures.toml` + `figures/{ladder_compression,threshold_neighbours,tiers_benchmark}.pdf` | placeholders (text "PLACEHOLDER"), not in `main.tex` | Moved to Paper III on 11-13 (D03/D04, D02); `papers/tpc_mixing_review/figures/` has none of the three names | STRUCTURE | Remove from the Paper II manifest and folder (or move the manifest rows to Paper III). |
| 18 | `figures.toml` fig.fleet producer note | "H0 = the rr1 hits chain (event_results_veto50)" | Analysis_rr1 is otherwise retired as an analysis input (CLAUDE.md: "Analysis reads those tables, not Analysis_rr1"). For H0 it is the intended "hit chain in production before"; the decode is the one pass 1 seeds from. | NEEDS-CAVEAT | Keep, but say in the text that H0 is the pre-pass hit chain on the same decode. |
| 19 | `OUTLINE_PLAN_2026-11-05.md:22` (plan, not paper) | "aggregate of the strip's own charge and delayed copies of its neighbours'" | Retired copy-kernel wording (CLAUDE.md "Reconstruction basis"); the paper's §3 text itself is correct (`03_hits_fail.tex:5-9`) | STRUCTURE | Reword the plan's claim if it is reused (e.g. in the abstract). |
| 20 | `rerun/history/LESSONS.md` lesson 145; `rerun/PASS1_STATUS_2026-10-30.md` | (pointers from Paper II's `\sectionstate`) | No map1 addendum; lesson 145 says no per-mount bow, overtaken by the 11-24 maps that Dylan accepted | STRUCTURE | Add a map1 addendum and a lesson row (not Paper II text; for the synthesis). |

## 2. Verified still correct

- Every figure in `papers/paper2/figures/` is byte-identical to its declared source (cmp), so nothing was regenerated
  at the source without being copied.
- **kernel_forms** (11-01) and **angled_kernel** (11-01): made after the final SPS oscillator rule (10-31, `ee1b9b5b`)
  and from model-free stacks; unaffected by 93/5/2 (relabel only), the 486/780 strips, the insulator or map1. c2 < c1
  in both views (X 0.19, Y 0.26), consistent with `02_signal_formation.tex:17-19`.
- **known_angle** (11-01): its inputs (`tan_known.py`, `vbox.py`) unchanged since; the 11-20 93/5/2 rerun (`932ad7fb`)
  regenerated only Paper III's known_angle and `sps_resim.json`, not this figure. Only |tan| is used (COORDINATES 4b).
- **forward_model** (11-18): pass-1 `sat_det3` bundle, σ0 0.30, Dp 0.023, rc_D_y 3.82e-4, v 35.8; equal to PARAMETERS
  §2 (lines 70-72) and to Paper II tab:calib. The RC kernel is the physical one (no c1/c2).
- **tab:calib** (`04_forward_model.tex:87-91`): σ0, Dp, D_RC, v and K for A–E match PARAMETERS lines 70-79 and 121.
  kw 1.00–1.08 (line 70) matches PARAMETERS line 123. SPS Dp 0.0049–0.0054, 1.6 %, 74/81 % match PARAMETERS line 93-95.
- **tab:tiers** W 1.04/1.01 on chamber A is the "no bow" convention that Paper I v5 cites from Paper II; consistent.
- Lessons checked against Paper II text: hits never used for geometry except to show the bias (L52/54, `03_hits_fail.tex`
  explains the aggregate correctly); dead channels censored (L73/L120, `04:27`); physical RC kernel and no fitted
  couplings (L92, `04:21-22`); c2 < c1 (L79 superseded by RAW 0.19/0.26); v from the column duration, not Magboltz
  (L113/L115, `04:63-64`, `04:97-99`); one σ0 = 0.30 for both views (L136, `04:59`); kernel per condition (`04:102-104`);
  the old "~1° physics floor" withdrawn (L53, `05:2`); headline on the interior (L119, `09:4`); M3 + scattering ≈ 0.05°
  (L138); model locked, X asymmetry not modelled (L146/L149, `04:118-128`); SPS gas 93/5/2 (no 95/3/2 anywhere in the
  text); y convention and pointing rules are not exercised by Paper II (bench frame, |tan| only at SPS).
- K = −0.77 ± 0.13 (`04:132`): not in PARAMETERS; the −0.74 → −0.58 in `rerun/paper1_gap/sharing/README.md` is
  d ln v / d ln T, a different quantity, so no conflict.
- Insulator in the `\askStephan` (25 µm polyimide + 28 µm prepreg = 53 µm) matches the 12-14 detector description.

## 3. NEEDS-RECOMPUTE details

| item | script | inputs | cost | can it move a headline? |
|---|---|---|---|---|
| #9 toy_floor markers | `papers/paper2/figs/make_toy_floor.py` | already-current `papers/paper1_v2/figs/out/angle_resolution_v2.json` (map1) | seconds | Yes for the figure: the measured points drop from ~0.95° to ~0.70°, so the gap to the 0.35° floor halves. |
| #6 fleet figure and §9 comparison | `rerun/paper1_floor/hits_arm.py`, W angles swapped to `Analysis_pass1/<row>/wft/map1/events.parquet` by event id (the join `rerun/calib/phimap/map1/angles_cv.py` does for Paper I; CV variant) | rr1 hits pkls + effbudget rays + frames (not on the desktop: fetch from EOS by xrootd, a few hundred MB) | ~1 h including the fetch; table level, no refit | Yes: W falls ~0.1–0.25° on A, B, C, D; H0 unchanged. The "W 0.73–1.56°" range and the "below tab:fleet" sentence change. |
| #8 §5 decomposition | `rerun/paper1_floor/analyze.py` (+ boot outputs) with map1 angles | same frames, map1 tables; the bootstrap (59 ± 10 %) used condor (`boot_*`) | analysis level: ~1 h; the bootstrap re-score may need its per-event outputs re-joined, not re-run | Yes: the map removes ~0.6° in quadrature on A X, so the "0.69/0.54° unexplained" and "0.56–0.65° remainder" will shrink, possibly a lot. |
| #10 toy σ0 | `rerun/model_audit/ws_floor/floor_toy.py` (det3 `full`, `full_bin20`, `no_diff`) with s0 = 0.30 | none (self-contained toy) | CPU minutes to an hour locally (desktop, no condor) | Probably not (diffusion dominates), but the "0.34–0.36°" could move by a few hundredths. |
| #1–#5 | none: requote from Paper I v5 / TR | `paper1_v5/sections/11_conclusions.tex:26`, `04_angle.tex:58-60`, `paper1_techreport/sections/T4_stability_timing.tex:35-38`, `T7_further_detail.tex:346-349` | text only | Yes (headline table). |

## 4. Planned figures with no current file (OUTLINE_PLAN table and `collection/INDEX.md` §9)

- §1 "the claim in one schematic": none.
- §2 kernel/sharing schematic that shows c2 < c1 (OUTLINE item 7): none; `sharing_cartoon` is the retired copy picture (#11).
- §4 `templates_perplane`, `share_decompose`/`event_fit`: exist only in `collection/3_model/` (rated B, older basis); not
  in `figures/`. The forward-model diagram now exists (`forward_model.pdf`, 11-18).
- §5 `floor_breakdown_det3`: only `collection/4_floor/` (old); `toy_floor` covers floor-vs-angle.
- §8 a real known-angle geometry schematic: none (#12).
- §9 `tracking_perf_all` (collection only) and the R10 cost table: none.
- INDEX §9 gaps still open: `x_asymmetry_figure`, `v_flatness_bias_vs_angle` (bias and implied v, H0 vs W),
  `seeder_performance_pass1`. `ladder_compression_fleet`, `tiers_H1_H2abc`, `threshold_neighbours` belong to Paper III now.
- `collection/INDEX.md` was last rebuilt 11-05 and predates the 11-18 figures and map1.
