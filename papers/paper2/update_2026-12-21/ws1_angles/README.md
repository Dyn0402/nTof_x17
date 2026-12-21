# WS1: the bench angles of Paper II on both footings (2026-12-21)

This folder carries out workstream WS1 of `papers/paper2/PLAN_2026-12-21.md`. Dylan decided (D1) that Paper II quotes
the bench angles with the per-mounting map as the headline, the same numbers as Paper I, and the angles with the bow
correction alone next to them. He also decided (D3) that chamber A carries the paper and that chambers B to E support it.

Every number below is in `results.json`, with its value, its uncertainty where one exists, the script that made it,
the input it read, and the Paper II line it feeds. `make_results.py` writes `results.json` from the result files in
`results/`, so the two cannot disagree. No paper prose was edited. The text changes listed here are proposals for the
text workstream (WS6).

## The three footings

We use three names for the three ways of turning the fitted transverse rate into an angle.

- **Map.** The per-mounting map of the drift direction (map1, 2026-11-24), cross-validated in five blocks of time. This
  is the angle of Paper I v5.
- **Bow only.** The pass-1 angle with the quadratic bow correction alone. This is the angle of the Paper II draft of
  11-18.
- **No map.** The conversion tan θ = (1e3 w − w0)/(k_w v), with no bow correction and no map. The tiers table and the
  event display of §3 use it.

## Step 1. The fleet table

We recomputed Paper I's five chamber angles from the per-event tables with Paper I's own functions
(`confirm_fleet.py`, which imports `papers/paper1_v2/figs/make_angle_resolution_v2.py` and
`rerun/calib/phimap/map1/angles_cv.py`). The recomputation agrees with Paper I's json
(`papers/paper1_v2/figs/out/angle_resolution_v2.json`, commit `38696106`) to 1e-9 for all ten numbers. On the same
tracks we also computed the bow-only angle.

| chamber | row | map X / Y [°] | bow only, same tracks X / Y [°] | bow only, all tracks X / Y [°] |
|---|---|---|---|---|
| A | Runs 1 + 2 (two-track re-pass), 25,400 tracks | 0.76 / 0.69 | 0.99 / 0.90 | same |
| B | 22 June long run | 0.80 / 0.90 | 1.04 / 1.13 | same |
| C | long run (railed tracks rescaled) | 1.08 / 1.35 | 1.26 / 1.51 | same |
| D | long run | 1.03 / 1.15 | 1.18 / 1.36 | 1.23 / 1.46 |
| E | long run, no map | 2.33 / 2.02 | 2.33 / 2.02 | 2.41 / 2.08 |

The statistical error of each map value is 0.005° on A and rises to 0.06° on E (`results.json`, `fleet_*_map`).

What the table means:
- On chamber A the map improves the resolution from 0.99/0.90° to 0.76/0.69°, by 23 % in both views.
- Chamber E has no map. Its map value is therefore its bow-only value. The change from the 11-18 table (2.41/2.08°) to
  2.33/2.02° comes only from leaving out the railed tracks (8 to 9 % of E's tracks), which Paper I decided on 11-24.
- On chamber D the railed tracks are 6 % (X) and 17 % (Y) of the tracks. Leaving them out moves the bow-only value
  from 1.23/1.46° to 1.18/1.36°. The map then moves it to 1.03/1.15°.
- The bow-only value of chamber B is 1.0448°, which rounds to 1.04°, not 1.05°. The 11-18 table and the technical report
  (`T7_further_detail.tex:5`) both print 1.05°.

We recommend that the bow-only column of tab:fleet uses the same tracks as the map column. Then the two columns differ
only by the map. The caption should say that the railed tracks of D and E are left out and that E has no map.

Ratio to the simulated floor (0.34 to 0.36°, `05_physics_floor.tex:6`): on chamber A the map gives 0.76/0.35 = 2.2 (X)
and 0.69/0.35 = 2.0 (Y). This is "about two times the floor", as in Paper I. WS2 owns the floor and the remainder.

Text changes implied:
- `sections/09_fleet_outlook.tex:15-27` (tab:fleet): two columns per view, map and bow only, values above.
- `sections/09_fleet_outlook.tex:4-6`: chambers A and B 0.69 to 0.90° with the map (0.99 to 1.13° with the bow only);
  C and D 1.03 to 1.35°; E 2.0 to 2.3°, without a map.
- `main.tex:36`, `sections/10_conclusions.tex:6-8`: "0.7 to 0.9° on the two uniform chambers" with the map.
- `sections/05_physics_floor.tex:12-13`, `main.tex:40`, `sections/10_conclusions.tex:15`: chamber A 0.76/0.69°, about
  two times the floor. Keep 0.99/0.90° as the bow-only value, since Paper I v5 (`04_angle.tex:83`) cites Paper II for
  "1.0° without the map".

## Step 2. The fleet figure

`fleet_map1.py` reruns `rerun/paper1_floor/hits_arm.py` with one change: the waveform arm W takes the map angle,
joined by event id. It imports `hits_arm.py` and `floorlib.py` and does not modify them. With `FLEET_ANGLES=pass1` it
reproduces `rerun/paper1_floor/results/fleet.json` of 10-31 exactly. The inputs (hits pickles of `Analysis_rr1`, the
effbudget rays and the floor frames, 83 MB) were copied from EOS with adler32 checks by `fetch_inputs.py` to
`$WORK_DATA/paper2_update/ws1/`. The whole run takes about 20 s.

Two choices follow Paper I. First, the railed tracks of D and E are left out of both arms. Second, the events of
chamber D's X view whose cross-validated map angle is undefined (117 frame events) are left out of both arms. Both arms keep
the convention of the 10-31 figure: the mean dependence on the reference angle and a cross-validated 40 mm tilt map are
removed, and s68 is taken over |d| ≤ 5°. The figure now uses the names A to E.

The new figure is `figures/fleet_map1.pdf`. It is installed as Paper II's `figures/fleet.pdf` through
`papers/figures.toml` (entry `fig.fleet`, source and note updated). The numbers are in `results/fleet_map1.json`.

| chamber | hits H0 X / Y [°] | W, map X / Y [°] | position H0 X / Y [µm] | position W X / Y [µm] | efficiency W − H0 [points] |
|---|---|---|---|---|---|
| A | 2.12 / 2.27 | 0.72 / 0.65 | 607 / 551 | 464 / 436 | +0.1 |
| B | 2.03 / 2.22 | 0.76 / 0.86 | 550 / 580 | 458 / 450 | −0.3 |
| C | 2.11 / 2.52 | 1.04 / 1.27 | 497 / 600 | 428 / 449 | +1.8 |
| D | 2.28 / 2.57 | 0.99 / 1.06 | 580 / 625 | 464 / 499 | +4.0 |
| E | 2.55 / 2.45 | 1.53 / 1.14 | 804 / 644 | 619 / 496 | +4.6 |

What the figure shows: the hit line has a resolution of 2.0 to 2.6°, and the waveform fit 0.65 to 1.53°. On the two
uniform chambers the hit line gives 2.0 to 2.3°. The map changes W by less than in tab:fleet, because this convention
already removes a 40 mm tilt map. On A, B and D, W falls by 0.03 to 0.09°. On C and E it rises by 0.00 to 0.04°.
On C, D and E the old arm was the v(t) arm, while the map angle is built on the pass arm, and E has no map.

Text changes implied (`sections/09_fleet_outlook.tex:31-37`):
- "the waveform fit 0.73 to 1.56°" becomes "0.65 to 1.53°"; "the hit line 2.0 to 2.6°" stays.
- "550 to 805 µm from the hits" becomes "500 to 805 µm" (the smallest is 497 µm, chamber C, X). "430 to 620 µm from
  the waveforms" stays.
- "the efficiency within 5 mm is the same within 1 to 5 points" becomes: the efficiency is the same within 0.3 points
  on A and B, and 2 to 5 points higher for the waveform fit on C, D and E.
- Drop "which is why these values are below those of tab:fleet". The values are still below tab:fleet, but now the
  reason is also the cut at 5° and the calibration run, not only the removed mean dependence. Proposed wording: "In this
  comparison both arms have the mean dependence of the residual on angle and position removed, and s68 is taken over
  |d| ≤ 5°."
- Abstract `main.tex:36-37`: "where the hit line gives 2.0 to 2.3°" on the two uniform chambers.

## Step 3. The tiers table

`papers/paper2/hits_daq/tiers_map1.py` scores the same planes of tab:tiers with the map angle. It first reproduces the
table's own W, H0 and H2c numbers from the per-plane tables and stops if any differs by more than 1e-9. It writes
`hits_daq/results/tiers_map1_det3.json`. `hits_daq/make_tiers_table.py` now adds a block "Chamber A, W with the angle
map of the mounting" with the W columns filled and the hits and H2c columns shown as "--". The existing rows are
unchanged. `tables/tiers.tex` is regenerated, and Paper II builds with it (14 pages, checked in a scratch directory).

| chamber A | W, no map | W, bow only | W, map | in5 with the map | steep with the map |
|---|---|---|---|---|---|
| Run 1, X / Y | 1.04 / 1.01° | 0.93 / 0.85° | 0.71 / 0.64° | 97 / 97 % | +0.02 / +0.01° |
| Run 2, X / Y | 1.04 / 1.01° | 0.94 / 0.85° | 0.73 / 0.66° | 97 / 96 % | +0.04 / +0.02° |

Indicative numbers, not in the table: if the per-plane correction of the map (tan_map − tan_W) is added to the other
two tiers, H2c goes from 1.20/1.28–1.29° to 0.87–0.91/0.99–1.00° (in5 unchanged, 84 to 86 %), and the hit line H0 goes
from 2.06–2.11/2.61–2.68° to 1.98–2.07/2.59–2.65°. This is only an approximation, because the map was fitted to the
residuals of W. The conclusion of §6 does not change: with the map applied to both, 96 to 97 % of the W planes are
within 5° against 84 to 86 % for H2c.

Text changes implied:
- Caption `sections/06_hits_vs_waveforms.tex:46-56`: add "In the first block W is converted without the bow correction
  and without the angle map (tan θ = (1e3 w − w0)/(k_w v)). The second block gives W with the angle map of the mounting,
  the angle of [Paper I]."
- `sections/06_hits_vs_waveforms.tex:15`: "the waveform fit reaches 1.0° without the angle map and 0.7° with it".
- `sections/06_hits_vs_waveforms.tex:16`: "The two runs agree to 0.07° in every column" fails once (H2c steep X,
  −0.05 against +0.11°). With the map block the W columns agree to 0.02°.

## Step 4. The event display of §3

`event_display_map1.py` gives the fit angle of the displayed event (Run 1, event 6693) in every footing.

| view | reference | hits | fit, no map (in the figure) | fit, bow only | fit, map (production) | fit, map (cross-validated) |
|---|---|---|---|---|---|---|
| X | 8.99° | 10.36° | 8.73° | 8.87° | 8.40° | 8.36° |
| Y | 8.33° | 10.44° | 8.09° | 8.38° | 7.96° | 7.92° |

The audit's 8.40/7.96° is the production map angle, which is in sample for this event. Paper I quotes the
cross-validated angle, 8.36/7.92°. At one decimal these are 8.4/8.0° and 8.4/7.9°.

We also applied the figure's selection rule on the map footing, with d = tan_map − tan_ref in place of tan_W − tan_ref.
The rule then picks another event (Run 2, event 49971), and event 6693 falls to rank 189 of 2,082. The event is
therefore "the most typical" only on the no-map footing.

Recommendation: keep the figure and its numbers, and say "without the angle map" in `sections/03_hits_fail.tex:11-12`
and in the caption (`:26-28`). The point of the figure is the hit line (10.4°), which does not depend on the footing.
If Dylan wants the map angles, the figure has to be remade on the event the rule picks on that footing.

## Step 5. The toy_floor figure

`papers/paper2/figs/make_toy_floor.py` read the measured points from Paper I's `angle_resolution_v2.json`. That file
changed to the map angles on 11-24, after the figure was made (11-18, bow only). A rebuild would therefore have moved
the measured points silently, from 0.91–1.07° to 0.66–1.01°. We checked that the 11-18 figure is exactly the bow-only
json (`angle_resolution_v2_pass1.json`).

The script now reads a pinned snapshot, `papers/paper2/figs/inputs/toy_floor_measured.json`. The snapshot holds the
folded points of both footings, the source file of each, its footing label and its sha256. `--refresh` rewrites the
snapshot on purpose, checks that each source file carries the expected footing label, and prints which points moved.
The figure now draws both footings: the map in chamber A's colour, the bow only in grey.

| chamber A, |angle| bins with ≥ 200 tracks | X [°] | Y [°] |
|---|---|---|
| map | 0.68–1.01 | 0.66–0.93 |
| bow only | 0.91–1.07 | 0.85–1.06 |

Text change implied: the caption of fig:toy_floor (`sections/05_physics_floor.tex:39-43`) names the two sets of
markers, "with the angle map of the mounting" and "with the bow correction only (grey)".

## Step 6. The statements of §7

`sec7_map.py` recomputes the three statements of `sections/09_fleet_outlook.tex:7-10` on Paper I's selection and
statistic, on both footings. It agrees with Paper I and its technical report wherever they quote a number.

**Angle.** Chamber A, Runs 1 + 2, map:
- within ±16°, 0.66–0.84° (X) and 0.65–0.79° (Y);
- in the outer 4°, 0.81–1.07° (X) and 0.90–0.96° (Y), with 53 to 337 tracks per bin.

Paper I v5 (`04_angle.tex:58-60`) says "between 0.65 and 0.85°" and "0.9–1.1° in the outer 4°". The first agrees. The
second does not quite: the X bin at −17° (337 tracks) is 0.81°. On the bow-only footing chamber A gives 0.90–1.08° (X)
and 0.84–0.98° (Y) within ±16°. Chamber B with the map gives 0.68–0.97° (X) and 0.83–1.01° (Y) within ±16°. Paper I
gives no such numbers for D, so "within 0.15° on A, B and D" cannot be requoted for D.

Proposed text: "On chamber A the resolution stays between 0.65 and 0.85° for track angles between −16 and +16°, and
it rises to 0.8–1.1° in the outer 4°, where each bin holds 50 to 340 tracks."

**Drift field.** Chamber A at 490 V, drift voltage 500 to 1100 V, about 650 tracks per point:
- map: 0.68–0.78° (X) and 0.66–0.80° (Y);
- bow only: 0.92–0.97° (X) and 0.87–1.00° (Y) on the scan rows (0.98° in X with the Run 1 operating point).

At 300 V the charge column does not fit in the readout window, and the resolution is 2.0° in both views, without a map.
These agree with the technical report (`T4_stability_timing.tex:35-39`).

**Gain.** Chamber A, mesh voltage 425 to 505 V, map:
- 0.68–0.81° (X) and 0.62–0.74° (Y), with an angle scale of 0.995 to 1.005;
- from 510 to 525 V, where nearly every track saturates, 0.86–1.09° (X) and 0.85–1.08° (Y);
- bow only, 425 to 505 V: 0.91–1.03° (X) and 0.80–0.96° (Y).

These agree with the technical report (`T7_further_detail.tex:346-349`) and with Paper I's `gain_scan.csv`. The
statement of Paper II that the resolution "degrades by 30 to 50 % towards the top" is wrong on chamber A. The resolution
is flat while the charge grows 13 times, and it worsens only above 505 V.

Proposed text for `sections/09_fleet_outlook.tex:8-10`: "On chamber A the resolution does not change with the gain.
It stays within 0.68–0.81° (X) and 0.62–0.74° (Y) from 425 to 505 V, while the charge of a track grows by a factor of
13. It worsens only from 510 V, where nearly every track has a saturated strip. The resolution is also constant with
the drift field, 0.68–0.78° (X) and 0.66–0.80° (Y) from 177 to 390 V/cm." The gain scans of B and D exist only on the
bow-only footing; we propose to drop them.

### The field convention

The technical report gives the same drift scan as 167–367 V/cm in one place (`T4_stability_timing.tex:37`, angle) and
as 177–390 V/cm in another (`T4_stability_timing.tex:51-54`, time). The drift voltages are 500 to 1100 V. 167–367 V/cm
divides them by the design gap of 30 mm. 177–390 V/cm divides them by chamber A's measured gap, 28.19 ± 0.19 mm.

We recommend the measured gap: 177–390 V/cm for chamber A, and in general the drift voltage divided by the measured gap
of the chamber. The reasons are the following.
- Paper I v5 already uses it. Its gas section measures the gap (28.19 mm, `05_gas.tex:43,50`) and plots the drift
  velocity against the field on that gap (`05_gas.tex:72`). The time part of the technical report also uses it.
- A field is compared with Magboltz and with the other chambers. On the design gap the field of chamber A is 6 % too
  low, which is larger than the effects the drift scan is used to show.
- Only the angle paragraph of the technical report (`T4:37`) uses 30 mm. It is the one to change, by the owner of the
  technical report, not by this workstream.

With this convention Paper II's "166 to 366 V/cm" (`09_fleet_outlook.tex:10`) becomes "177 to 390 V/cm". The same rule
applied to the SPS rows of chamber E gives 28.6 ± 0.5 mm (`rerun/det4_gap/README.md`), so the labels of the tiers
table (191–243 V/cm on 28.8 mm) would become 192–245 V/cm. We did not change those labels, because the gap of
chamber E is part of Dylan's pending decision D2 on the known angle.

## Disagreements with the audit

- The audit expected W in the fleet figure to fall by 0.1 to 0.25° on A to D. In the figure's convention it falls by
  0.03 to 0.09° on A, B and D, and rises by 0.00 to 0.04° on C and E. The 40 mm tilt map of that convention already
  removes most of what the per-mounting map removes.
- The audit's event-display and tiers numbers with the map (8.40/7.96°; W 0.72/0.65°) are the production map angles.
  Paper I's footing is the cross-validated angle: 8.36/7.92° and W 0.71–0.73/0.64–0.66°.
- The audit did not note that the event-selection rule picks another event on the map footing.

## Open questions for Dylan

1. Tiers table: should H0 and H2c also get the map correction (indicative numbers in Step 3), or does the table show W
   with the map next to the uncorrected tiers, as now?
2. Event display: keep it "without the angle map" (recommended), or remake it on the map footing with another event?
3. Fleet table: is the bow-only column on the same tracks as the map column (recommended), or on all tracks as on 11-18?
4. Field convention: the measured gap (recommended) or the design gap. The technical report has to follow the choice.
5. For the owner of Paper I (not changed here): "0.9–1.1° in the outer 4°" (`04_angle.tex:60`) has one X bin at
   0.81°, and B's bow-only value is 1.04°, not 1.05° (`T7_further_detail.tex:5`).

## Files

Created in this folder: `fetch_inputs.py`, `fetch_h2c.py`, `confirm_fleet.py`, `fleet_map1.py`,
`event_display_map1.py`, `sec7_map.py`, `make_results.py`, `results.json`, `results/*.json`, `figures/fleet_map1.{pdf,png}`.

Created or changed elsewhere in Paper II: `hits_daq/tiers_map1.py` (new), `hits_daq/results/tiers_map1_det3.json`
(new), `hits_daq/make_tiers_table.py`, `tables/tiers.tex`, `figs/make_toy_floor.py`, `figs/inputs/toy_floor_measured.json`
(new), `figs/out/toy_floor.{pdf,png,json}`, `figures/toy_floor.pdf`, `figures/fleet.pdf`, `figures.toml` (entries
`fig.toy_floor` and `fig.fleet`).

Data: `$WORK_DATA/paper2_update/ws1/` (hits, rays, frames, h2c; about 100 MB, copies of EOS files).

To rerun everything:

    ~/.venvs/xrd/bin/python papers/paper2/update_2026-12-21/ws1_angles/fetch_inputs.py
    ~/.venvs/xrd/bin/python papers/paper2/update_2026-12-21/ws1_angles/fetch_h2c.py
    .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/confirm_fleet.py
    .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/fleet_map1.py
    (cd papers/paper2/hits_daq && ../../../.venv/bin/python tiers_map1.py && ../../../.venv/bin/python make_tiers_table.py)
    .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/event_display_map1.py
    .venv/bin/python papers/paper2/figs/make_toy_floor.py
    .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/sec7_map.py
    .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/make_results.py
    .venv/bin/python papers/make_figures.py paper2 --only fleet && .venv/bin/python papers/make_figures.py paper2 --only toy_floor
