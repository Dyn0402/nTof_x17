# Charge sharing across the board: the X-strip velocity and the X neighbor asymmetry (2026-11-30)

A fresh look at the two items that Paper I states as not understood about the gap of chamber A (Sec. 5.1; since
2026-11-30 the text is in appendix `app:gapsurface`):
the velocity of the X strips varies across chamber A more than the gap explains (d ln v / d ln T = −0.74 against −0.41),
and we do not know what changes the cathode between mountings.

Report: [`report.html`](report.html) (`make_report.py`). Numbers: `results/results.json`, `results/mountings.json`.
Nothing in the reconstruction, the bundles or the paper was changed.

## Verdict

- **The X-strip velocity is explained by the charge sharing.**
  - In near-vertical tracks, the charge on the two neighbors of the central X strip (f1) falls by 8 % per 100 mm along x on
    chamber A (−0.070 ± 0.003 per 100 mm), from about 1.05 to 0.80 across the interior. The forward model uses one footprint
    for the whole chamber.
  - Cell by cell, the X velocity residual follows f1 (r = 0.73 and 0.79 in the two runs). It does not follow the neighbor
    asymmetry (r = 0.0 and −0.2).
  - A controlled re-fit of 1,600 Run 1 tracks with the X footprint of the model changed by ±15 % moves the fitted velocity
    by −0.76 ± 0.04 % and +0.63 ± 0.05 %. This is the response that the cell maps show (12.9 ± 0.8 % per unit of f1 against
    15 and 18 % in the data). The χ² of the wider footprint gets worse at +x (+16 %) and better at −x (−3 %).
  - With the sharing term removed, the audit's estimator (`results/results.json`, `slopes`) gives a smooth X ratio of
    −0.58 ± 0.02 on 8×8 cells, from −0.74 ± 0.02. The Y strips give −0.45 ± 0.03. An estimator without cells gives
    −0.58 → −0.46 for X and −0.49 for Y. A difference of about 0.1 remains in the audit's estimator.
  - The sharing belongs to the board: in the 25 June mounting (other cathode shape, 500 V) the gradient of f1 along x is
    −0.053 ± 0.013 per 100 mm, and the Y maps are the same too.
  - On chamber B, whose sharing gradient is along y, the prediction with chamber A's response takes the χ² of the five
    coefficients of ln(v_x/v_y) from 68 to 8. Chamber E: 27 to 17. C has too few tracks. D fails (faulty X half).
- **The sharing and the X neighbor asymmetry (Paper I appendix `sec:xasym`) are one effect.** On each board one registration
  phase describes both (sharing = cosine, asymmetry = sine). Period 760 mm on A, 357 mm on E (almost a full period across
  the board, better than two free quadratics), 444 mm on B (mostly along y). These are pitch differences of 0.1 to 0.2 %
  between the resistive strips and the X strips.
- **The Y strips show the same kind of effect, partly described.** The far-neighbor charge of the Y strips changes across
  the board, and the Y velocity follows it. The one spreading constant of the model gives a response about 2.7 times too
  small.
- **The cathode: not identified.** New facts: chamber A has a third drift-time map at n_TOF; chamber C kept its map from
  the bench to n_TOF (r = 0.88); on the bench the mounting and the drift voltage of chamber A changed together (25 June is
  the only 500 V data that fits in the record), so the data do not separate them.

## How to run

`W=$WORK_DATA/nTof_x17/paper1_gap_sharing` (override with `SHARING_WORK`). All scripts run from this directory with the
repo venv (`../../../.venv/bin/python`) unless said.

1. Inputs that must exist:
   - the gap study's work directory (`../audit/d_lib.py: WORK`): pass-1 tables of all rows, the two waveform caches of
     chamber A (`build_sat_det3`, `build_g_det3_wknd`; `../README.md` "How to run" rebuilds them, Run 2's are on EOS
     `x17rerun/paper1_gap/caches/`), the audit's cell maps (`audit/b/maps.pkl`) and n_TOF fields (`audit/r2/fields.pkl`);
   - the staged Run 1 inputs of `rerun/m3_pointing` (`stage_reco.py`), for the re-fit.
2. `~/.venvs/xrd/bin/python fetch_s4.py` copies the S4 caches of chambers B, C, D, E from EOS (270 MB).
   For the 25 June mounting of chamber A: `~/.venvs/xrd/bin/python mirror_row.py c26__mx17_det3_day_6-25-26__long_run__mx17_3 $W/mirror`
   (2.6 GB), then `build_cache.py <same key> $W/mirror $W/build625`. The mirror can be deleted afterwards.
3. `refit_setup.py`, then `./refit_run.sh` (seven variants, about 4 min each with 10 jobs), then `model_shape.py`.
4. `analyze.py` (about 10 min: bootstraps), `mountings.py`, `figs.py`, `make_report.py`.

## Files

| file | what |
|---|---|
| `lib.py` | paths, the shape observables of near-vertical tracks, smooth and cell maps |
| `fetch_s4.py` | EOS → `$W/s4/` |
| `mirror_row.py`, `build_cache.py` | waveform cache of any pass-1 row (used for the 25 June mounting) |
| `refit_setup.py`, `refit_run.sh` | the controlled re-fit (bundles differ in one sharing parameter) |
| `model_shape.py` | f1, f2, f3 of the forward model as a function of its sharing parameters |
| `analyze.py` | everything on the sharing → `results/results.json` |
| `mountings.py` | bench and n_TOF drift-time maps of each chamber → `results/mountings.json` |
| `figs.py`, `make_report.py` | figures and `report.html` |

## Definitions

- **Near-vertical view:** a track with |tan θ| < 0.06 in that view, at least 30 mm inside the active area, no sample above
  3400 ADC in the view.
- **f1, f2, f3:** charge of the two first, second, third neighbors of the strip with the most charge, divided by the charge
  of that strip (sum over samples 3 to 29). **a_Q** = (Q₋₁ − Q₊₁)/(Q₋₁ + Q₊₁), −1 being the neighbor at lower position.
  The dependence on tan θ, tan² θ and on the amplitude is removed per view.
- **Velocity residual of a view:** ln v of the view minus −0.405 × ln T (the change expected from the gap).
- **Response S:** change of the fitted ln v per unit by which the real sharing exceeds the model's. Measured with the
  re-fit: −(change of ln v) / (change of f of the model).

## Limits

See section 10 of the report. The main ones: about 0.1 of the X ratio remains unexplained in the audit's estimator; in the
25 June mounting the sharing reproduces the gradient of ln(v_x/v_y) along x but not its curvatures; the Y effect is partly
described; the registration phase is an interpretation, with no direct measurement of the resistive strips.
