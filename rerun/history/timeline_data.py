"""timeline_data.py -- the curated history of the MX17 bench + SPS analysis (2025-11 -> 2026-10-28), one source for
LESSONS.md and the timeline slide note (make_timeline_deck.py).

Compiled 2026-10-28 from git log (1127 commits), the memory notes, HANDOFF.md, RERUN_PLAN / CHECKS / FINDINGS /
FOLLOWUPS / the follow-up REPORTs, mx_june_wft/*.md, sps_beam_test_26/ and the published notes, then checked against
main at 4427b39 (file:line in `where`).  Edit here, then `python rerun/history/make_timeline_deck.py`.

STATUS: how the final from-scratch chain respects the lesson
  chain  built into the code / registry by default (no switch)
  down   a downstream step of the pass (S3-S6, REPROCESSING_TODO C) -- iterate after the pass
  lim    a stated limitation (no new data; CLAUDE.md)
  doc    a rule or a decision that lives in a document, nothing to execute
  sup    superseded by a later lesson (named in `where`)
  open   not yet in the chain: a step of PASS_PLAN_2026-10-28.md
  fixed  was left behind; fixed on 2026-10-28 (this compilation)
"""

AREAS = {
    'inputs': 'Decode, hits & inputs',
    'ref': 'M3 reference & alignment',
    'model': 'Detector model & kernel',
    'fit': 'Fitter & seeding',
    'calib': 'Calibration constants',
    'chan': 'Channel layer',
    'gas': 'Gas, drift & geometry',
    'sps': 'SPS det4 (H4)',
    'qa': 'Efficiency, quality & QA',
    'process': 'Process & provenance',
}

PERIODS = [  # (start, end, label)
    ('2025-11-27', '2026-06-14', 'Before the bench'),
    ('2026-06-15', '2026-07-23', 'June bench, hits era'),
    ('2026-07-24', '2026-08-31', 'Waveform-first & SPS'),
    ('2026-09-01', '2026-10-22', 'Physical model'),
    ('2026-10-23', '2026-10-28', 'Re-run week'),
]

# (date, title, area) -- the timeline graphic
MILESTONES = [
    ('2025-12-09', 'Software from the Nov-Dec beam test committed', 'process'),
    ('2026-01-27', 'First MX17 cosmics plotted', 'qa'),
    ('2026-03-21', 'Strip-map connector fix; first hits micro-TPC', 'inputs'),
    ('2026-05-21', 'x/y = the coordinate a strip measures', 'inputs'),
    ('2026-06-18', 'June QA suite; ZS kills M3; 90 deg frame swap', 'ref'),
    ('2026-06-23', 'Common-mode subtraction on; det2 rescued', 'inputs'),
    ('2026-06-28', 'Weekend det3 becomes the headline run', 'qa'),
    ('2026-07-05', 'M3 v2 producer (stale-channel bug fixed)', 'ref'),
    ('2026-07-13', 'M3 recipe chi2<1, NClus=4; active area measured', 'ref'),
    ('2026-07-24', 'June reprocessed with the matched-filter analyzer', 'inputs'),
    ('2026-07-25', 'Relative significance floor fixes the reco regression', 'fit'),
    ('2026-07-28', 'Decision: geometry from waveforms, never hit times', 'model'),
    ('2026-07-29', 'wft package; det3 gate 93.5 %', 'fit'),
    ('2026-07-30', 'Drift-gap study: det3 dished, det2 flat', 'gas'),
    ('2026-08-01', 'SPS H4: det4 inverted-connector map', 'sps'),
    ('2026-08-03', 'DREAM RAW packet loss; decoder eventID fix', 'inputs'),
    ('2026-08-12', 'MPGD26 freeze; w0/kw revert found', 'calib'),
    ('2026-08-13', 'June fleet rerun; SPS resolution 176 um', 'sps'),
    ('2026-08-21', 'c2>c1 kernels retired; ordering gate', 'model'),
    ('2026-09-15', 'Rule: positions from pointing, not shape', 'process'),
    ('2026-10-02', 'NNLS q_sum runaway; column guard', 'fit'),
    ('2026-10-09', 'Physical RC kernel written', 'model'),
    ('2026-10-10', 'Gas settled: beam O2 + 1.5 % H2O, bench dry', 'gas'),
    ('2026-10-14', 'y mirror fixed; axis signs pinned to external facts', 'process'),
    ('2026-10-16', 'Dataset declared final', 'process'),
    ('2026-10-19', 'Timing-free gaps; X +-1 asymmetry; papers to LaTeX', 'gas'),
    ('2026-10-23', 'Re-run plan; June re-decoded (fa80c06) + re-hit', 'inputs'),
    ('2026-10-24', 'Waveform fit cannot set v: v from timing', 'calib'),
    ('2026-10-25', 'phys model fixes det4; det7 X pogo asterisk', 'model'),
    ('2026-10-26', 'Dead masks everywhere; loss budget; satstudy', 'chan'),
    ('2026-10-27', 'Model audit F1-F22; ONE reconstruction', 'fit'),
    ('2026-10-28', 'Round 3; fe recipe; bow review; LM fitter', 'calib'),
]

# (date, area, lesson, what the chain must do / where it lives, status)
LESSONS = [
    # ---------------------------------------------------------------- before the bench / June hits era
    ('2026-03-21', 'inputs', 'FEU connector to detector connector map fixed; the 63-ch connector inversion is correct '
     '(off: corr 0.947 -> 0.913).', 'common/Mx17StripMap.py used unmodified by every chain', 'chain'),
    ('2026-05-21', 'inputs', 'x/y names the coordinate a strip measures, not its direction; mx17_m1_map.csv regenerated.',
     'common/ maps', 'chain'),
    ('2026-05-12', 'inputs', 'ADC saturation at ~4096 seen on bright strips.',
     'saturated samples censored (W4); SAT_SOLVE on (wft/model.py:120)', 'chain'),
    ('2026-06-17', 'ref', 'The ArIso 6-16 run is zero-suppressed: alignment fails, gain warms up over ~4 h.',
     'excluded (pass_registry: excluded / manifest tier C)', 'chain'),
    ('2026-06-18', 'ref', 'ZS also suppresses the M3 FEU: 4 % clean tracks instead of 55 %. Root cause (7-05) a '
     'stale-channel bug in the M3 producer, fixed in v2.', 'v2 rays only; no bench ZS rows in the pass', 'chain'),
    ('2026-06-18', 'ref', '"Alignment fails" was a 90 deg strip-map/M3 frame swap plus a handedness flip.',
     'one rotation from det_orientation.z, REF_X_SIGN=+1 (mx_june_wft/01_alignment.py:38,86)', 'chain'),
    ('2026-06-18', 'ref', 'Alignment z-scan was hard-coded; it railed for the bottom slot.',
     'scan DET_PLANE_Z +-60 mm per row (01_alignment.py:43-52)', 'chain'),
    ('2026-06-18', 'ref', 'FEU slots move between nights (z=702: FEU 7/8 or 6/8).',
     'per-row feu_x/feu_y from the manifest (inputs.py plan, stage_job.py:128)', 'chain'),
    ('2026-06-18', 'ref', 'Fitted z sits 11-12 mm above nominal in both slots (714 vs 702): an M3 z-origin '
     'bookkeeping offset, not a scale error.', 'z is fitted, never pinned to nominal; nothing may use manifest det_z '
     'as truth', 'doc'),
    ('2026-06-18', 'qa', 'The DAQ saves only events with a hit, so an M3 ray with no DREAM event is a real miss; the '
     '"matched denominator" was withdrawn.', 'all clean rays inside the eventId span (02_efficiency.py:133,171)', 'chain'),
    ('2026-06-18', 'qa', 'det1 is sparky (6.5 % of events carry 89.5 % of the hits) and was never calibrated.',
     'det1 rows excluded (10 rows)', 'chain'),
    ('2026-06-18', 'qa', 'det2 6-17 has a half-dead X (FEU 7 reads ch 0-255 only).', 'skeptical class', 'chain'),
    ('2026-06-19', 'process', 'Outputs keyed run/subrun/det; without subrun, caches collided.',
     'stage_job.py:118', 'chain'),
    ('2026-06-22', 'inputs', 'eventId restarts every subrun; two acquisitions in one subrun need pedestals matched by stamp.',
     'one row = one subrun; rehit groups by date_time_fnum', 'chain'),
    ('2026-06-23', 'inputs', 'Common-mode subtraction (CNS) on, pedestal RMS after CNS: det2 goes from "broken" to '
     '75.7 %.', 'plain-median CM in hits (rr1_cm0) and in wft.io (not optional)', 'chain'),
    ('2026-06-24', 'ref', '6-23 M3 degraded: a pedestal basename bug in m3_tracking_control.',
     'v2 rays; det3 6-23 skeptical. det4 6-23 rows are still "consistency": check their M3 counts', 'open'),
    ('2026-06-24', 'chan', 'g_det4 (6-24) inherited the 6-23 pedestal taken with FEU 6 conn 7-8 unplugged: '
     'significance there inflated ~1.7x.', 'seeding only (wft has its own pedestal); check seeding on conn 7-8', 'open'),
    ('2026-06-26', 'qa', 'Five det6/det7 HV-scan points (455/460/470/475/490 V) were still "RAW only, need M3" on 7-06.',
     'raw on EOS (30 files each), never decoded: not in any registry. Recover (S0b) or exclude with a reason', 'open'),
    ('2026-06-28', 'inputs', 'det3 6-27 01H29 is a 1277-event false start whose eventIds collide with 01H34.',
     'excluded (rerun/inputs.py:51-53)', 'chain'),
    ('2026-06-28', 'qa', "A 25 mm efficiency-map kernel hides det4's ~12 mm stripes.",
     'fine kernel (~8 mm) for det4/6/7 maps in 04_maps / paper figures', 'down'),
    ('2026-07-01', 'qa', 'The high-HV efficiency roll-off is sparking (spark_frac, > 50 strips).',
     'spark veto > 50 seeding hits (wft/seed.py:32; GD kept it)', 'chain'),
    ('2026-07-05', 'ref', 'M3 chi2 is unweighted sum r^2 (mm^2); 2-point fits are junk; drop-layer rescue +25 % rays.',
     'v2 rays stand (RERUN_PLAN §9)', 'chain'),
    ('2026-07-13', 'ref', 'Golden M3 recipe: chi2 < 1.0 and NClus = 4 (sigma 0.63 -> 0.47 mm).',
     'passed explicitly everywhere (qa_config.py:45-46; wft/cli.py:39; 01-04)', 'chain'),
    ('2026-07-13', 'qa', 'Measured active area: Y passivated ~18-20 mm per edge, X sharp.',
     'common/mx17_active_area.py; interior >= 30 mm fiducial for headline numbers (§10.4)', 'down'),
    ('2026-07-05', 'ref', 'M3 never sparks but records +54 % clusters when the MX17 sparks.', '-', 'doc'),
    # ---------------------------------------------------------------- waveform-first + SPS
    ('2026-07-24', 'inputs', 'Matched-filter analyzer (a1cce79, --mf 5): +40 % hits, det4 x4.8; a worktree build '
     'never a shared checkout.', 'rr1 hits regenerated with --tps 60 --mf 5 (CHECKS:252)', 'chain'),
    ('2026-07-24', 'inputs', 'Stale duplicate output trees (det4/, det_4day/, june_tests dups).',
     'excluded rows', 'chain'),
    ('2026-07-25', 'fit', 'Per-plane relative significance floor (>= 0.10 x the strongest strip) before clustering; an '
     'absolute floor is wrong.', 'wft/seed.py:24,77', 'chain'),
    ('2026-07-25', 'fit', 'Spark veto counted on strips after the floor (det3 spark_frac 17 % was noise).',
     'seed.py', 'chain'),
    ('2026-07-26', 'model', 'Hit times are aggregates of a strip and its delayed neighbours: the drift ladder '
     'compresses 20-30 %, reads ~4 deg steep, estimator-independent.', 'RECONSTRUCTION_BASIS.md; CLAUDE.md', 'doc'),
    ('2026-07-28', 'model', 'Never reconstruct position, angle or depth from combined_hits times; hits only for '
     'candidates and QA.', 'every geometric number from wft tables', 'chain'),
    ('2026-07-26', 'model', '"The ~1 deg per-event floor is physics" (toy closure).',
     'WITHDRAWN 10-27 (F3): floor 0.30-0.35 deg; per-chamber tan_floor in the bundle', 'sup'),
    ('2026-07-29', 'fit', 'det3 gate passes only with the candidate-cluster seeder (93.47 %).',
     'wft/seed.py fit_plane_candidates', 'chain'),
    ('2026-07-29', 'qa', '"wft beats hits by +10-31 pt" compared against stale caches: parity to +4 really.',
     'compare only floor-corrected caches', 'doc'),
    ('2026-07-29', 'calib', 'A free v slides along the v-sharing degeneracy; angles stay unbiased.',
     'v from timing, never a waveform chi2(v) (C17)', 'chain'),
    ('2026-07-29', 'inputs', 'det4 6-24 mixes 32- and 37-sample windows in one file.',
     'set_nsamp per window (wft/reco.py:505)', 'chain'),
    ('2026-07-29', 'qa', 'chi2/dof < 300 is an amplitude cut in disguise (drops 36 %).',
     'relative flag 5x table median per view, never a headline gate (reco.py:36)', 'chain'),
    ('2026-07-29', 'calib', 'w0/kw measured in a corridor are biased; re-measure from the production reco.',
     'W0KW node under the final bundle (make_pass_dag.py:89)', 'chain'),
    ('2026-07-30', 'gas', 'det3 charge column 27.9 mm and dished; det2 flat 30.5 mm; absolute gap +-1 mm.',
     'superseded by the timing-free gaps (10-19)', 'sup'),
    ('2026-07-31', 'chan', '62 % of det4 never amplifies (fixed ~35 mm stripes); no HV fixes it.',
     'stated limitation (REPROCESSING_TODO D); H4 stripes as opt-in mask only', 'lim'),
    ('2026-08-01', 'sps', 'Every det4 plug at H4 is inverted: pos = (conn-1)*49.92 + (63-local)*0.78 (24.5 -> 0.46 mm).',
     'det4_sps_map in sps_build_cache.py:18; never Mx17StripMap.map_hit for SPS', 'chain'),
    ('2026-08-01', 'sps', 'Mount/gas epochs: flat, 25.64 deg, CF4 change with flush transient, 15.465 deg, ...',
     'one sps_registry row per (dataset, plateau) with mount + gas', 'chain'),
    ('2026-08-02', 'sps', 'Sys PedRun Threshold is global: det4 at 4 sigma moved the uRWELLs too.',
     'zs_sigma per row; read differences, not absolutes', 'chain'),
    ('2026-08-03', 'sps', 'TAX stopper times every access; run_63 straddles one (flat tail).',
     'run63 split in the registry', 'chain'),
    ('2026-08-03', 'inputs', 'DREAM RAW loses 21-24 % of sample groups (FEU bandwidth); lost markers fused events.',
     'fa80c06 decoder; RAW zeros censored as missing (sps_reco.py)', 'chain'),
    ('2026-08-04', 'sps', 'The ">3.8 us window wall" was pile-up + two oscillating channels (510, 372) + no baseline.',
     'ch 510 in the H4 layer; ch 372 is NOT: check and add', 'open'),
    ('2026-08-05', 'gas', 'SPS flush tau 2.3-4.6 h; a ~1 % water floor never flushes; v(CF4)/v(CO2) = 1.14.',
     'SPS gas fit (TODO C)', 'down'),
    ('2026-08-08', 'gas', 'Response-sim effective drift gap 30 mm (decided, not re-opened).',
     'u_window = (0.30,1.60) x 30 mm / v (F7)', 'chain'),
    ('2026-08-09', 'model', 'wft theta is the mirror of the detector-local frame (Geant sign_z = -1).',
     'name the frame of every signed angle (sim vs data)', 'doc'),
    ('2026-08-11', 'calib', 'Free t0 has a 60 ns tooth ambiguity; sigma 5 ns prior seeds rather than arbitrates.',
     'superseded by the fe latency pin (calibrate.py:362)', 'sup'),
    ('2026-08-12', 'chan', 'Dead channels: censored in the fit (unknown charge, not zero).', 'wft/calib.py dead', 'chain'),
    ('2026-08-12', 'calib', 'A merge silently reverted w0/kw in plane_fit and load/save dropped them: angle bias.',
     'tan = (w - w0)/(kw v) (reco.py:519); bundle carries w0/kw; open bundle.json, not the meta echo', 'chain'),
    ('2026-08-12', 'process', 'A non-idempotent promotion step destroyed the 7-30/31 golden parquets.',
     'every move idempotent; promotion refuses a second pass', 'doc'),
    ('2026-08-13', 'ref', "LCG_105's uproot mis-resolved NClus on v1 rays: 55 % of events off-recipe.",
     'LCG_110 lock venv; matched lists built in-job with the recipe', 'chain'),
    ('2026-08-13', 'sps', 'det4 sigma ~176 um at normal incidence; the bench ~500 um is M3 multiple scattering.',
     'S4 spatial resolution on the waveform fit', 'down'),
    ('2026-08-13', 'sps', 'X/Y strip multiplicity difference is the ZS threshold; count absent strips as zero.',
     '-', 'doc'),
    ('2026-08-18', 'model', 'c2/c1 = 0.45 from the beam cross-relation; bench chi2 is blind to the ordering.',
     'phys RC kernel (no fitted copy amplitudes); check_kernel_ordering at load/save', 'chain'),
    ('2026-08-19', 'calib', 'Beam bundles must drop the bench t0_abs (it pins the beam t0).',
     'sps_reco.py and wft_beam clear t0_abs', 'chain'),
    ('2026-08-19', 'calib', 'Frozen w0/kw were stale against the frozen reco (det7 kw_y 9 % off).',
     'w0/kw re-measured on every own-v row', 'chain'),
    ('2026-08-28', 'process', 'The deck HV curve read 29-June files: two "explanations" grew around a stale CSV.',
     'date every reduction; --check/closure modes; figures from figures.toml', 'down'),
    ('2026-08-28', 'qa', 'det3 angular optimum 455-470 V; a chi2 gate flatters resolution by dropping saturated planes.',
     'quote angles over every fitted plane', 'down'),
    # ---------------------------------------------------------------- physical model (Sep - Oct 22)
    ('2026-09-15', 'process', 'Positions from pointing (band crossing), never from the shape of a distribution '
     '(0.3-3.7 vs 32-65 mm per efficiency tilt).', 'CLAUDE.md rule', 'doc'),
    ('2026-10-02', 'fit', 'Unregularised NNLS gives unbounded charge to columns the readout cannot see (30 % of n_TOF '
     'tracks).', 'COL_GUARD = 0.01 built in (model.py:127)', 'chain'),
    ('2026-10-08', 'fit', 'Steep-track "mirror" fits are a missed chi2 basin.', 'PIVOT_START built in (reco.py:86)', 'chain'),
    ('2026-10-09', 'model', 'Physical RC kernel: prompt footprint sigma0, RC spread along the resistive strips (Y), '
     'drift diffusion; Y better on all five chambers.', 'build_matrix_rc', 'chain'),
    ('2026-10-09', 'gas', 'Five stack rules: no pulse alignment; RAW drops = NaN; ZS additive; smooth Magboltz eta; '
     'single-field plateau degenerate.', 'S4 stack scripts must enforce them (cloud_basics)', 'down'),
    ('2026-10-10', 'gas', 'Beam loses late charge to O2 (~160 ppm) + 1.5 % H2O; bench 0.6-1.0 % H2O, no O2.',
     'no attachment term in reco; SPS gas fit (TODO C) for any charge/D_T/v(E) result', 'down'),
    ('2026-10-11', 'sps', 'SPS kernel constants survive the O2 (sigma0 +2/+7 %, D_rc -6 %).',
     'det4 D_rc,y = 2.2e-4 from the beam used on the bench', 'chain'),
    ('2026-10-12', 'gas', 'Bench drift fields were all "250 V/cm": really 347/208/243.', 'E = V/gap in S4', 'down'),
    ('2026-10-14', 'process', 'Stage-3 y was mirrored 9-07 to 10-13; self-consistency tests are blind to a mirror.',
     'pin every axis sign to an external fact (COORDINATES.md); bench/SPS tan_y sign check in S4', 'down'),
    ('2026-10-16', 'process', 'Dataset final: no new runs; unanswerable = stated limitation.', 'CLAUDE.md', 'doc'),
    ('2026-10-17', 'gas', 'X width excess is mostly ADC saturation; det3 +160-260 um/sqrt(cm) left unexplained.',
     'widths/charge from unsaturated events; det3 +100, others +-100 um/sqrt(cm) systematics', 'down'),
    ('2026-10-19', 'gas', 'Timing-free gaps: det3 28.08, det2 31.12, det4 30.48, det7 29.44 mm; det6 28.',
     'v = gap/T, E = V/gap; det6 v x 28/30', 'chain'),
    ('2026-10-19', 'calib', 'Saturation: censoring keeps angle and position; charge reads 5-12 % low.',
     'charge results from unsaturated events only (W4)', 'down'),
    ('2026-10-19', 'model', 'X +-1 strip asymmetry 0.13 x centre at ~114 ns, mechanism unknown.',
     'symmetric model frozen; wft.xasym as a +- systematic in S4 (no script yet)', 'down'),
    ('2026-10-19', 'chan', 'Every stack uses bad_set incl. the inclined-track holes; det7 ~20 more dead X.',
     'channel layer in the bundles (W3)', 'chain'),
    # ---------------------------------------------------------------- re-run week
    ('2026-10-23', 'inputs', 'Five June nights decode differently with fa80c06 (0.1-0.4 % fused triggers, incl. g_det4).',
     'every June row from decoded_root_fa80c06 (inputs.py)', 'chain'),
    ('2026-10-23', 'inputs', 'Independent decoder: 1278/1278 files identical; <= 0.23 % incomplete events.',
     'incomplete events out of every efficiency denominator (02_efficiency.py:156)', 'chain'),
    ('2026-10-23', 'inputs', 'Hits re-made: plain-median CM (rr1_cm0); masked CM lost 0.5-30 pt of matching.',
     'rr1_cm0', 'chain'),
    ('2026-10-23', 'fit', 'Depth grid 18 x 60 ns too short on slow nights.', 'K = 24 (30 at drift <= 500 V) per row', 'chain'),
    ('2026-10-23', 'calib', 'The calibration reference came from the hits alignment: v biased 3-15 %.',
     'calibration cache from the waveform alignment (build_cache_wft.py)', 'chain'),
    ('2026-10-24', 'model', 'Masked common mode in the fit: no gain. Not adopted; shifts carried as systematics.',
     'CM_MASK = 0 (io.py:36)', 'chain'),
    ('2026-10-24', 'calib', 'The waveform chi2 is flat along v: the fit cannot measure v; the column duration can.',
     'v = timing v; vrefit --keep-v folds kw (ladder v = angle scale)', 'chain'),
    ('2026-10-24', 'chan', 'det7 X strip map is correct: pogo shorts, pickup and crosstalk on connectors 0-3.',
     'quote det7 X from ch 256-511: applied in NO downstream script yet', 'open'),
    ('2026-10-25', 'model', 'phys: sigma0, Dp, D_rc from physics, not the fit; det4 ladders back on timing v, chi2 '
     'halves.', 'superseded in part by fe (one sigma0 0.30)', 'sup'),
    ('2026-10-25', 'ref', 'det3 outliers vs M3: M3 at fault ~0.8 % (bent tracks); showers are not M3 failures.',
     '-', 'doc'),
    ('2026-10-25', 'qa', 'Headline numbers on the interior (>= 30 mm from the edge).', 'downstream cut', 'down'),
    ('2026-10-26', 'chan', 'One dead-channel treatment everywhere; seeder bridges dead strips.',
     'bundle dead list + DEAD_SEED (seed.py:52)', 'chain'),
    ('2026-10-26', 'qa', 'Efficiency loss budget at 5 mm / 3 mm, per view and X+Y.',
     'rerun/effbudget/budget.py on the pass tables', 'down'),
    ('2026-10-26', 'fit', 'Noise bands (fixed chamber patch, 2-19 % of triggers): censor and re-seed.',
     'model.py:157-164 band censoring', 'chain'),
    ('2026-10-26', 'fit', 'Head-on rule (2 strips >= 20 sigma) and cross-view rescue: +0.3-3.7 pt, no fakes.',
     'HEADON_SIG / HEADON_RESCUE built in', 'chain'),
    ('2026-10-26', 'fit', 'Second particles are knock-ons from material above; trigger-track rule 80 % vs 54 %.',
     'downstream selection on the candidates sidecar (Dylan 10-28)', 'down'),
    ('2026-10-26', 'fit', 'Saturated delta blobs: a blob term does not help (71 -> 74 %); keep multi-start.',
     'per-channel / bottom rails NOT in wft (one sat_adc 3550): stated, not blocking', 'lim'),
    ('2026-10-26', 'process', 'ONE reconstruction for all detectors, not a pile of WFT_* switches (Dylan).',
     'switches retired to wft/diag.py; stage_job refuses overrides', 'chain'),
    ('2026-10-27', 'calib', 'Bench t0 = one trigger latency (C - 10 ns x ftst); pinning improves position 4-31 %.',
     'latency cache + --pin-t0: only in hand scripts (fe_unify2), not the DAG', 'open'),
    ('2026-10-27', 'model', 'RC kernel was a 5 ns staircase in t0.', 'RC_T0_INTERP built in (model.py:133)', 'chain'),
    ('2026-10-27', 'calib', 'dt_xy stale by one 60 ns bin; x-y gate failed on 15-44 % of single tracks.',
     'W0KW nodes must pass --table: they do not (make_pass_dag.py:89,112,130)', 'open'),
    ('2026-10-27', 'calib', 'Per-chamber tan_floor (F3); per-event errors are floors.', 'set_w0kw --angles', 'chain'),
    ('2026-10-27', 'sps', 'SPS: H4 channel layer by position; ZS zeros are measured zeros, RAW zeros missing.',
     'sps_mask h4; ZS_CENSOR False', 'chain'),
    ('2026-10-27', 'sps', 'SPS 25.64 deg slope = the fit own column to +4 %; absolute beam v needs an independent gap.',
     'stated limitation; K margin +15', 'lim'),
    ('2026-10-27', 'fit', 'Two-track fit on with a 4-pitch minimum (det6 false splits fixed).',
     'reco.TWO_TRACK = True (reco.py:677); RERUN_PLAN §10.6 "off" is stale', 'chain'),
    ('2026-10-27', 'gas', 'Gas drifts within a run: det4 -7 %, det6 +10 % (column duration).',
     'v(t) per time block after the pass (TODO C); timestamp + acq_tag in every row', 'down'),
    ('2026-10-27', 'model', 'Chamber bow: drift tilt solid; bow block cuts angle s68 0.07-0.56 deg.',
     'bow block on all five, refit by the same recipe (Dylan 10-28): not in the DAG', 'open'),
    ('2026-10-27', 'model', 'One sigma0 = 0.30 mm for both views (resistive-sheet spread).',
     'set_w0kw --sigma0 0.30,0.30: not in the DAG; make_phys_bundle still writes 0.238/0.343', 'open'),
    ('2026-10-28', 'model', 'Gain map not needed (FD 0.55 deg withdrawn); 14 weak/hot channels moved into the masks.',
     'flank test + waveform display of the 14 channels before the archive', 'open'),
    ('2026-10-28', 'ref', 'M3 + multiple scattering = 0.05 deg: bench angles are the chamber own.', '-', 'doc'),
    ('2026-10-28', 'calib', 'Own v for every row with >= 500 clean triggers (117 own, 37 inherit).',
     'make_registry.py -> pass_registry.csv', 'chain'),
    ('2026-10-28', 'qa', 'chi2/dof flag = 5 x the table median per view (blind on det4 and det7 X).',
     'quality_flags; SPS stage does not write it yet', 'open'),
    ('2026-10-28', 'qa', 'Spark veto stays at > 50 seeding hits; det4 row still running.',
     'GD det4 job (lxplus) to score', 'open'),
    ('2026-10-28', 'model', 'Bow skeptic review: depth 1.2-1.9 +-0.4 mm; det6 map reco-biased; det7 X faulty half.',
     'paper wording (REPORT, 08b_bow.tex, slide note) to update', 'down'),
    ('2026-10-28', 'fit', 'The fit is variable projection; LM is a drop-in on pinned-t0 bundles at 0.45x cost.',
     'merge lm-varpro only if the fleet gate (running) passes', 'open'),
    ('2026-10-29', 'model', 'Bow = one block per chamber from its golden row, no per-mount/per-run bow (Dylan); tan form '
     'transfers across drift fields; every dataset of every chamber improves (det3 -0.07..-0.21 deg, positions 33/34).',
     'PASS_PLAN CAL3 BOW2 (rerun/calib/bow_node.py) + W0KW --bow-json; reco stores x/y_bow_h; wft.compat.mesh_position '
     'uses p0 - tan h; gate bow_finalize.py --manifest. The bow block stays in the pass; "no per-mount" is superseded '
     'by the per-mounting angle maps (2026-11-24 lesson)', 'sup'),
    ('2026-10-29', 'model', 'No extra model-shape parameter: none wins on det3 (T15); the centre/+-1 error is symmetric '
     'about the track, so it cannot move angles (T16). Separate Y template worse on all five.', '-', 'doc'),
    ('2026-10-29', 'model', 'Clipping all samples >= ~1200 ADC (SAT_CAP) helps the ANGLE (det3 X -0.06 on clean tracks) '
     'but costs the CHARGE (x-y charge sigma 0.054 -> 0.072, pairing power down): bright samples are mis-modelled, not '
     'uninformative.', 'not adopted: the simple model is locked (DECISION_2026-10-29.md)', 'doc'),
    ('2026-10-29', 'model', 'The held-out plane-fit harness cannot pass a likelihood change alone: the bright-sample cap '
     'wins there on all 14 datasets, but in the full reconstruction it loses det6 0.8 pt and det7 1.6 pt of efficiency '
     '(clipped near-vertical columns refit as steep lines in seeded windows). And a fix can flip sign with the drift '
     'field: the per-strip amplitude nuisance is neutral at 1000 V, +0.20 deg at det3 500 V.',
     'recipe not adopted (ERROR_MODEL.md "Decision"); every model change now goes through held-out on det3 500/700 V + '
     '6-25 + 6-28 (make_satfin_dag.py) AND the full-reco gate (make_gate_dag.py) before adoption', 'doc'),
    ('2026-10-29', 'model', 'The simple model is locked (Dylan): noise-only weights, 3550 clip rule, one static footprint, '
     'no cap, no per-event width, no shape term, no rails. Capping and a width per event are not physically convincing; '
     'the measured cost is ~0.05 deg on det3 (5 % of s68) and nothing in charge or efficiency. Nine known simplifications '
     '(bright-sample over-trust, centre-strip under-fill 5-11 %, saturated planes +0.2-0.3 deg, the 3550 rule, F4 '
     'compression) are carried as stated limitations.',
     'rerun/calib/saturation/DECISION_2026-10-29.md; model.py docstring; REPROCESSING_TODO §D', 'lim'),
    ('2026-10-28', 'process', 'Every calibration from scratch, templates included; no audit intermediates.',
     'new calibration phase in the pass DAG (PASS_PLAN §2)', 'open'),
    ('2026-11-05', 'process', 'The "usual EOS read errors" were not a flake: condor jobs imported the 14k-file lock venv '
     'through the workers\' EOS FUSE mount, and about half of all job starts died (Errno 5 / cannot read file data / '
     'status 126; clusters 4618427-30: 947 starts for ~380 jobs). max_retries hid it for a week.',
     'every job runs ~/bin/lockpy (rerun/condor/lockpy: sha256-checked tarball staged into scratch, byte-identical '
     'output); a PreToolUse hook and an lxplus condor_submit shim refuse EOS-FUSE software (claude-skills); '
     'rerun/condor/README.md', 'chain'),
    ('2026-11-05', 'process', 'n_TOF reco output is not bit-reproducible across condor worker nodes: the same job on two '
     'nodes differs in the last digits (angles ~1e-5 deg, positions ~1e-6 mm; error columns of near-singular fits much '
     'more). Same node: byte-identical. The earlier "bit-identical to the desktop" was the same hardware.',
     'compare pass outputs with a tolerance, never by bytes (rerun/condor/README.md)', 'doc'),
    ('2026-11-06', 'process', 'The "37 lost jobs, all EOS I/O" of the n_TOF pre-freeze were 32 wall-time kills: a run_79/81 '
     'beam acquisition takes more than the 8 h of flavour workday at 4 cores, and condor_qedit MaxRuntime does not extend '
     'a running job. The cause was assigned from the failure seen the day before, not from the 009 abort events.',
     'ntof.sub defaults to flavour tomorrow; before naming a cause, read the event code and reason of each failed job in '
     'the user log (009 abort, 012 hold, 004 evict) (rerun/condor/README.md "What went wrong on the n_TOF pass")', 'chain'),
    ('2026-11-08', 'inputs', '5 of 31,496 re-decoded files were cut on EOS (each on a 64 KiB boundary) by cp through the '
     'FUSE mount, with exit 0, a passing size check and EOS calling them healthy. analyze_waveforms then exited 0 on the '
     'cut file with a pedestal-only hits file.',
     'eosput / eosio (xrootd, server-checked adler32) in redecode and rehit; root_complete on inputs; audit_eos.py. '
     'ntof_stage.sh still reads and writes with cp (unchanged while the pass ran): audit_eos.py outputs at the end of '
     'the pass, then move it and the bench/SPS job scripts to eosio', 'open'),
    ('2026-11-10', 'process', 'With max_materialize, each batch of newly materialised jobs on bigbird101 got CERN\'s '
     'requirements transform a second time from 11-09 on (PreVerRequirements chain cyclic, two variants): 0 of ~5,300 '
     'slots matched and the main cluster sat idle three times (6-8 h each) until repaired with condor_qedit. Clusters '
     'fully materialised at submission (198 jobs under maxmat 2000) were never hit. Cause on CERN\'s side presumed, not '
     'confirmed. The AFS user log also stopped syncing for days, so 001/005 counts from it were wrong.',
     'rerun/ntof/condor/fix_req_cycle.sh + watch_pass1.sh (cluster-specific); for the next large submission do not use '
     'max_materialize: submit fully materialised chunks or a DAG with maxidle, and account with condor_history when the '
     'user log is behind', 'doc'),
    ('2026-11-14', 'process', 'One flat AFS log directory shared by 25 clusters since 11-04 reached the AFS directory '
     'limit (64,449 name slots; a name over 15 characters takes two) at 35,557 entries. Every file creation then failed '
     'with errno 27 "File too large", and condor held 205 finished main jobs (code 12) with their stdout lost, although '
     'quota was 75 % and every file small. Their EOS outputs were complete. Shorter names (the side cluster\'s '
     '4636420.NNN.out) still fitted, which hid the pattern.',
     'ntof.sub takes logdir= (one directory per submission); the lxplus condor_submit shim refuses a submission whose AFS '
     'log directory would pass 25,000 entries; lxstore status lists directories filling up (claude-skills)', 'chain'),
    ('2026-11-20', 'process', 'n_TOF pass-1 stage 3 carries the v(t) angles beside the frozen ones (tanx_vt next to tanx), '
     'but every downstream script of the is2 era reads the plain names: left alone they would have run on the frozen v '
     'and the old 0.6 acceptance, silently.',
     'one analysis view (rerun/ntof/stage3/vt_view.py: <col> = <col>_vt, tan_raw = tan, k = 1) and paths.STAGE3 / '
     'paths.RECO as the only names downstream code uses (rerun/ntof/PASS1_DOWNSTREAM.md)', 'chain'),
    ('2026-11-20', 'model', 'The Geant4 digitiser (ntof_cosmics/g4_digi) generated its signal with the retired copy-kernel '
     'model, drew t0 from free-t0 fits and seeded without dead-channel bridging, so it could not stand in for the pass-1 '
     'reconstruction (RC kernel, pinned t0, DEAD_SEED): its DIGI response and the capsule-pose toy were the is2 chain\'s.',
     'digitise.plane_waveform_rc (RC point-charge generator, as build_matrix_rc), t0 = the bundle pin + a pass-1 '
     'residual, dead bridging; run_pass1.sh (synthetic muons close: scale 1.00 x / 1.03 y, y/x charge 1.05 vs 1.04)',
     'chain'),
    ('2026-11-20', 'fit', 'Pass 1 reconstructs two tracks in one plane: same-chamber pairs x2.8 (A) / x2.2 (C), with a '
     'close-pair (< 40 mm) excess over event mixing that vertexes less often than mixed pairs, i.e. looks like split '
     'single tracks. The two-track contract (split-ab, F) was set on the is2-era bundles.',
     'treat pass-1 pair fractions as upper bounds until Geant4 through the pass-1 reco (run_pass1.sh) gives the fake-'
     'pair rate per separation (PASS1_DOWNSTREAM.md, same-chamber section)', 'open'),
    ('2026-11-24', 'model', 'One bow block per chamber is not enough for the angle: a per-mounting spline map of the '
     'drift direction over the chamber (bow[\'phi\'], fitted on the interior of each mounting, cross-validated in five '
     'time blocks) lowers the bench angle s68 on every mapped mounting (chamber A 6-27 X 0.92 -> 0.69 deg, Y 0.82 -> '
     '0.61 deg) and passes every gate against pass 1. Dylan accepted it on 11-24; Paper I quotes only these angles, '
     'Paper II both (D1, 12-21). No map on chamber E, A 6-22/6-23, B 6-17 and the A 100/300 V rows.',
     'wft/bow_phi.py; rerun/calib/phimap/map1/ (build_map1.py, GATES.md); EOS Analysis_pass1/<row>/wft/map1/ '
     '(x/y_tan_theta, pass-1 value kept as x/y_tan_pass1); addendum in rerun/PASS1_STATUS_2026-10-30.md', 'chain'),
]

# (claimed, claim, corrected, by what)
WITHDRAWN = [
    ('2026-06-17', 'ArIso: "detector noise-dominated"', '2026-06-18', 'ZS killed M3 tracking (producer bug)'),
    ('2026-06-17', 'det1/det2 "alignment totally fails"', '2026-06-18', '90 deg frame swap + handedness'),
    ('2026-06-22', 'efficiency is pedestal-limited (flat 3 sigma)', '2026-06-23', 'CNS, then the matched filter'),
    ('2026-06-23', 'det3 needs drift >= 700 V', '2026-07-04', 'det3 was water-saturated before 6-24'),
    ('2026-06-24', 'det4 is gain-limited, raise HV', '2026-07-31', '62 % never amplifies (stripes)'),
    ('2026-06-29', 'det6 X plane dead', '2026-07-29', 'degenerate hits fit; wft 2.28 deg'),
    ('2026-07-26', '~1 deg per-event floor is physics', '2026-10-27', 'F3: floor 0.30-0.35 deg'),
    ('2026-07-29', 'wft beats hits by +10-31 pt', '2026-07-29', 'stale caches: parity to +4'),
    ('2026-08-01', 'SPS >3.8 us window wall', '2026-08-04', 'pile-up + oscillating channels'),
    ('2026-08-06', 'fitted c2 > c1 kernels', '2026-08-21', 'beam cross-relation c2/c1 = 0.45'),
    ('2026-08-12', 'tau_y_fac explains the Y angle bias', '2026-08-12', 'w0/kw silently reverted'),
    ('2026-08-13', 'track angle explains the bench 500 um', '2026-08-13', 'M3 multiple scattering'),
    ('2026-08-26', 'HV slot lever-arm gap, low-V turn-on', '2026-08-28', '29-June stale CSV'),
    ('2026-10-05', 'bench and beam both lose deep charge', '2026-10-10', 'stacking artefacts; beam-only O2'),
    ('2026-09-07', 'stage-3 y orientation', '2026-10-14', 'mirror found by cosmic timing'),
    ('2026-10-12', 'X width excess is the gas', '2026-10-17', 'mostly ADC saturation'),
    ('2026-10-23', 'C2 = freeze r06', '2026-10-25', 'physical RC kernel'),
    ('2026-10-24', 'det7 X map scrambled', '2026-10-24', 'pogo shorts + crosstalk'),
    ('2026-10-25', 'two-track fit off for production', '2026-10-27', 'on with a 4-pitch minimum'),
    ('2026-10-26', 'W5: no t0 prior', '2026-10-27', 'bench t0 pinned to the latency'),
    ('2026-10-27', 'gain map 0.55 deg on det4', '2026-10-28', 'stripes mis-modelled as noise'),
    ('2026-10-27', 'bow 1.5-2.3 +-0.2 mm, 3 independent routes', '2026-10-28', '1.2-1.9 +-0.4, routes share the fit'),
]

# left behind / found today: (id, item, verdict, action)
#   verdict: fixed | plan | doc | lim
FOUND = [
    ('L1', 'Pass DAG builds no calibration; fe bundles are hand-edited physmask bundles (laptop paths)', 'plan',
     'PASS_PLAN §2: calibration phase CAL0-CAL4 per golden chamber'),
    ('L2', 'W0KW nodes pass no --table: stale dt_xy / pairing, and abort on a bundle with a bow block', 'plan',
     'make_pass_dag: --table on finalize/vrefit W0KW; bow carried from the golden bundle'),
    ('L3', 'sps_reco kept the bench bow, v map and w0: the bench bow would be applied at H4', 'fixed',
     'dropped in sps_reco._init (same rule as wft_beam)'),
    ('L4', 'sps_reco gave the 15.465 deg run_61 rows tan(25.64 deg)', 'fixed', 'tan from the registry mount column'),
    ('L5', 'sps_registry / sps_build_cache text said WFT_ZS_CENSOR (code does the reverse)', 'fixed',
     'generator text fixed, registry regenerated (bundle column only)'),
    ('L6', 'SPS has no DAG, no timestamp / quality_flags', 'plan', 'PASS_PLAN §4: SPS phase'),
    ('L7', 'det6/det7 HV points 455-490 V: raw on EOS, never decoded', 'plan', 'S0b: decode + M3 + hits, or exclude'),
    ('L8', 'H4 oscillating ch 372 not masked (510 is)', 'plan', 'check and add to det4_sps_h4.json'),
    ('L9', 'det7 X ch 256-511 cut applied by no downstream script', 'plan', 'apply in 03/04/effbudget for det7'),
    ('L10', 'RERUN_PLAN §11 stale (phys, promote, code hashes, stage_job env, node counts)', 'doc',
     'banner pointing to PASS_PLAN'),
    ('L11', 'CLAUDE.md said "use calib_bundle_r06"; RECONSTRUCTION_BASIS kept "~1 deg physics floor"', 'fixed',
     'both corrected'),
    ('L12', 'RERUN_PLAN §10.5 states "most runs had no degrador rings"; bench state never audited', 'doc',
     'restated as a limitation'),
    ('L13', '10 non-excluded rows have no gas-time entry (det2 6-17 x8, det3 6-23 short, det3 6-26 quick)', 'plan',
     'confirm their inheritance before the pass'),
    ('L14', 'g_det4 seeding on FEU 6 conn 7-8 with the 6-23 pedestal (unplugged)', 'plan', 'check seeding occupancy'),
    ('L15', 'xasym +- systematic, stack rules, unsaturated-charge rule: no S4 script enforces them', 'plan',
     'listed under S4 with owners'),
]
