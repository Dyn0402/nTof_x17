# Analysis view r5: chamber D from 18 to 30 ms with the common mode of the working channels

**The default view of pass 2 since 2026-12-27** (`pass1_tracks.VIEW_OF_PASS`). EOS: `july_beam/Analysis_pass2/stage3_r5` and `triggers`; stage 2 of the new fits: `Analysis_pass2_liveD`.

Result of the full pass (condor 4894187, 3227 of 3227 jobs good; `check_r5.py`, output `check_r5.txt`, all 543 tables):
- Nothing changes outside chamber D at 18-30 ms.
- Gated tracks of D without a signal in its wall: 66 -> 7 % at 20-21 ms and 24 -> 3 % at 22-23 ms (dedicated pulses). After 30 ms it is 1.2 %.
- Tracks of D that point to the source, divided by those of A and relative to 30-74 ms, dedicated / parasitic: 0.28 / 0.49 (20-21 ms), 0.65 / 0.88 (22-23), 0.92 / 0.96 (24-26), 0.99 / 0.97 (28-30).
  `cal/early_efficiency.csv` holds these numbers as the efficiency of D, with an assumed 3 % for a change of the true D / A with time. **Use it for rates of D before 30 ms**, and not `acc_blocked`.
- Between 21 and 26 ms D finds 4 to 13 % fewer tracks than the working channels predict. Even and odd runs agree. The cause is open.

After the flash many channels of D are blocked. In pass 2 they spoil the common mode of their chip, and false tracks appear. `ntof_reco.py --ringing live_cm`
(`rerun/ntof/ringing/live_cm.py`) takes pedestal, noise and common mode from the working channels only and tells the fit which channels are blocked.
A fit that lies on blocked channels only counts as not plausible (`supported()`).

1. `trigger_times.py OUT`: time since the flash of every trigger, one small table per sub-run.
2. `condor/live_window.sub`: one acquisition per job, 1 core. `--window-ms 18 30` restricts the fits only. Pedestal, noise and common mode still use every trigger.
3. `merge_live.py --live STAGE2_LIVE --out OUT`: D rows inside the window from live_cm, everything else from `stage3_r4`. The calibrations of pass 2 are used unchanged.
   Column meanings are at the top of the script. Select the result with `X17_PASS1_VIEW=<OUT>`.
4. `cal/acc_blocked.csv`: expected share of tracks on working channels for A, C and D, by pulse class (`ded` = 6e12 protons and more) and time.
   Since 27 December it holds the campaign average: 20 acquisitions of runs 79-162, scaled to 292 acquisitions (role `eblock`, `rerun/ntof/holistic2/roles/eblock/`).
   A strip counts as working from half of its late pick-up on. D is given in steps of 0.5 ms from 14 to 26 ms (`finer_d.py`). Before 8 ms the table describes the strips and not the
   efficiency of pass 2 (observed/predicted 0.64-1.19). For A and C use the efficiency of role `eeff` there.

**What `cal/early_efficiency.csv` holds for** (round 8, 2026-12-30): tracks of A and C in time with their own trigger and at the fired wall group
(`pass1_tracks.efficiency_selection`), per own-arm trigger, without live time. All pointing tracks together contain unrelated ones, 3 (A) and 5 % (C) more
in dedicated than in parasitic pulses at 8-9 ms, and 30 (A) and 10 % (C) more at 5-6 ms. Either make the cut and divide by its late acceptance (0.961 A, 0.895 C), or subtract the
unrelated tracks. The dedicated values rose by at most 0.9 %: accidental wall x plastic coincidences within the 6 ns of the own-arm flag are no lost tracks.

Closure test of step 3: fed with the pass-2 stage 2 and the pass-2 medians of chi2/dof (`--chi2-median`), it gives back `stage3_r4` exactly.
Limit: `pass1_tracks.read` with the unmapped or frozen angles rebuilds `gated` from the r4 rules only; apply `d_shape_ok` there yourself.

Measured on test acquisitions of runs 104 and 145 (2026-12-26):
- One job takes 1.9 h (longest 2.2 h), 1 core and 1.2 GB. The 3227 beam acquisitions take about 6,000 core-hours.
- (With the first table, runs 104 and 145 only.) From 24 ms on, D / A divided by `acc_blocked` agrees with its value after 30 ms. At 20-24 ms it is 0.84 +- 0.05 of it, so rates there need this extra factor.
- At 30 ms the rate has a step of -0.9 +- 0.5 % (live_cm +2.3 %, `d_shape_ok` -3.1 %), the charge -5.4 % (corrected in `q_rel`, not in `q_total`), and the angle none (< 0.001).
- The fits depend on the type of worker node: the same acquisition gives another p0 (> 0.5 mm) in 1-2 % of the paired views on another type.
