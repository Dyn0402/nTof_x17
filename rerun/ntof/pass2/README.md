# n_TOF pass 2: readiness (written 2026-11-30)

This folder holds what pass 2 needs on top of the pass-1 machinery (`../condor/`). The plan is
`../improve/phase4/CAMPAIGN.md` section 8, and the switches are judged by the phase-4 test campaign (sections 6 and 7
there). Dylan decides whether pass 2 runs and with which switches.

## State on 2026-12-16

All of A, C and D is done and audited. Stage 3 is not built. Plan: `AUDIT_PLAN_2026-12-16.md`.

## State on 2026-12-02

- **A and C are submitted** on code `6561d588`: clusters 4783314 (testmatch), 4783315 and 4783316 (workday), 7,874 jobs.
- **`floor30` is off on D** (Dylan): with `headon` and `t0prior` it cost D about 150 wall-confirmed late events net
  (`../improve/phase4/results/d_gates.csv`, rows `adopt1` and `adopt2`). The recipe was changed in code `9aef4870`. D is
  submitted after A and C finish, with `SUBMIT_D.txt` in the lxplus folder; the D job list itself did not change.

## State on 2026-12-01

- The test campaign finished (1,848 of 1,848 jobs, exit code 0) and is judged in
  `../improve/phase4/results/report.html`. The comparison chain ran on condor (`../improve/phase4/condor_chain/`).
- The recommended configuration is `ringing`, `headon`, `t0prior` and `floor30` on A and C, and `headon` and `t0prior`
  on D. `floor30` on D is Dylan's choice. `tctol`, `osc` and `seedrank` are not adopted.
- Its job lists are staged in `lxplus:~/x17rerun/ntof/pass2_2026-12-01/` and are not submitted. They were made with
  `make_pass2_jobs.py --code 77fb1d31 --switches ringing,headon,t0prior,floor30 --switches-d headon,t0prior`.
  The folder `alt_D_floor30/` there holds the D list with `floor30` on.
- `watch_pass2.sh` (here, and in that folder) is the pass-1 watch script with the clusters read from the log directories.
- Measured cost: about 70,000 core-hours for A, C and D with these switches.

## State on 2026-11-30

- **The phase-4 test campaign was submitted on 2026-11-30 at about 09:00**, on code `77fb1d31` (deployed
  `lxplus:~/x17rerun/code_77fb1d31`). There are 16 clusters and 1,848 jobs. The D clusters are 4778663 to 4778670 (ref,
  all, osc, floor30, t0prior, seedrank, headon, tctol), with `tomorrow` and `maxmat` 18. The A/C clusters are 4778671 to
  4778678 (ref, all, ringing, floor30, t0prior, seedrank, headon, tctol), with `workday` and `maxmat` 12. At most
  240 jobs run at once (960 cores). The logs are in `lxplus:~/x17rerun/ntof/pass1/p4jobs_77fb1d31/log_<cfg>_<AC|D>/`.
- **The local injection tests** for floor30 and t0prior (`../improve/t0_study/inject.py`, labels `_p4floor30` and
  `_p4t0prior`) were run on the desktop on the same day. The outputs are in `$WORK_DATA/ntof_pass1/ana/t0_study/inject/`.
- AFS was at 53 % and the 30-day ledger at 8,568 of 300,000 core-hours before the submission.

## The job lists

`make_pass2_jobs.py` writes the pass-2 job lists from the adopted switches, with the same rows, bundles and canon as
pass 1 (D beam rows on the L1 pin, run_104 D under `run104_D_L1/`). For chambers A, C and D there are 11,811 jobs
(3,937 acquisitions). The flavour comes from the pass-1 wall times, which were measured from `condor_history` of
clusters 4636418, 4636419 and 4677439:

| rows | pass-1 wall time (4 cores) | flavour |
|---|---|---|
| A and C of run_79 and run_81 (480 jobs) | median 11.6 h, maximum 22.8 h | `testmatch` |
| chamber D (3,937 jobs) | median 5.2 h, maximum 9.3 h | `tomorrow` |
| the other A and C rows (7,394 jobs) | maximum 5.9 h | `workday` |

The ringing correction made A and C about three times faster in the validation cluster. If it is adopted, the
run_79 and run_81 rows probably fit `tomorrow`, but we keep `testmatch` for them, because a killed job costs more.

Commands (on the desktop, then on lxplus):

    .venv/bin/python rerun/ntof/pass2/make_pass2_jobs.py --code 77fb1d31 --switches <adopted> --outdir $T
    ssh lxplus mkdir -p x17rerun/ntof/pass2_<date> && scp $T/* rerun/ntof/pass2/pass2.sub lxplus:x17rerun/ntof/pass2_<date>/
    # then the lines of SUBMIT.txt, in order, keeping the sum of maxmat x 4 below 1,000 cores

## Cost

Pass 1 cost about 176,000 core-hours for the canonical jobs, of which B was 38,000. Without B and with the ringing
correction on A and C, pass 2 is roughly 100,000 core-hours. That is about 4 to 5 days at the cap of 1,000 cores. This is an estimate:
the test campaign measures the ratio of `all` to `ref` per chamber, and that ratio replaces it.

## What Dylan decides before the submission

1. **Whether pass 2 runs, and with which switches.** The decision uses the test-campaign table (CAMPAIGN section 7).
2. **How the switches enter the code.** There are two options.
   - (a) Run on the tested code `77fb1d31` with the same `WFT_DIAG` string and `ntof_reco` arguments as the test. This
     is exactly what was tested, and needs no new deployment. However, each table's meta then records the switches as
     diagnostic overrides, which goes against the one-algorithm rule (RERUN_PLAN B1, `wft/diag.py`).
     `ntof_reco.py` records the overrides but does not refuse them.
   - (b) Make the adopted switches the code defaults, with the per-chamber values (tc tolerance, ringing on A and C) in
     the bundles or the registry. Then deploy the new commit, and check on about 400 events per chamber, on the desktop,
     that it gives the same candidates as (a). This takes about 2 h more on the day.
3. **Whether chamber B is re-reconstructed.** B was not in the test campaign. The seeder switches would act on B
   too, untested, and B costs about 38,000 core-hours. We suggest keeping B on pass 1.
4. **Roadmap 4.8** (the events table pairs the plane winners, `tan_err` at its floor, the bench `dt_xy` key) is not
   in the code. None of the three feeds the stage-3 positions or angles. We suggest deferring it and writing it down
   as a limitation, rather than adding untested code before the pass.
5. **The chamber distance** (`../improve/reaudit/MESH_DISTANCE.md`) enters only at stage 3, after the reconstruction.
   Decided 2026-12-17: 239.6 / 239.1 mm (for the simulation now; the analysis frame moves when the n_TOF work resumes).
   So it does not block the submission.

## Not ready yet

- The `osc` switch: the oscillating-channel bundles exist on the desktop for all ten D bundles
  (`$WORK_DATA/ntof_pass1/bundles/pf_osc/`), but only `D_E2_beam_L1` and `D_E2_cos` are on EOS (for the test). If
  `osc` is adopted, upload the other eight, check that the L1 pins are the L1 values, and pass `--osc-bundles`.
- The stage-3 chain for pass 2 (CAMPAIGN section 8, "After the reconstruction") is not scripted as one command yet. It
  is needed only once the reconstruction has finished.

## The injection tests of 2026-11-30 (code = HEAD, reco identical to `77fb1d31`)

We ran `inject.py` on run_145 stat090_0000, chambers A and C, again with the production floor, with the 30 mm local
floor (`_p4floor30`, full run: donors, control hosts and pair hosts) and with the t0 prior on split children
(`_p4t0prior`, pair hosts). The summaries are `ana_prod_rerun.txt`, `ana_p4floor30.txt` and `ana_p4t0prior.txt` in
`$WORK_DATA/ntof_pass1/ana/t0_study/inject/`.

- **floor30, single tracks.** The single-track table (acceptance, extra tracks, t0, tc, tan, for every shift) is
  identical to the production floor on A and C, to the last digit. This is expected. In an empty host the strongest
  strip of the plane belongs to the injected track itself, so the local and the plane-wide floor are the same. None of
  the 300 control hosts makes a gated track with either floor. Therefore this test cannot see the fakes that a local
  floor might add near a bright track in a busy event. The data comparison of the campaign (the wall fraction of
  the tracks only floor30 finds, CAMPAIGN section 7) is the only judge of those fakes.
- **floor30, pairs.** Both tracks of a pair more than 50 mm apart are found 87 ± 3 % (A) and 84 ± 3 % (C) of the time
  at |k| <= 1, against 76 ± 3 % and 71 ± 3 % with the production floor. This reproduces the 11-23 result.
- **t0prior, pairs.** The t0 prior changes neither how often both tracks are found (A 0.757 against 0.762, C 0.700
  against 0.705 at |k| <= 1) nor the opening angle (the median and the 68 % change agree with production to about
  0.03° at every shift). So the prior does no harm to pairs, and its only test is the railing of split children in
  the data.
