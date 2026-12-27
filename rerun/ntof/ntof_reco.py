#!/usr/bin/env python3
"""ntof_reco.py -- P4 of NTOF_PASS_PLAN_2026-11-02: reconstruct one n_TOF (run, subrun, arm) on the pass-1 algorithm.

    ntof_reco.py --run 145 --subrun stat090_0000 --arm A --bundle DIR --out FILE.parquet
                 [--base /media/ucla/work/ntof_pass1/runs/] [--tags N | --tag T ...] [--limit-per-tag N] [--jobs 8]

The fit is wft as locked by pass 1 (LM, pivot start, column guard, two-track, dead censoring, quality flags); the
seeding, windowing and checkpointing are ntof_tracking/wft_beam.py's (hits-seeded, busy plane > 150, up to 5
candidates, isochronous veto), with min strips 3 (is2's measured choice, HANDOFF_TRACKING §9-10) passed explicitly.
Every per-row number comes from the registry (rerun/ntof/ntof_registry.csv) and the bundle (rerun/ntof/ntof_bundle.py);
the registry row, the bundle provenance and the code commit go into the sidecar under ``ntof_pass``.

The switches adopted for a pass are its RECIPE (rerun/ntof/ntof_recipe.py; default pass2 since 2026-12-01, per
chamber), applied here and recorded in the sidecar (``recipe``).  ``--recipe pass1`` reproduces pass 1.  Study
switches go through WFT_DIAG only (wft.diag), which records them as overrides; an override of a recipe constant wins.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import ntof_recipe as NR  # noqa: E402  (rerun/ntof/ntof_recipe.py: the switches of each pass, per chamber)

REGISTRY = os.path.join(HERE, 'ntof_registry.csv')
EOS_RUNS = '/eos/experiment/ntof/data/x17/july_beam/runs/'
MIN_STRIPS = 3
FEUS = dict(A=(3, 4), B=(5, 6), C=(7, 8), D=(1, 2))


def registry_rows(run, subrun):
    with open(REGISTRY) as f:
        return [r for r in csv.DictReader(f) if int(r['run']) == int(run) and r['subrun'] == subrun]


def code_commit():
    c = os.environ.get('RERUN_CODE_COMMIT')
    if c:
        return c
    try:
        return subprocess.check_output(['git', '-C', REPO, 'rev-parse', '--short', 'HEAD'], text=True).strip() + (
            '+dirty' if subprocess.call(['git', '-C', REPO, 'diff', '--quiet']) else '')
    except Exception:
        return '?'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=int, required=True)
    ap.add_argument('--subrun', required=True)
    ap.add_argument('--arm', choices='ABCD', required=True)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', default=EOS_RUNS, help='directory holding run_<n>/<subrun>/{decoded_root,combined_hits_root}')
    ap.add_argument('--tags', type=int, default=None, help='first N acquisitions only')
    ap.add_argument('--tag', nargs='*', default=None, help='these acquisitions only')
    ap.add_argument('--limit-per-tag', type=int, default=None)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--seed', choices=('hits', 'waveform'), default='hits', help='Q4: seeding source')
    ap.add_argument('--hits-dir', default='combined_hits_root', help='hits generation dir name under the sub-run')
    ap.add_argument('--events', default=None, help='text file of event ids: fit only these (studies; seeding still '
                                                   'runs over every tag, so the seeded-but-not-listed count is kept)')
    ap.add_argument('--window-ms', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                    help='fit only triggers with LO <= time since the flash < HI [ms]; needs --trigger-times. Pedestal, noise, '
                         'common mode, hits and seeds still use every trigger, so the fits are those of the full run')
    ap.add_argument('--trigger-times', default=None,
                    help='parquet of the sub-run with event_id and t_since_flash_ns (the clock stage 3 uses; '
                         'rerun/ntof/pass2/r5/trigger_times.py)')
    ap.add_argument('--recipe', choices=sorted(NR.RECIPES), default=NR.DEFAULT,
                    help='the pass configuration of the chamber (rerun/ntof/ntof_recipe.py); pass1 = every switch off')
    ap.add_argument('--ringing', choices=('recipe', 'none', 'deflect_hits', 'live_cm', 'live_cm_ac'), default='recipe',
                    help='roadmap 4.10: deflect_hits = the gated A/C ringing correction of the waveforms '
                         '(rerun/ntof/ringing/deflect.py) and the hits it no longer supports dropped. '
                         'live_cm = common mode, pedestal and noise from the working channels, blocked channels censored '
                         'per event (rerun/ntof/ringing/live_cm.py; made for D, in no recipe). '
                         'live_cm_ac = live_cm for A and C: state limit scaled with the pick-up of the event, coupling to the common mode refitted in every event. '
                         'Default: the recipe\'s value for the chamber')
    ap.add_argument('--headon-rescue', action=argparse.BooleanOptionalAction, default=None,
                    help='roadmap 4.5: wft_beam.HEADON_RESCUE_BEAM (2-strip seeds and the whole-plane rescue window). '
                         'Default: the recipe\'s value')
    ap.add_argument('--tc-tol', type=float, default=0.0,
                    help='x-y column-time tolerance [ns] in place of the bundle\'s (wft.reco.TC_TOL_OVERRIDE_NS; the '
                         'n_TOF values are A 151, C 296, D 535). 0 = the bundle\'s')
    a = ap.parse_args()

    if a.tc_tol > 0:
        # through WFT_DIAG, so every worker process applies it on import and it is recorded with the other overrides
        os.environ['WFT_DIAG'] = ','.join(filter(None, [os.environ.get('WFT_DIAG', ''),
                                                         f'reco.TC_TOL_OVERRIDE_NS={a.tc_tol}']))
    from ntof_tracking import wft_beam as wb
    import wft.model, wft.seed, wft.io, wft.reco  # noqa: E401,F401  (each applies its WFT_DIAG overrides on import)
    from wft import diag
    rec = NR.install(a.arm, a.recipe, headon_rescue=a.headon_rescue)
    ringing = rec['ringing'] if a.ringing == 'recipe' else a.ringing
    if bool(a.window_ms) != bool(a.trigger_times):
        raise SystemExit('--window-ms and --trigger-times go together')
    rows = registry_rows(a.run, a.subrun)
    rows = [r for r in rows if r['excluded'] != 'True']
    if not rows:
        raise SystemExit(f'run_{a.run}/{a.subrun}: no non-excluded registry row')
    base = a.base if a.base.endswith('/') else a.base + '/'
    fx, fy = FEUS[a.arm]
    r0 = rows[0]
    cfg = wb.BeamConfig(KEY=f'run_{a.run}_{a.subrun}_mx17_{a.arm}', RUN=f'run_{a.run}', SUB_RUN=a.subrun,
                        DET_NAME=f'mx17_{a.arm}', MX17_FEU_X=fx, MX17_FEU_Y=fy, BASE_PATH=base,
                        OUT_BASE=os.path.dirname(os.path.abspath(a.out)), HITS_DIR=a.hits_dir,
                        conditions=dict(gas=r0['gas'], sample_ns=float(r0['sample_period_ns']),
                                        n_samples=int(float(r0['n_samples']))))
    tags = sorted(r['tag'] for r in rows)
    if a.tag:
        tags = [t for t in tags if t in set(a.tag)]
    elif a.tags:
        tags = tags[:a.tags]
    cfg.file_tags = tags
    extra = dict(plan='rerun/ntof/NTOF_PASS_PLAN_2026-11-02.md', code=code_commit(), min_strips=MIN_STRIPS,
                 registry={k: r0[k] for k in r0 if k not in ('tag', 't_local', 'n_dec', 'n_fdf', 'n_hits', 'dec_gb',
                                                              'fdf_gb', 'dec_min_bytes')},
                 tags=tags, base=base, diag=dict(diag.ACTIVE) if hasattr(diag, 'ACTIVE') else {})
    extra['recipe'] = dict(name=rec['name'], requested=a.recipe, wft=dict(diag.RECIPE.get('settings', {})),
                           headon_rescue=bool(wb.HEADON_RESCUE_BEAM), ringing=ringing)
    extra['phase4'] = dict(ringing=ringing, headon_rescue=bool(wb.HEADON_RESCUE_BEAM), tc_tol=float(a.tc_tol))
    if ringing == 'deflect_hits':
        from rerun.ntof.ringing import deflect as DF
        if a.arm == 'D':
            raise SystemExit('--ringing deflect_hits is for A and C (rerun/ntof/ringing/README.md: not on D)')
        extra['phase4']['ringing_stats'] = DF.install('gated')
        DF.install_hits_filter(wb, cfg)
    if ringing in ('live_cm', 'live_cm_ac'):
        from rerun.ntof.ringing import live_cm
        live_cm.AC = ringing == 'live_cm_ac'
        live_cm.install_beam(wb, cfg, sidecar=a.out.replace('.parquet', '.channels.npz'))
        extra['phase4']['live_cm'] = live_cm.settings()
    allow = None
    if a.events:
        ids = {int(x) for x in open(a.events).read().split()}
        allow = {t_: ids for t_ in tags}          # event ids run on across a sub-run's acquisitions: no collision
        extra['events_file'] = os.path.abspath(a.events)
    if a.window_ms:
        # only the fits are restricted: hits, seeds, pedestals, noise and common mode use every trigger, as without it
        import pandas as pd
        lo, hi = a.window_ms
        tt = pd.read_parquet(a.trigger_times, columns=['event_id', 't_since_flash_ns'])
        ids = set(tt.event_id[(tt.t_since_flash_ns >= lo * 1e6) & (tt.t_since_flash_ns < hi * 1e6)].astype(int))
        allow = {t_: ids & allow[t_] if allow else ids for t_ in tags}
        extra['window_ms'] = dict(lo=lo, hi=hi, trigger_times=os.path.basename(a.trigger_times), n_triggers=len(ids))
    t = time.time()
    df = wb.reconstruct_subrun(cfg, a.bundle, a.out, jobs=a.jobs, limit_per_tag=a.limit_per_tag,
                               allow_events=allow, allow_meta=dict(source=a.events or a.trigger_times) if allow else None,
                               allow_bow=True, min_strips=MIN_STRIPS, extra_meta=extra, seed_source=a.seed)
    dt = time.time() - t
    print(f'[ntof] {len(df):,} events in {dt:.0f} s wall ({a.jobs} workers): '
          f'{dt * a.jobs / max(len(df), 1):.3f} cpu-s/event')


if __name__ == '__main__':
    main()
