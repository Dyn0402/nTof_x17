#!/usr/bin/env python3
"""t_estimators.py -- WS3 step 1: do the SPS column duration (vbox.py) and the bench column duration of chamber E
measure the same thing?

The two durations come from two different estimators.
  BENCH (physics_inputs.json v_timing of det4, and Paper I's v x T gap): x_width.measure, a forward-model fit of the
      unsaturated head-on X stack (9 strips around the peak, events aligned on the threshold crossing of the 9-strip
      sum, plain mean) with a uniform column of length T, drift diffusion sqrt(2 Dd u), a prompt width sigma_0 and the
      electronics template.  Golden row of E (mx17_det4_day_6-24-26/long_run), arm det4_mask_in30_pass of the S4
      re-check (rerun/calib/S4_PHYSICS_INPUTS_2026-10-30.md): 932.1 +- 12.9 ns.
  SPS (vbox.py -> rerun/model_audit/ws_spsv/zsstack.py): a box of length T with a linear charge gradient, convolved
      with the same template, fitted to the stacked strip SUM (per event normalised to its maximum, per-sample median,
      no alignment).  v_col = 28.8 mm / mean(T_box over X and Y).

Here each estimator is applied to the other's data:
  bench events: x_width T (closure on 932.1), box T on the beam-style stack, box T on the aligned stack, flat box;
  SPS events (ws_spsv fixed caches: run62 25.64 deg d500/d600/d700, run63 flat700; run63 d575/d625/d675 built here by
      build_run63_caches.py; the X view is head-on on all of them): box T on all events (closure on vbox, X and Y), and
      on the in-time sample (unsaturated, crossing at samples 8-16, 9 strips) x_width T, box/flat on the beam-style
      and the aligned stack of X, box/flat on the beam-style stack of Y.
The ratio T_box / T_xwidth on each side is the offset between the estimators.

    .venv/bin/python t_estimators.py [--nboot 20] [--workers 8]   -> results_t_estimators.json (this folder)
Inputs (copied from EOS with adler32, under $WORK_DATA/paper2_update/ws3/):
  bench/headon_det4_s4.pkl   x17rerun/s4_inputs/Analysis/mx17_det4_day_6-24-26/long_run/mx17_4/s4/headon.pkl
  bundle/                    Analysis_pass1/mx17_det4_day_6-24-26/long_run/mx17_4/wft/calib_bundle (template)
  bench/spec_where_det4.json x17rerun/s4_recheck/fits/spec_where_det4.json (the mask and the active-area box)
  sps_fixed/*.pkl            x17rerun/model_audit/ws_spsv/fixed/*.pkl
  vbox/*.zsstack.json        x17rerun/paper1_spsfigs/vbox/<row>/zsstack.json, sps_followup/vbox/<row>/zsstack.json
"""
import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
CB = os.path.join(REPO, 'sps_beam_test_26', 'analysis', 'cloud_basics')
sys.path[:0] = [os.path.join(REPO, 'rerun', 'model_audit', 'ws_spsv'), os.path.join(REPO, 'rerun', 'calib', 's4'),
                CB, REPO, os.path.join(REPO, 'mx_june_cosmic_qa')]
import boxfit as B                       # noqa: E402
import s4_stacks                          # noqa: E402
import x_width as xw                      # noqa: E402
from rc_diffusion import GRID, OFFS, THR_ADC  # noqa: E402

WD = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws3')
SAMPLE_NS = 60.0
SAT = 3500.0
SPS_ROWS = {'run62_rot25_ladder_driftscan_gap150V_d500': 'run62_rot25_ladder__d500',
            'run62_rot25_ladder_driftscan_gap150V_d600': 'run62_rot25_ladder__d600',
            'run62_rot25_ladder_driftscan_gap150V_d700': 'run62_rot25_ladder__d700',
            'run63_flat_operating_03_flat700': 'run63_flat__flat700'}
RUN63 = ['run63_rot25__d575', 'run63_rot25__d625', 'run63_rot25__d675']


def kern_on(ts, tmpl_grid, tmpl):
    """boxfit.Kern evaluated on an arbitrary time axis ts (boxfit's own is the 64 x 60 ns SPS window)."""
    K = B.Kern(tmpl_grid, tmpl, 30.0)

    def k(t0, T):
        saved = B.TS
        B.TS = ts
        try:
            return K(t0, T)
        finally:
            B.TS = saved
    return k


def box_T(st, kern, grad, t0_rng, T_rng):
    ok = np.isfinite(st)
    chi, p = B.fit_one(st, ok, kern, np.arange(*t0_rng, 20.0), np.arange(*T_rng, 30.0), grad)
    if p is None:
        return np.nan
    chi, p = B.fit_one(st, ok, kern, np.arange(p[0] - 20, p[0] + 21, 5.0), np.arange(p[1] - 30, p[1] + 31, 5.0), grad)
    return np.nan if p is None else p[1]


def beam_style_stack(evs, view, nsamp):
    """zsstack.py: per event the strip sum normalised to its maximum, per-sample median (ZS zeros kept)."""
    S = []
    for e in evs:
        W = np.asarray(e[view]['W'], float)
        if W.shape[1] != nsamp:
            continue
        if 'bad' in e[view]:
            W = W[~e[view]['bad']]
        s = W.sum(0)
        if s.max() <= 0:
            continue
        S.append(s / s.max())
    return np.nanmedian(np.array(S), 0)


def aligned_stack(ev, view):
    """x_width's (rc_diffusion.stack) aligned head-on stack, summed over the 9 strip offsets, on GRID (30 ns)."""
    from rc_diffusion import stack
    n, M = stack(ev, view, tan_max=xw.TAN)
    s = np.nansum(M, 0)
    s[~np.all(np.isfinite(M), 0)] = np.nan
    return s / np.nanmax(s)


def all_box(evs_list, ev_dict, view, nsamp, kern_native, kern_grid, rng_native, rng_grid, aligned=True):
    st = beam_style_stack(evs_list, view, nsamp)
    o = dict(box_beamstack=box_T(st, kern_native, True, *rng_native),
             flat_beamstack=box_T(st, kern_native, False, *rng_native))
    if aligned:
        sa = aligned_stack(ev_dict, view)
        o.update(box_aligned=box_T(sa, kern_grid, True, *rng_grid), flat_aligned=box_T(sa, kern_grid, False, *rng_grid))
    return o


def boot_box(args):
    seed, evs, view, nsamp, tg, tm, rn, rg, aligned = args
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(evs), len(evs))
    sub = [evs[i] for i in idx]
    d = {i: e for i, e in enumerate(sub)}
    kn = kern_on(np.arange(nsamp) * SAMPLE_NS, tg, tm)
    kg = kern_on(GRID, tg, tm)
    return all_box(sub, d, view, nsamp, kn, kg, rn, rg, aligned)


def run_box(pool, evs, view, nsamp, tg, tm, rn, rg, nboot, aligned=True):
    kn = kern_on(np.arange(nsamp) * SAMPLE_NS, tg, tm)
    kg = kern_on(GRID, tg, tm)
    c = all_box(evs, {i: e for i, e in enumerate(evs)}, view, nsamp, kn, kg, rn, rg, aligned)
    bs = list(pool.map(boot_box, [(1000 + b, evs, view, nsamp, tg, tm, rn, rg, aligned) for b in range(nboot)]))
    return {k: dict(T=float(c[k]), T_err=float(np.nanstd([b[k] for b in bs]))) for k in c}


def bench_events():
    spec = json.load(open(os.path.join(WD, 'bench', 'spec_where_det4.json')))
    arm = spec['arms']['det4_mask_amp0-1000_in30_pass']        # same mask and box as det4_mask_in30_pass
    bad = set(arm['mask_x'])
    (x0, x1), (y0, y1), d = arm['edge'][0]['x'], arm['edge'][0]['y'], arm['edge'][1]
    C = pickle.load(open(os.path.join(WD, 'bench', 'headon_det4_s4.pkl'), 'rb'))
    out = {}
    for k, e in C.items():
        if min(e['ref_mesh_x'] - x0, x1 - e['ref_mesh_x'], e['ref_mesh_y'] - y0, y1 - e['ref_mesh_y']) < d:
            continue
        if not (np.asarray(e['x']['W']).max() < SAT):
            continue
        m = np.array([int(c) in bad for c in e['x']['ch']])
        out[k] = dict(e, x=dict(e['x'], bad=m)) if m.any() else e
    return out


def pad9(e, view):
    """SPS caches keep only the strips with samples (ZS) or the window the builder chose: the x_width stack needs the 9
    strips around the peak, so absent channels are put in as zeros (below threshold).  None if the peak's 9-strip
    neighbourhood is not contiguous in channel number (a chamber edge)."""
    W = np.asarray(e[view]['W'], float); ch = np.asarray(e[view]['ch'], int)
    ip = ch[int(np.argmax(W.sum(1)))]
    W9 = np.zeros((9, W.shape[1]))
    for j, c in enumerate(range(ip - 4, ip + 5)):
        k = np.where(ch == c)[0]
        if len(k):
            W9[j] = W[k[0]]
    return dict(ch=np.arange(ip - 4, ip + 5), pos=np.arange(9) * 0.78, W=W9)


def crossing_sample(W9):
    s = W9.sum(0)
    return next((k for k in range(1, len(s)) if s[k - 1] < THR_ADC <= s[k]), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nboot', type=int, default=20); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    bdir = os.path.join(WD, 'bundle')
    tm_x = s4_stacks.pass_template(bdir)                     # x_width's template (30 ns steps)
    z = np.load(os.path.join(bdir, 'arrays.npz'))
    tg, tmb = np.asarray(z['grid'], float), np.asarray(z['tmpl_x'], float)
    tmb = tmb / tmb.max()
    res = dict(about=__doc__.split('\n\n')[0], bench={}, sps={})
    with ProcessPoolExecutor(a.workers) as pool:
        # ---- bench, chamber E golden row
        ev = bench_events()
        head = {k: e for k, e in ev.items() if abs(e['tan_x']) < xw.TAN}
        m = xw.measure(pool, tm_x, ev, 30.0 / (33.0e-3), a.nboot)
        r = dict(n=int(len(head)), xwidth=dict(T=m['T'], T_err=m['T'] * m['v_err'] / m['v'], Dp=float(np.sqrt(2 * m['Dd'])),
                                               sig0=m['sig0']))
        r.update(run_box(pool, list(head.values()), 'x', 32, tg, tmb, ((-300, 700), (400, 1800)),
                         ((-500, 300), (400, 1800)), a.nboot))
        res['bench']['det4_golden_X_mask_in30_unsat'] = r
        print('bench', json.dumps(r), flush=True)
        # ---- SPS rows: the ws_spsv fixed caches (run62, run63 flat) and the run63 rows built by build_run63_caches.py
        rows = [(os.path.join(WD, 'sps_fixed', f + '.pkl'), k) for f, k in SPS_ROWS.items()]
        rows += [(os.path.join(WD, 'sps_run63', k + '.pkl'), k) for k in RUN63]
        rn, rg = ((200, 1000), (1200, 3400)), ((-500, 300), (1200, 3400))
        for path, key in rows:
            if not os.path.exists(path):
                print('missing', path); continue
            C = pickle.load(open(path, 'rb'))
            for e in C.values():
                e['tan_x'] = 0.0                              # the X view is head-on on every row used (2-3 strips)
            allx = list(C.values())
            # the in-time sample: unsaturated X, the 9 strips around the X peak (absent ZS channels = 0), the crossing of
            # the 9-strip sum at samples 8-16 (the beam bunch; median 13), so that column + tail (~2.8 us) ends inside
            # the 64 x 60 ns window.  x_width needs all three.
            P = {}
            for k, e in C.items():
                if np.asarray(e['x']['W'], float).max() >= SAT:
                    continue
                x9 = pad9(e, 'x'); kc = crossing_sample(x9['W'])
                if kc is not None and 8 <= kc <= 16:
                    P[k] = dict(e, x=x9)
            rr = dict(n_all=len(allx), n_intime=len(P))
            mm = xw.measure(pool, tm_x, P, 2100.0, a.nboot)
            rr['xwidth_X_intime'] = dict(T=mm['T'], T_err=mm['T'] * mm['v_err'] / mm['v'], Dp=float(np.sqrt(2 * mm['Dd'])),
                                         sig0=mm['sig0'], rms=mm['rms'])
            # all events, all strips of the window: the vbox estimator (closure), X and Y
            for v in 'xy':
                b = run_box(pool, allx, v, 64, tg, tmb, rn, rg, a.nboot, aligned=False)
                rr.update({f'{k}_{v.upper()}_all': q for k, q in b.items()})
            # the in-time sample: beam-style and aligned stacks of X; beam-style Y (all strips) on the same events
            b = run_box(pool, list(P.values()), 'x', 64, tg, tmb, rn, rg, a.nboot)
            rr.update({f'{k}_X_intime': q for k, q in b.items()})
            b = run_box(pool, [C[k] for k in P], 'y', 64, tg, tmb, rn, rg, a.nboot, aligned=False)
            rr.update({f'{k}_Y_intime': q for k, q in b.items()})
            zs = os.path.join(WD, 'vbox', key + '.zsstack.json')
            if os.path.exists(zs):
                q = json.load(open(zs))[key]
                rr['vbox'] = {v: dict(T_box=q[v]['T_box'], T_flat=q[v]['T_flat'], n=q[v]['n']) for v in q}
            res['sps'][key] = rr
            print(key, json.dumps(rr), flush=True)
    json.dump(res, open(os.path.join(HERE, 'results_t_estimators.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
