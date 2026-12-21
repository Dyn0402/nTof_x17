#!/usr/bin/env python3
"""cf4_dp_refit.py <registry key> --runs LOCAL_RUNS --bundle LOCAL_BUNDLE --pass-dir PASS --dps 0.020,0.0059,... --out OUT.parquet
   [--nmax 400] [--jobs 14] [--work DIR]

WS4 of the Paper II update (2026-12-21, decision D4): refit the planes of one SPS known-angle row of chamber E with a
list of diffusion constants D_p, everything else as the pass.

The pass rows (rerun/model_audit/sps_reco.py, Analysis_pass1/sps, code 3ac0e79) were fitted with chamber E's bench D_p
= 0.020 mm/sqrt(ns).  The CO2 rows were refitted at their Magboltz D_p on 2026-11-20 (papers/paper2/hits_daq/
sps_dp_scan.py on the window pickles of sps_extract.py).  The CF4 and run-60 rows have no window pickles, so this
script rebuilds the row exactly as sps_extract.py / sps_reco.py do it (sps_build_cache.build_cache over the row's
sub-runs with the pass's 3000 events per plateau, the hot-channel probe, sps_reco._init with the H4 channel layer,
v = the registry v_span or the bundle's, K, nsamp, no bench bow / v map / w0, the per-event censoring), from a local
adler32-verified copy of the decoded FEU 03 files, and then fits a subset of the planes (the first NMAX planes per
view that pass the pass's own cuts: <view>_ok and <view>_quality_ok, and t_wall >= 91170 s on run60 ov07) with
wft.reco.fit_plane at each D_p of the list.  D_p = 0.020 reproduces the pass; the output carries the pass's w for
the same plane so the reproduction can be checked.

Only sub-runs that exist under LOCAL_RUNS are read: the caller copies every sub-run that holds events of the plateau in
the pass table (its acq_tag column).  Sub-runs without events of the plateau contribute nothing to the pass either.
"""
import argparse
import csv
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path[:0] = [REPO, os.path.join(REPO, 'rerun', 'model_audit'), os.path.join(REPO, 'sps_beam_test_26', 'analysis')]
T_BEAM_BACK_OV07 = 91170.0
G = {}


def init(cache, bundle, k, v, nsamp, raw, extra_dead, dps):
    import sps_reco as SR
    SR._init(cache, bundle, k, v, nsamp, 'h4', raw, extra_dead)
    from wft import model as wm, reco as wr
    G.update(SR=SR, wm=wm, wr=wr, raw=raw, dps=dps)


def one(task):
    eid, plane = task
    SR, wm, wr = G['SR'], G['wm'], G['wr']
    ev = SR._EV[eid]
    P = ev.get(plane)
    if P is None:
        return []
    if G['raw']:
        P = dict(P, missing=np.asarray(P['W']) == 0.0)
    cens = ev.get(f'censor_{plane}') or []
    if cens:
        miss = np.asarray(P['missing']) if 'missing' in P else np.zeros(np.shape(P['W']), bool)
        P = dict(P, missing=miss | np.isin(np.asarray(P['ch']), cens)[:, None])
    cal = wm.CAL
    rows = []
    for dp in G['dps']:
        try:
            f = wr.fit_plane(P, plane, cal, hyper=dict(cal.hyper, Dp=dp))
        except Exception:
            f = None
        rows.append(dict(event_id=int(eid), view=plane, Dp=float(dp), chi2=getattr(f, 'chi2', np.nan),
                         dof=getattr(f, 'dof', 0), w=getattr(f, 'w', np.nan), p0=getattr(f, 'p0', np.nan),
                         t0=getattr(f, 't0', np.nan), tan=getattr(f, 'tan_theta', np.nan),
                         q_uend=getattr(f, 'q_uend', np.nan)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('key')
    ap.add_argument('--runs', required=True)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--pass-dir', required=True)
    ap.add_argument('--dps', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--nmax', type=int, default=400)
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--per-plateau', type=int, default=3000)
    ap.add_argument('--work', default='/tmp')
    a = ap.parse_args()
    t_start = time.time()
    import sps_build_cache as sbc
    import datasets
    from det4_sps_map import VIEW
    sbc.RUNS = a.runs                                   # local mirror of /eos/.../p2_sps_july/runs (same layout)
    row = {r['key']: r for r in csv.DictReader(open(os.path.join(REPO, 'rerun', 'sps_registry.csv')))}[a.key]
    D = datasets.get(row['dataset'])
    nsamp = int(D['n_samples'])
    tan = 0.0 if row['mount'] == 'flat' else float(np.tan(np.radians(float(row['mount'].split()[0]))))
    raw = bool(int(row['raw']))
    evs = {}
    used = []
    for sub in row['subruns'].split():
        if not os.path.isdir(os.path.join(a.runs, row['run'], sub)):
            continue
        used.append(sub)
        got = sbc.build_cache(row['run'], sub, row['dataset'], per_plateau=a.per_plateau - len(evs), half_win=16, tan=tan,
                              only=[row['plateau']], verbose=False).get(row['plateau'], {})
        evs.update(got)
        if len(evs) >= a.per_plateau:
            break
    hot = sorted({c for (r_, s_, L), cs in sbc.HOT_LAST.items() if r_ == row['run'] and L == row['plateau'] for c in cs})
    extra_dead = {p: [c for c in hot if VIEW[c] == p] for p in ('x', 'y')}
    v = float(row['v_span_um_ns']) if row['v_span_um_ns'] else None
    k = int(row['K']) if row['K'] else int(np.ceil(28800.0 / (v or 12.0) / 60.0)) + 15
    cache = os.path.join(a.work, f'ws4_cache_{a.key}.pkl')
    pickle.dump(evs, open(cache, 'wb'), protocol=4)
    print(f'[{a.key}] cache: {len(evs)} events from {used}; hot {hot}; v {v} K {k} nsamp {nsamp} '
          f'({time.time() - t_start:.0f} s)', flush=True)

    # the planes to refit: the pass's own cuts, first NMAX per view in event order
    T = pd.read_parquet(os.path.join(a.pass_dir, a.key, 'events.parquet'))
    T = T[T.event_id.isin(list(evs))]
    tasks = []
    for p in 'xy':
        m = T[f'{p}_ok'].astype(bool) & T[f'{p}_quality_ok'].astype(bool)
        if a.key == 'run60_flush__ov07':
            m &= T.t_wall >= T_BEAM_BACK_OV07
        ids = T.event_id[m].sort_values().to_numpy()[:a.nmax]
        tasks += [(int(e), p) for e in ids]
    dps = [float(x) for x in a.dps.split(',')]
    out = []
    with mp.Pool(a.jobs, initializer=init, initargs=(cache, a.bundle, k, v, nsamp, raw, extra_dead, dps)) as pool:
        for rows in pool.imap_unordered(one, tasks, chunksize=2):
            out += rows
    os.remove(cache)
    F = pd.DataFrame(out)
    F['key'] = a.key
    # the pass's fit of the same plane (reproduction check at D_p = 0.020)
    for p in 'xy':
        sel = F.view == p
        pm = T.set_index('event_id')
        F.loc[sel, 'w_pass'] = pm.loc[F.event_id[sel], f'{p}_w'].to_numpy()
        F.loc[sel, 'tan_pass'] = pm.loc[F.event_id[sel], f'{p}_tan_theta'].to_numpy()
        F.loc[sel, 'chi2_pass'] = pm.loc[F.event_id[sel], f'{p}_chi2'].to_numpy()
        F.loc[sel, 't_wall'] = pm.loc[F.event_id[sel], 't_wall'].to_numpy()
    F.attrs = {}
    F.to_parquet(a.out)
    n_fail = int(F.w.isna().sum())
    print(f'[{a.key}] {len(tasks)} planes x {len(dps)} D_p -> {a.out}; failed fits {n_fail}; '
          f'{time.time() - t_start:.0f} s', flush=True)
    for p in 'xy':
        g = F[F.view == p]
        for dp in dps:
            h = g[g.Dp == dp]
            print(f'   [{p}] Dp {dp:.4f}: n {h.w.notna().sum():4d}  median|w| {np.nanmedian(np.abs(h.w)) * 1e3:.4f} um/ns  '
                  f'sum chi2 {np.nansum(h.chi2):.4g}', flush=True)


if __name__ == '__main__':
    main()
