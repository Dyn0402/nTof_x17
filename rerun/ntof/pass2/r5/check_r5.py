#!/usr/bin/env python3
"""check_r5.py R5_DIR OUT [--jobs 6] -- the merged tables against r4, for all sub-runs.
(1) every row that is not D in 18-30 ms must be the same in both tables, except `gated` before 30 ms (d_shape_ok) and the new columns
(2) D by time slice and pulse class: gated tracks, share without a signal in the wall of D, pointing tracks (gated, wall signal, < 40 mm from the
    source), and D / A of the pointing tracks, relative to 30-74 ms and divided by the expected share on working channels.  Even and odd runs apart."""
import argparse, sys, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); from merge_live import acceptance, P2
KEY = ['tag', 'event_id', 'arm', 'track_id']; NEW = {'live_src', 'd_shape_ok', 'acc_blocked', 'gated_r4', 'gated', 'd_early', 'ln_gain', 'q_rel'}
E = np.array([12, 14, 16, 18, 19, 20, 21, 22, 23, 24, 26, 28, 30, 40, 74.])


def one(f):
    f = Path(f); n = pd.read_parquet(f); o = pd.read_parquet(P2 / 'stage3_r4' / f.name); out = []; bad = []
    ms = lambda d: d.t_since_flash_ns.to_numpy(float) / 1e6                                                           # noqa: E731
    w = lambda d: (d.arm.astype(str) == 'D').to_numpy() & (ms(d) >= 18) & (ms(d) < 30)                                # noqa: E731
    a, b = (d[~w(d)].sort_values(KEY, kind='stable').reset_index(drop=True) for d in (n[n.live_src == 0], o))
    if len(a) != len(b): bad = ['rows %d %d' % (len(a), len(b))]
    else: bad = [c for c in b.columns if c not in NEW and not a[c].equals(b[c].astype(a[c].dtype))]
    if len(a) == len(b) and not (a.gated_r4 == b.gated).all(): bad.append('gated_r4')
    if 'intensity_e10' not in n or n.intensity_e10.isna().all(): return f.stem, bad, None
    run = int(f.stem.split('_')[2])
    for t, d in (('r4', o), ('r5', n)):
        d = d[d.gated & d.arm.astype(str).isin(['A', 'D']) & (d.intensity_e10 > 50)]; arm = d.arm.astype(str).to_numpy(); m = ms(d); I = d.intensity_e10.to_numpy(float)
        wall = np.where(arm == 'A', d.wall_A, d.wall_D).astype(bool); pt = wall & (d.dca_source_mm < 40).to_numpy(); acc = acceptance(arm, m, I, np.ones(len(d), bool))
        for A in 'AD':
            for c, ic in (('ded', I >= 600), ('par', I < 600)):
                s = (arm == A) & ic; h = lambda k, x=None: np.histogram(m[k], E, weights=None if x is None else x[k])[0]   # noqa: E731
                out.append(pd.DataFrame(dict(t=t, run=run, arm=A, cls=c, lo=E[:-1], hi=E[1:], gated=h(s), nowall=h(s & ~wall), point=h(s & pt), acc=h(s & pt, np.nan_to_num(acc)))))
    return f.stem, bad, pd.concat(out)


def main():
    p = argparse.ArgumentParser(); p.add_argument('r5'); p.add_argument('out'); p.add_argument('--jobs', type=int, default=6); a = p.parse_args(); T = []; nb = 0
    F = sorted(Path(a.r5).glob('tracks_*.parquet'))
    with ProcessPoolExecutor(a.jobs) as ex:
        for s, bad, d in ex.map(one, F):
            if bad: nb += 1; print(s, 'DIFFERS outside the window:', bad[:12])
            if d is not None: T.append(d)
    print(f'{len(F)} tables, {nb} differ from r4 outside the window'); T = pd.concat(T); T.to_csv(a.out, index=False)
    for h, S in (('all', T), ('even runs', T[T.run % 2 == 0]), ('odd runs', T[T.run % 2 == 1])):
        for c in ('ded', 'par'):
            R = []
            for t in ('r4', 'r5'):
                g = S[(S.t == t) & (S.cls == c)].groupby(['arm', 'lo'])[['gated', 'nowall', 'point']].sum(); D, A = g.loc['D'], g.loc['A']; lo = D.index.to_numpy(); L = lo >= 30
                r = D.point / A.point; r0 = D.point[L].sum() / A.point[L].sum(); e = r * np.sqrt(1 / D.point.clip(lower=1) + 1 / A.point.clip(lower=1))
                x = np.linspace(0, 1, 21)[:-1] + .025; ac = np.array([np.mean(acceptance(np.array(['D'] * 20), l + x * (u - l), np.full(20, 840. if c == 'ded' else 405.), np.ones(20, bool))) for l, u in zip(E[:-1], E[1:])])
                R.append(pd.DataFrame({f'{t} gated': D.gated, f'{t} no wall': (D.nowall / D.gated).round(3), f'{t} pointing': D.point, f'{t} D/A rel': (r / r0).round(3), f'{t} +-': (e / r0).round(3), 'expected': ac.round(3), f'{t} /exp': (r / r0 / ac).round(2)}))
            print(f'\n{h}, {c}'); q = pd.concat(R, axis=1); print(q.loc[:, ~q.columns.duplicated()].to_string())


if __name__ == '__main__': main()
