#!/usr/bin/env python3
"""by_time.py -- where chamber A's correlated same-chamber excess went between n_TOF pass 1 and pass 2 (144 -> 82 pairs).

The excess of `same_chamber_physics.excess_spectrum` uses pairs at ALL times since the flash, with one mixed-pair null for
all of them.  This script splits it by time since the flash (each window with its own null, mixed inside the sub-run) and
matches the vertexed real pairs of the two passes event by event.  Inputs: the pairs tables and events_tof of the two
downstream runs (ana_base = pass 1 on today's code, ana = pass 2).  Output: results/*.csv next to this script.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
W = Path(os.environ.get('WORK_DATA', '/media/ucla/work'))
ANA = dict(p1=W / 'ntof_pass1/ana_base', p2=W / 'ntof_pass2/ana')
OUT = Path(__file__).parent / 'results'; OUT.mkdir(exist_ok=True)
KEY = ['run', 'subrun', 'event_id']
BINS = np.arange(0, 90.1, 10.)
WIN = [(0, 5), (5, 8), (8, 12), (12, 20), (20, 80), (0, 12), (12, 80), (0, 80)]


def load(p, arm):
    d = ANA[p] / 'same_chamber'
    P = pd.read_parquet(d / f'pass1_{arm}/pairs.parquet', columns=KEY + ['mixed', 'vertex', 'open_deg', 'vy_mm', 'q_min',
                        'chi2_max', 'u1', 'v1', 'u2', 'v2', 'dt0_ns', 'n_legs_wall', 'sep_plane_mm'])
    E = pd.read_parquet(d / 'events_tof_pass1.parquet')
    E = E[E.arm == arm].drop_duplicates(KEY)
    P = P.merge(E[KEY + ['tof', 'n']], on=KEY, how='left')
    P['ms'] = P.tof / 1e6
    return P, E


def excess(R, M, binned=True):
    """vertexed real minus expectation; per angle bin (as the physics fit) and with one overall rate"""
    b = BINS if binned else np.array([0, 90.])
    nr, kr = (np.histogram(x.open_deg, b)[0] for x in (R, R[R.vertex]))
    nm, km = (np.histogram(x.open_deg, b)[0] for x in (M, M[M.vertex]))
    rm = km / np.maximum(nm, 1)
    v = kr + nr**2 * np.maximum(km, 1) * (nm > 0) / np.maximum(nm, 1)**2
    return kr, nr * rm, np.sqrt(v), nr


def main():
    rows, spec, ev = [], [], {}
    for arm in 'AC':
        for p in ANA:
            P, E = load(p, arm)
            ev[p, arm] = (P[~P.mixed], E)
            for lo, hi in WIN:
                s = P[(P.ms >= lo) & (P.ms < hi)]          # a mixed pair carries the time of its first leg
                R, M = s[~s.mixed], s[s.mixed]
                k, x, e, n = excess(R, M)
                k1, x1, e1, _ = excess(R, M, False)
                rows.append(dict(arm=arm, chain=p, lo=lo, hi=hi, n_real=len(R), k_real=k.sum(), expected=x.sum(),
                                 excess=(k - x).sum(), err=np.sqrt((e**2).sum()), ratio=k1[0] / max(x1[0], 1e-9)))
                for i in range(len(k)):
                    spec.append(dict(arm=arm, chain=p, lo=lo, hi=hi, mid=BINS[i] + 5, k=k[i], exp=x[i], excess=k[i] - x[i], err=e[i]))
            u = P[~P.mixed].ms.isna().sum(); print(arm, p, 'real pairs without time:', u, ' vertexed', (P[~P.mixed & P.ms.isna()].vertex).sum())
    T = pd.DataFrame(rows); T.to_csv(OUT / 'excess_by_time.csv', index=False)
    pd.DataFrame(spec).to_csv(OUT / 'excess_by_time_angle.csv', index=False)
    print(T.round(2).to_string())

    m = []
    for arm in 'AC':
        for a, b in (('p1', 'p2'), ('p2', 'p1')):
            R, _ = ev[a, arm]; Q, EQ = ev[b, arm]
            V = R[R.vertex].copy()
            # the same two tracks in the other pass: both legs within 15 mm in both views (either order)
            J = V.reset_index().merge(Q, on=KEY, how='left', suffixes=('', '_o'))
            near = lambda x, y: (J[f'u{x}'] - J[f'u{y}_o']).abs().lt(15) & (J[f'v{x}'] - J[f'v{y}_o']).abs().lt(15)
            J['same'] = (near(1, 1) & near(2, 2)) | (near(1, 2) & near(2, 1))
            J['same_vtx'] = J.same & (J.vertex_o == True)  # noqa: E712
            g = J.groupby('index')[['same', 'same_vtx']].any()
            V = V.join(g).merge(EQ[KEY + ['n']].rename(columns={'n': 'n_o'}), on=KEY, how='left')
            V['n_o'] = V.n_o.fillna(0)
            V['fate'] = np.select([V.same_vtx, V.same, V.n_o >= 2, V.n_o == 1], ['kept', 'same pair, vertex moved', 'other pair', 'one track left'], 'no track left')
            V['late'] = np.where(V.ms >= 12, '>=12', '<12')
            for (l, f), h in V.groupby(['late', 'fate']):
                m.append(dict(arm=arm, frm=a, to=b, ms=l, fate=f, n=len(h), med_qmin=h.q_min.median(), med_chi2=h.chi2_max.median(), wall_legs=h.n_legs_wall.mean()))
    F = pd.DataFrame(m); F.to_csv(OUT / 'match.csv', index=False); print(F.round(2).to_string())


if __name__ == '__main__':
    main()
