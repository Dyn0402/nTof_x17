#!/usr/bin/env python3
"""null_time.py -- is the all-time same-chamber excess an artefact of the mixed-pair null?

A mixed pair takes two tracks of one sub-run from different triggers, whatever their times since the flash.  The pairs
table keeps the trigger of the first leg only.  We recover the second leg's trigger from its exact strip position
(run, subrun, u, v), which also appears as a first leg or in a real pair, and then compare three nulls for the late real
pairs (>= 12 ms): second leg at any time, second leg early, second leg late.  A fourth estimate reweights the late null to
the real pairs' separation du, dv, because close real pairs are lost by the reconstruction and mixed ones are not.
Bootstrap errors resample sub-runs.
"""
import numpy as np, pandas as pd
from by_time import ANA, KEY, OUT
BINS = np.arange(0, 90.1, 10.)
rows = []


def est(R, M, w=None):
    w = np.ones(len(M)) if w is None else w
    i, j = np.digitize(R.open_deg, BINS) - 1, np.digitize(M.open_deg, BINS) - 1
    n = len(BINS)
    nr, nm = np.bincount(i, minlength=n), np.bincount(j, w, minlength=n)
    km = np.bincount(j, w * M.vertex.to_numpy(), minlength=n)
    return R.vertex.sum(), (nr * km / np.maximum(nm, 1e-9)).sum()


def sepw(R, M):
    e = np.array([0, 10, 20, 30, 40, 60, 80, 110, 150, 200, 280, 400.])
    c = lambda P: np.clip(np.digitize(P.du_mm.abs(), e) - 1, 0, 10) * 11 + np.clip(np.digitize(P.dv_mm.abs(), e) - 1, 0, 10)
    a, b = np.bincount(c(R), minlength=121) / len(R), np.bincount(c(M), minlength=121) / max(len(M), 1)
    return (a / np.where(b > 0, b, np.inf))[c(M)]


if __name__ == '__main__':
    rng = np.random.default_rng(3)
    for arm in 'AC':
        for p in ANA:
            d = ANA[p] / 'same_chamber'
            P = pd.read_parquet(d / f'pass1_{arm}/pairs.parquet', columns=KEY + ['mixed', 'vertex', 'open_deg', 'u1', 'v1', 'u2', 'v2', 'du_mm', 'dv_mm'])
            E = pd.read_parquet(d / 'events_tof_pass1.parquet'); E = E[E.arm == arm].drop_duplicates(KEY)
            P = P.merge(E[KEY + ['tof']], on=KEY, how='left')
            r = P[~P.mixed]
            L = pd.concat([P[['run', 'subrun', 'u1', 'v1', 'tof']].rename(columns=dict(u1='u', v1='v')),
                           r[['run', 'subrun', 'u2', 'v2', 'tof']].rename(columns=dict(u2='u', v2='v'))])
            L = L.drop_duplicates(['run', 'subrun', 'u', 'v']).rename(columns=dict(u='u2', v='v2', tof='tof2'))
            P = P.merge(L, on=['run', 'subrun', 'u2', 'v2'], how='left')
            P['t1'], P['t2'] = P.tof / 1e6, P.tof2 / 1e6
            miss = P[P.mixed & P.t1.notna()].t2.isna().mean()
            R = P[~P.mixed & (P.t1 >= 12)]; M = P[P.mixed & (P.t1 >= 12)]
            LL = pd.read_parquet(ANA[p] / f'same_chamber_late/pass1_{arm}/pairs.parquet', columns=KEY + ['mixed', 'vertex', 'open_deg', 'du_mm', 'dv_mm'])
            RL, ML = LL[~LL.mixed], LL[LL.mixed]
            for name, r, m, w in (('second leg any time (as published)', R, M, False), ('second leg < 12 ms', R, M[M.t2 < 12], False),
                                  ('second leg >= 12 ms', R, M[M.t2 >= 12], False), ('late-only run', RL, ML, False),
                                  ('late-only run, separation-matched', RL, ML, True)):
                k, x = est(r, m, sepw(r, m) if w else None)
                sr = r.subrun.astype(str) + r.run; sm = m.subrun.astype(str) + m.run
                u, ir = np.unique(sr, return_inverse=True); im = pd.Series(np.arange(len(u)), u).reindex(sm).to_numpy()
                b = []
                for _ in range(100):
                    c = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
                    ii = np.repeat(np.arange(len(r)), c[ir]); cm = np.where(np.isnan(im), 0, c[np.nan_to_num(im).astype(int)])
                    jj = np.repeat(np.arange(len(m)), cm)
                    a, y = est(r.iloc[ii], m.iloc[jj], sepw(r.iloc[ii], m.iloc[jj]) if w else None); b.append((a - y, a / y))
                rows.append(dict(arm=arm, chain=p, null=name, k_real=k, n_mixed=len(m), mixed_vertex_pct=100 * m.vertex.mean(), expected=x,
                                 excess=k - x, err=np.std([q[0] for q in b]), ratio=k / x, ratio_err=np.std([q[1] for q in b]), unmatched=miss))
    T = pd.DataFrame(rows); T.to_csv(OUT / 'null_time.csv', index=False); print(T.round(3).to_string())
