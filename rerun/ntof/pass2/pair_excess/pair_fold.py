#!/usr/bin/env python3
"""pair_fold.py -- the predicted same-chamber pair fraction with the two-track efficiency folded over the TRUE SEPARATION of the triggered pairs,
instead of one average efficiency taken from the digitised (not trigger-selected) sample.  New library he055e49.  -> results/pair_fold.csv"""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; W = Path('/media/ucla/work/ntof_pass2'); G = W / 'g4_sim/same_arm/out'; R = W / 'g4_sim/pair_response'
E = np.array([0, 24, 40, 80, 400.]); WM = 35.1; TM = .5; rng = np.random.default_rng(1); rows = []
D = pd.read_csv(W / 'ana/same_chamber/cmp_he055e49/cmp_tof_fit.csv').set_index('arm')
P = pd.read_parquet(G / 'g4_pairs.parquet'); S = pd.read_parquet(G / 'g4_singles.parquet')
for a in 'AC':
    j = json.load(open(R / f'g4_{a}_ear2_he055e49_pass2_response.json')); q = pd.read_parquet(R / f'g4_{a}_ear2_he055e49_pass2_pairs.parquet'); q = q[q.kind.str.startswith('true')]
    p = P[(P.arm == a)]; ok = (p[['tu1', 'tv1', 'tu2', 'tv2']].abs() < TM).all(axis=1); p = p[ok]
    at = lambda c, t, n: p[f'{c}0{n}'] + p[f'{t}{n}'] * (WM - p[f'w0{n}'])
    d = np.maximum((at('u', 'tu', 1) - at('u', 'tu', 2)).abs(), (at('v', 'tv', 1) - at('v', 'tv', 2)).abs()).to_numpy(); tr = p.trig.to_numpy(bool)
    s = S[(S.arm == a) & (S.tu.abs() < TM) & (S.tv.abs() < TM)]; nT = s[s.trig].groupby(['file', 'event']).ngroups
    n = np.histogram(q.dmax, E)[0]; k = np.histogram(q.dmax[q.found_both.astype(bool)], E)[0]; eff = k / n
    for lab, m in (('all events', np.ones(len(d), bool)), ('triggered', tr)):
        h = np.histogram(d[m], E)[0]; f = h / h.sum()
        o = dict(arm=a, sample=lab, pairs=int(h.sum()), **{f'share_{int(E[i])}_{int(E[i + 1])}': f[i] for i in range(4)}, eff_folded=(f * eff).sum(), eff_err=np.sqrt((f**2 * eff * (1 - eff) / n).sum()), eff_average=j['p_ge2_given_2'])
        if lab == 'triggered':
            r2 = h.sum() / nT; pred = (r2 * o['eff_folded'] + (1 - r2) * j['p_ge2_given_1_lt40']) / j['p_ge1_given_1']; e = pred * np.hypot(o['eff_err'] / o['eff_folded'], h.sum()**-.5)
            o.update(r2=r2, predicted=pred, pred_err=e, data=D.a[a], data_over_g4=D.a[a] / pred, ratio_err=D.a[a] / pred * np.hypot(e / pred, D.a_err[a] / D.a[a]))
        rows.append(o)
T = pd.DataFrame(rows); T.to_csv(HERE / 'results/pair_fold.csv', index=False); print(T.round(4).T.to_string())
