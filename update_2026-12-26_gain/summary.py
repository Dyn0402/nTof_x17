#!/usr/bin/env python3
"""summary.py: results.json -> summary.json. Relative gain and the first-neighbour share against it (mean of four amplitude bins)."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(H, 'results.json')))
Ls = sorted(R, reverse=True); B = ['450-700', '700-1100', '1100-1800', '1800-3200']; V = dict(zip(Ls, (779.75, 755., 730., 705., 680., 655., 629.75, 605., 580.))); O = {}
for v in 'xy':
    g = {L: float(np.mean([R[L]['q_' + v][p] / R[Ls[0]]['q_' + v][p] for p in ('0.03', '0.05', '0.07')])) for L in Ls}
    s = {L: float(np.mean([R[L][v][b]['share'] for b in B])) for L in Ls}; e = {L: float(np.sqrt(sum(R[L][v][b]['err']**2 for b in B)) / len(B)) for L in Ls}
    x = -np.log2([g[L] for L in Ls]); y = np.array([s[L] for L in Ls]); w = 1 / np.array([e[L] for L in Ls])
    p, c = np.polyfit(x, y, 1, w=w, cov='unscaled'); chi = float((((y - np.polyval(p, x)) * w)**2).sum()); f = max(1., (chi / (len(Ls) - 2))**.5)
    O[v] = dict(points=[dict(V=V[L], gain=g[L], share=s[L], err=e[L]) for L in Ls], rise_pct_per_halving=100 * p[0] / p[1], rise_err_pct=100 * f * c[0, 0]**.5 / p[1], chi2=chi, ndf=len(Ls) - 2)
json.dump(O, open(os.path.join(H, 'summary.json'), 'w'), indent=1); print({v: {k: x for k, x in O[v].items() if k != 'points'} for v in O})
