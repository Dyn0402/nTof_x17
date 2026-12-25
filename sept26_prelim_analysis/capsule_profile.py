#!/usr/bin/env python3
"""capsule_profile.py -- the height profile of the track source, unfolded, against time since the flash.

Tracks that point at the source in x (|miss| < 15 mm) are binned in (height on the chamber, height where the line crosses the axis plane).  The model is a sum of source slices of
10 mm, each made from the Geant4 12B tracks moved to that height, plus tracks that point nowhere (the same window's tracks that miss the source in x by 45-90 mm).
The efficiency of each chamber row is free (one factor per row), so a dead or weak region cannot imitate a source shape.  Poisson likelihood, EM updates, light smoothing (none = noise).
Closure: the same fit on the model's own whole-wrap and nose-only samples.
    capsule_profile.py [A|C|D ...]"""
import sys
from concurrent.futures import ProcessPoolExecutor as PP
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sept26_prelim_analysis import capsule_b12 as B, capsule_pose as P, capsule_tof as CT
SL = np.arange(-130, 91, 10.); SC = (SL[1:] + SL[:-1]) / 2; YB = np.linspace(-190, 190, 20); HB = np.arange(-260, 241, 10.)
WINS = ((2, 4), (4, 6), (6, 9), (9, 12), (12, 16), (16, 20), (20, 25), (25, 40), (40, 75)); FOOT = {'A': 16.35, 'C': 17.3, 'D': 15.5}
h2 = lambda T: np.histogram2d(T.p0_y, T.hgt, (YB, HB))[0]


def tracks(a, q, rng, r=None):
    """Library rows -> data-like columns, with the reconstruction error of chamber A or C."""
    r = B.resid(a if a in 'AC' else 'A') if r is None else r; i = rng.integers(0, len(r), len(q)); u, v, tu, tv = (q[c].to_numpy() + r[d].to_numpy()[i] for c, d in (('um', 'du'), ('vm', 'dv'), ('tu', 'dtu'), ('tv', 'dtv')))
    return pd.DataFrame(dict(u=u, v=v, tu=tu, tv=tv, oy=q.oy.to_numpy(), ou=q.ou.to_numpy(), ow=q.ow.to_numpy()))


def cols(a, t):
    k = (t.tu.abs() < .5) & (t.tv.abs() < .5) & ((t.u).abs() < P.HALF) & (t.v.abs() < P.HALF) & B.inside(a, t.u, t.v, t.tu, t.tv); t = t[k]; s = {'A': 1, 'C': -1, 'D': 1}[a]
    return pd.DataFrame(dict(pos=s * (t.u - FOOT[a]), disp=-s * t.tu * P.D_PLANE, p0_y=t.v, hgt=t.v - t.tv * P.D_PLANE))


def templates(a, rng):
    q = B.lib(a); t = tracks(a, q, rng); out = []
    for lo in SL[:-1]:
        z = t.copy(); z['v'] += rng.uniform(lo, lo + 10, len(z)) - z.oy; c = cols(a, z); x0 = CT.crossing(c.pos, c.disp)[0]; out.append(h2(c[(c.pos + c.disp - x0).abs() < 15]))
    return np.array(out) / len(q)


def unfold(N, T, bg, n_it=4000, smooth=.02):
    M = np.concatenate([T, bg[None] / max(bg.sum(), 1) * T.sum() / len(T)]); s = np.full(len(M), N.sum() / M.sum()); e = np.ones(N.shape[0])
    for _ in range(n_it):
        mu = np.maximum(np.tensordot(s, M, 1), 1e-12); e = N.sum(1) / np.maximum(mu.sum(1), 1e-9); A = M * e[None, :, None]; s = s * (A * (N / (mu * e[:, None] + 1e-12))).sum((1, 2)) / np.maximum(A.sum((1, 2)), 1e-12)
        k = s[:-1]; s[:-1] = (1 - smooth) * k + smooth * np.convolve(np.r_[k[0], k, k[-1]], [.25, .5, .25], 'valid')
    mu = np.tensordot(s, M, 1) * e[:, None]; ok = mu > 5
    return s, e, ((N - mu)[ok] ** 2 / mu[ok]).sum() / ok.sum(), s[-1] * M[-1].sum() / (s[:, None, None] * M).sum()


def row(a, lab, N, T, bg):
    s, e, c, f = unfold(N, T, bg); p = s[:-1] / s[:-1].sum(); m = (p * SC).sum(); cu = np.r_[0, p.cumsum()]; q = np.interp([.05, .16, .5, .84, .95], cu, SL)
    return dict(arm=a, window=lab, n=int(N.sum()), mean=m, rms=(p * (SC - m) ** 2).sum() ** .5, q05=q[0], q16=q[1], q50=q[2], q84=q[3], q95=q[4], bg_frac=f, chi2_cell=c, **{f's{int(x)}': v for x, v in zip(SC, p)})


def arm(a):
    rng = np.random.default_rng(5); T = templates(a, rng); L = B.lib(a); R = []; zero = np.ones(T.shape[1:])
    for lab, q in (('closure: whole wrap', L), ('closure: nose', L[L.oy < -20])):
        c = cols(a, tracks(a, q, rng)); x0 = CT.crossing(c.pos, c.disp)[0]; m = c.pos + c.disp - x0; R.append(row(a, lab, h2(c[m.abs() < 15]), T, h2(c[(m.abs() > 45) & (m.abs() < 90)]) + 1e-3))
    from sept26_prelim_analysis import paths
    d = CT.load('pass1', (a,)); late = d[d.ms >= 40]; x0 = CT.crossing(late.pos, late.disp)[0]; m = d.pos + d.disp - x0
    if a == 'D': d = d[d.wall]; m = m[d.index]
    for lo, hi in WINS:
        w = (d.ms >= lo) & (d.ms < hi); R.append(row(a, f'{lo}-{hi}', h2(d[w & (m.abs() < 15)]), T, h2(d[w & (m.abs() > 45) & (m.abs() < 90)]) + 1e-3))
    return R


if __name__ == '__main__':
    A = sys.argv[1:] or ['A', 'C', 'D']
    with PP(3) as p: R = pd.DataFrame(sum(p.map(arm, A), []))
    R.to_csv(B.OUT / 'profile.csv', index=False); pd.set_option('display.width', 250); print(R.iloc[:, :12].round(2).to_string()); print((100 * R.set_index(['arm', 'window']).iloc[:, 10:]).round(1).to_string())
