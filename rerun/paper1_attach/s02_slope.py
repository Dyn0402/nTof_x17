"""s02_slope.py -- model-light loss rate of the head-on drift column: straight line through ln(strip sum) on the plateau
interior, with a jackknife error over the 20 time-ordered blocks.  No Magboltz, no shaper, no gap.
   r = -d ln S / dt  [1/us],   tau = 1/r
Column start/end = steepest rise / steepest fall of the stack; plateau interior = [start + A, end - B]."""
import sys, os, json, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
ST = DATA + '/stacks'
T = np.arange(64) * 60.0
REG = {r['key']: r for r in csv.DictReader(open(os.path.join(REPO, 'rerun', 'sps_registry.csv')))}


def curves(Z, v, arm, h, sat=False):
    """full stack and the leave-one-block-out stacks, un-normalised (mean strip-sum amplitude per event)."""
    S = Z[f'{v}_{arm}_ok_S'].astype(float); N = Z[f'{v}_{arm}_ok_N'].astype(float)
    if sat:
        S = S + Z[f'{v}_{arm}_sat_S']; N = N + Z[f'{v}_{arm}_sat_N']
    c = S.shape[1] // 2; sl = slice(c - h, c + h + 1)
    S, N = S[:, sl], N[:, sl]
    f = lambda Sb, Nb: np.nansum(Sb / np.where(Nb > 0, Nb, np.nan), 0)
    y = f(S.sum(0), N.sum(0))
    jk = np.array([f(S.sum(0) - S[b], N.sum(0) - N[b]) for b in range(S.shape[0])])
    return y, jk


def edges(y):
    """column start and end: half height of the leading edge, and the steepest fall (None if the column runs off the record)"""
    ys = np.convolve(y, np.ones(3) / 3, mode='same')
    pk = np.nanmax(ys[5:40])
    i = int(np.argmax(ys >= 0.5 * pk)); ts = float(np.interp(0.5 * pk, [ys[i - 1], ys[i]], [T[i - 1], T[i]]))
    d = np.gradient(ys, T); j0 = i + 8
    j = j0 + int(np.argmin(d[j0:62]))
    # the end is inside the record only if the signal after it is well below the level before it
    te = float(T[j]) if (j < 59 and ys[min(j + 4, 63)] < 0.45 * ys[max(j - 4, 0)]) else None
    return ts, te


def rate(y, t0, t1):
    m = (T >= t0) & (T <= t1) & (y > 0)
    p = np.polyfit(T[m], np.log(y[m]), 1)
    return -p[0] * 1e3, int(m.sum())          # 1/us


def measure(key, v, h, arm='all', A=350.0, B=300.0, tmax=3700.0, sat=False, fix=None):
    Z = dict(np.load(os.path.join(ST, key + '.npz')))
    y, jk = curves(Z, v, arm, h, sat)
    ts, te = edges(y) if fix is None else fix
    t0 = ts + A; t1 = (te - B) if te is not None else tmax
    r, n = rate(y, t0, t1)
    rj = np.array([rate(q, t0, t1)[0] for q in jk]); nb = len(rj)
    e = np.sqrt((nb - 1) / nb * ((rj - rj.mean()) ** 2).sum())
    return dict(key=key, view=v, h=h, arm=arm, ts=ts, te=te, t0=t0, t1=t1, n=n, r=r, e=e, y=y, jk=jk)


if __name__ == '__main__':
    rows = [('run71_raw__raw700', 'all'), ('run71_raw__raw450', 'all'), ('run71_raw__raw275', 'all'),
            ('run71_raw__raw700', 'zs5'), ('run71_raw__raw450', 'zs5'), ('run71_raw__raw275', 'zs5'),
            ('run63_flat__flat700', 'all'),
            ('run55_flatdrift__d700', 'all'), ('run55_flatdrift__d600', 'all'), ('run55_flatdrift__d500', 'all'), ('run55_flatdrift__d400', 'all'),
            ('run56_m70V__590V', 'all'), ('run56_m70V__625V', 'all'), ('run59_co2__co2', 'all')]
    print(f"{'stack':26s} {'arm':4s} v  h  Vd    start   end    T     fit window     n   r (1/us)        tau (us)")
    for key, arm in rows:
        for v, hs in (('x', (2, 4, 8)), ('y', (8, 12, 16))):
            for h in hs:
                try:
                    m = measure(key, v, h, arm)
                except Exception as ex:
                    print(key, v, h, 'ERR', ex); continue
                Tcol = (m['te'] - m['ts']) if m['te'] else float('nan')
                print(f"{key:26s} {arm:4s} {v} {h:2d} {REG[key]['drift_V']:>5s} {m['ts']:6.0f} {m['te'] or float('nan'):6.0f} {Tcol:6.0f}  "
                      f"[{m['t0']:5.0f},{m['t1']:5.0f}] {m['n']:3d}  {m['r']:6.3f} +- {m['e']:5.3f}   {1/m['r']:5.2f}")
