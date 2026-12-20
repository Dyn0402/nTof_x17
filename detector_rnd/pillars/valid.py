"""Toy against data: angle error against the predicted shadow T, bench-like angles, the measured radius of the chamber.  valid.py CH DET"""
import sys, json, numpy as np
import toy as Y; from toy import F
from hexlat import *
import hexfit as HF
def job(a):
    ch, det, n, seed = a; R = json.load(open(f'{W}dead_{ch}.json'))['R']['0.35'][0]; P = F.params(det, 'full'); tm = F.load_template(det); adc = F.adc_scale(P, np.random.default_rng(12345)); rng = np.random.default_rng(seed); o = []
    class RR:                                                    # records the cell position drawn first by uniform(0,60,2)
        def __init__(s, r): s.r = r; s.c = None
        def __getattr__(s, k): return getattr(s.r, k)
        def uniform(s, a=0, b=1, size=None):
            u = s.r.uniform(a, b, size)
            if b == 60 and size == 2: s.c = u
            return u
    w = RR(rng)
    for _ in range(n):
        tx, ty = rng.normal(0, .17, 2); th = np.arctan(np.hypot(tx, ty)); ph = np.arctan2(ty, tx); e = Y.event(th, ph, P, adc, tm, w, [(0, 4.5), (R, 4.5)]); o.append([*w.c, tx, ty, e[0][1], e[1][1], e[1][0]])
    return o
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    ch, det = sys.argv[1:3]
    with ProcessPoolExecutor(int(sys.argv[3])) as ex: o = np.array(sum(ex.map(job, [(ch, det, 300, 50 + i) for i in range(int(sys.argv[3]))]), []), float)
    R = json.load(open(f'{W}dead_{ch}.json'))['R']['0.35'][0]; P = F.params(det, 'full'); lat = Lat(ch); lat.p = [4.5, 0, 0, 0, 0]; lat.x0 = lat.y0 = 0; lat.G = HF.recip(4.5); lat.A = np.linalg.inv(lat.G).T; rng = np.random.default_rng(3)
    T = Shade(lat, R, P['Dp'] ** 2 / P['v'], 28.5, .35)(o[:, 0] + rng.normal(0, .35, len(o)), o[:, 1] + rng.normal(0, .35, len(o)), o[:, 2], o[:, 3]); s68 = lambda a: np.percentile(np.abs(a - np.median(a)), 68); out = []
    for a, b in ((0, .04), (.04, .08), (.08, .13), (.13, .2), (.2, .5)):
        q = (T >= a) & (T < b); dt = np.nan_to_num(o[q, 5], nan=99); d0 = np.nan_to_num(o[q, 4], nan=99); bt = np.std([s68(rng.choice(dt, len(dt))) for _ in range(80)]); out.append([float(T[q].mean()), float(s68(d0)), float(s68(dt)), float(bt), int(q.sum())]); print(f'{ch} T {a}-{b} n {q.sum()}: toy s68 angle no pillar {s68(d0):.2f}, with {s68(dt):.2f} ± {bt:.2f}')
    json.dump(out, open(f'{W}valid_{ch}.json', 'w'))
