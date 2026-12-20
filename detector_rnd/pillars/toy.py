"""Electron-by-electron toy with pillars (extends rerun/model_audit/ws_floor/floor_toy.py to two coordinates).

Track at polar angle th, azimuth phi -> ionisation (floor_toy.electrons along the track) -> drift with transverse and
longitudinal diffusion in x AND y -> every electron landing within R of a pillar is removed -> gain, footprint, pulse,
noise, saturation and the production-type fit (floor_toy) of the X view.  The pillar pattern: triangular, spacing a."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', 'rerun', 'model_audit', 'ws_floor')]
import floor_toy as F; F.AUDIT = '/media/ucla/work/paper2_hits/bundles'
def blocked(x, y, R, a, L=0.):
    """inside a pillar: disc of radius R, or a stadium of straight length L along y; triangular lattice of spacing a"""
    if R <= 0: return np.zeros(len(x), bool)
    G = np.array([[2 / (a * np.sqrt(3)), 0], [1 / (a * np.sqrt(3)), 1 / a]]); A = np.linalg.inv(G).T; u = np.c_[x, y] @ G.T; f = u - np.floor(u); d = np.full(len(x), 99.)
    for i in (-1, 0, 1, 2):
        for j in (-1, 0, 1, 2): q = (f - [i, j]) @ A; d = np.minimum(d, np.hypot(q[:, 0], np.maximum(np.abs(q[:, 1]) - L / 2, 0)))
    return d < R
def event(th, phi, P, adc, tmpl, rng, cfgs):
    """one ionisation + drift, read out for every pillar configuration (event-paired)"""
    tt = np.tan(th); z, s = F.electrons(tt, P, rng); u = z / P['v']; n = len(z); cell = rng.uniform(0, 60, 2)
    sT = P['Dp'] * np.sqrt(u); xl = s * np.cos(phi) + rng.normal(0, 1, n) * sT; yl = s * np.sin(phi) + rng.normal(0, 1, n) * sT
    ul = u + rng.normal(0, 1, n) * P['DL'] * np.sqrt(z / 10) / P['v']; gain = rng.gamma(2, .5, n); xoff = rng.uniform(-F.PITCH / 2, F.PITCH / 2); t0 = 300 + rng.uniform(0, 60); tx = tt * np.cos(phi); ty = tt * np.sin(phi)
    xm = P['G'] * tx; pos = np.arange(np.floor((min(0, xm) - 6 * F.PITCH) / F.PITCH), np.ceil((max(0, xm) + 6 * F.PITCH) / F.PITCH) + 1) * F.PITCH; ts = np.arange(F.NSAMP) * F.DT_SAMP
    H = np.interp(ts[None] - (t0 + ul)[:, None], *tmpl, left=0, right=0); W0 = F.footprint(pos, xl + xoff, P['s0']) * (gain * adc)[None]; nz = rng.normal(0, 1, (len(pos), F.NSAMP)) * P['noise']; out = []
    for cf in cfgs:
        k = ~blocked(xl + cell[0], yl + cell[1], *cf); q = gain[k].sum() / gain.sum(); W = W0[:, k] @ H[k] + nz; sat = W >= F.SAT; W = np.minimum(W, F.SAT)
        if k.sum() < 15: out.append((1 - q, np.nan, np.nan, np.nan)); continue
        par, c2, _ = F.fit_event(W, sat, pos, P, tmpl, dict(p0=xoff, tan=tx, t0=t0)); out.append((1 - q, np.degrees(np.arctan(par[1]) - np.arctan(tx)), par[0] - xoff, par[0] + 10 * par[1] - xoff - 10 * tx))
    return out
def job(a):
    det, th, n, seed, cfgs, dp = a; P = F.params(det, 'full'); P['Dp'] *= dp; tmpl = F.load_template(det); adc = F.adc_scale(F.params(det, 'full'), np.random.default_rng(12345)); rng = np.random.default_rng(seed)
    return [event(np.radians(th), rng.uniform(0, 2 * np.pi), P, adc, tmpl, rng, cfgs) for _ in range(n)]
CF = [(0, 4.5)] + [(d / 2, 4.5) for d in (.6, .8, 1., 1.25, 1.5, 2.)] + [(d / 2, 3.) for d in (.4, .6, .8, 1.)] + [(.2, 2.), (.3, 2.), (.4, 2.25), (.15, 4.5, 2.), (.25, 4.5, 2.)]
TH = (0, 2, 5, 10, 20, 30)
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    det, dp, n, tag = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; t = time.time(); js = [(det, th, n // 14, 1000 * k + i, CF, dp) for i, th in enumerate(TH) for k in range(14)]
    with ProcessPoolExecutor(14) as ex: r = list(ex.map(job, js))
    o = np.array([np.concatenate([np.array(x, float) for j, x in zip(js, r) if j[1] == th]) for th in TH]); np.save(f'/media/ucla/work/pillars/toy_{tag}.npy', o); print(o.shape, time.time() - t, 's')
