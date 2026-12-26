"""ptlib.py -- point-deposit and muon charge fits on bench waveforms, with one response model for both (wft pass-1 bundle: measured template,
0.3 mm prompt footprint, drift diffusion Dp, RC spreading in y).

Point: Q arriving at one time ta at position p, transverse variance sigma_p0^2 + Dp^2 u + st2 (st2 = free extra variance, or 0), longitudinal width sl [ns].
Muon: the wft model (24 bins of 60 ns, free non-negative charges) at the fitted (p0, w, t0).
Charges are in the units of the template (ADC at the peak of a unit pulse, summed over strips and time bins), the same for both.
Errors: noise (+) FR x model in quadrature. Clipped samples (raw ADC >= 4090) and TAILSKIP: lower bounds, never charge."""
import os, sys, numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [R, R + '/mx_june_cosmic_qa', R + '/rerun/bench_xray']
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, nnls
from wft import model as wm
from wft.calib import CalibrationBundle
OUT = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'nTof_x17/bench_xray/fit')
FR = 0.05; RAIL = 4090; NS = 32; TS = np.arange(NS) * 60.
_H = {}

def use(row):
    cal = CalibrationBundle.load(f'{OUT}/bundles/{row}'); wm.use_calibration(cal); return cal

def point_resp(plane, pos, p, ta, sl, st2, u):
    """(n_strip, 32) response to unit charge landing at time ta after a drift of u ns"""
    h = wm.HYPER; T = wm.TMPL['x']; g = wm.TGRID; step = g[1] - g[0]
    if sl > .5:
        k = float(sl)
        if k not in _H:
            if len(_H) > 500: _H.clear()
            _H[k] = gaussian_filter1d(T, k / step, mode='nearest')
        T = _H[k]
    v0 = h['sigma_p0'] ** 2 + h['Dp'] ** 2 * max(u, 0.) + st2; D = h.get(f'rc_D_{plane}', 0.)
    pc = np.array([p]); F = wm._fractions_sig(pos, pc, np.sqrt([v0]))[:, 0]
    M = np.outer(F, np.interp(TS - ta, g, T, left=0, right=0))
    if D > 0:
        e = wm.RC_EDGES
        for j in range(1, len(e)):
            Fj = wm._fractions_sig(pos, pc, np.sqrt([v0 + 2 * D * e[j]]))[:, 0]
            M += np.outer(Fj - F, np.interp(TS - ta - .5 * (e[j - 1] + e[j]), g, T, left=0, right=0)); F = Fj
    return M

def window(W, raw, noise, pos, ch, lo, hi, dead):
    s = slice(max(lo, 0), hi); w = W[s].astype(float); cl = raw[s] >= RAIL
    n = np.maximum(noise[s], 3.).astype(float); bad = np.isin(ch[s], dead)
    return dict(W=w, clip=cl, noise=n, pos=pos[s].astype(float), ch=ch[s], bad=bad)

def treat(P, mode):
    """What a clipped strip may say. prod: clipped samples are lower limits, all others are data (points_*.parquet). drop: every sample after the first clipped one is dropped,
    the clipped plateau stays as lower limits. first: only the first clipped sample stays as a lower limit (the overdriven amplifier holds the plateau longer than the pulse). wings: clipped strips left out."""
    c = P['clip']; d = np.zeros(c.shape, bool); h = c.any(1)
    if mode != 'prod' and h.any():
        k = np.where(h, c.argmax(1), 99)[:, None]; aft = np.arange(c.shape[1])[None] > k
        d = aft & ~c if mode == 'drop' else aft if mode == 'first' else np.broadcast_to(h[:, None], c.shape).copy()
    return dict(P, drop=d)

def solve(A, P, sig, n_iter=5):
    """non-negative least squares of the columns A (n, k); clipped samples enter only when the model is below them"""
    y = P['W'].ravel(); cl = P['clip'].ravel(); dr = P['drop'].ravel() if 'drop' in P else np.zeros(cl.shape, bool); ok = ~cl & ~dr & ~np.repeat(P['bad'], NS); cb = cl & ~dr & ~np.repeat(P['bad'], NS)
    s = sig.ravel(); act = np.zeros_like(ok); q = None
    for _ in range(n_iter):
        us = ok | act; q = nnls(A[us] / s[us, None], y[us] / s[us], maxiter=50 * A.shape[1] + 200)[0]; m = A @ q
        new = cb & (m < y) & ~act
        if not new.any(): break
        act |= new
    r = (m - y) / s; r[~ok & ~(cb & (m < y))] = 0.
    return q, m, r, ok

TJ = 0.          # timing error [ns] of a sample: adds TJ x |dm/dt| (used by the refit modes with 'j'; 0 = the first tables)
def sigma(P, m):
    s2 = P['noise'][:, None] ** 2 + (FR * np.maximum(m, 0)) ** 2
    if TJ > 0: d = np.abs(np.diff(m, axis=1, prepend=m[:, :1])); d = np.maximum(d, np.abs(np.diff(m, axis=1, append=m[:, -1:]))); s2 = s2 + (TJ * d / 60.) ** 2
    return np.sqrt(s2)

def muon_q(plane, P, p0, w, t0):
    M = wm.build_matrix(plane, P['pos'], p0, w, t0, wm.HYPER); k = M.max(0) > .02 * M.max(); q = np.zeros(M.shape[1]); sg = sigma(P, P['W'])
    for _ in range(2): qq, m, r, ok = solve(M[:, k], P, sg); m = m.reshape(P['W'].shape); sg = sigma(P, m)
    q[k] = qq; return q, m, (r ** 2).sum() / max(ok.sum() - k.sum() - 2, 1)

def fit_point(plane, P, p, ta, t0, mu=None, free=True, fixt=None):
    """free: st2 and sl are fitted (point-likeness); else st2 = 0, sl = 0 (energy). mu = (p0, w, t0) of the muon in the same window. Returns dict."""
    Mm = None if mu is None else wm.build_matrix(plane, P['pos'], *mu, wm.HYPER)
    if Mm is not None: Mm = Mm[:, Mm.max(0) > .02 * max(Mm.max(), 1e-9)]
    sg = sigma(P, P['W']); st = {}
    def ev(v, sg):
        a = fixt if fixt is not None else v[1]; e = point_resp(plane, P['pos'], v[0], a, v[2] if free else 0., v[3] if free else 0., a - t0).reshape(-1, 1)
        A = e if Mm is None else np.hstack([e, Mm]); q, m, r, ok = solve(A, P, sg, 3); st.update(q=q, m=m, ok=ok, pt=(e[:, 0] * q[0]).reshape(P['W'].shape)); return r
    lo = [p - 3, ta - 400] + ([0., -.05] if free else []); hi = [p + 3, ta + 400] + ([400., 9.] if free else []); xs = [.2, 15.] + ([30., .2] if free else []); X = []
    for dt in (-60., -30., 0., 30., 60.) if fixt is None else (0.,): x0 = [p, ta + dt] + ([20., .05] if free else []); X.append(((ev(x0, sg) ** 2).sum(), x0))
    best = least_squares(ev, min(X)[1], bounds=(lo, hi), args=(sg,), x_scale=xs, max_nfev=15)
    for _ in range(2):
        ev(best.x, sg); sg = sigma(P, st['m'].reshape(P['W'].shape)); best = least_squares(ev, np.clip(best.x, np.array(lo) + 1e-6, np.array(hi) - 1e-6), bounds=(lo, hi), args=(sg,), x_scale=xs, max_nfev=10)
    r = ev(best.x, sg); x = best.x; near = st['pt'] > 3 * P['noise'][:, None]
    nn = near & ~P['clip'] & ~P['bad'][:, None] & ~P.get('drop', np.zeros(near.shape, bool)); c2 = (r.reshape(near.shape)[nn] ** 2).mean() if nn.any() else np.nan
    return dict(q=st['q'][0], p=x[0], ta=x[1] if fixt is None else fixt, sl=x[2] if free else 0., st2=x[3] if free else 0., chi2=(r ** 2).sum() / max(st['ok'].sum() - len(x) - len(st['q']), 1), chi2n=c2,
                nclip=int((P['clip'] & near).sum()), nclipstrip=int((P['clip'] & near).any(1).sum()), fclip=float(st['pt'][P['clip'] & near].sum() / max(st['pt'][near].sum(), 1)), qmu=st['q'][1:].sum(), m=st['m'].reshape(P['W'].shape), pt=st['pt'])

def fit_muon(plane, P, p0, w, t0):
    PP = dict(W=np.where(P['clip'], np.maximum(P['W'], 3600.), np.minimum(P['W'], 3549.)), pos=P['pos'], noise=P['noise'], ch=P['ch'])
    return wm.fit_plane_raw(PP, plane, p0, w, t0, t0_prior=(t0, .05))

DT0, DTS = 8., 12.          # arrival time x - y of unclipped points of Run 1 (after the t0 of each view): offset and spread [ns]
def fit_pair(PX, PY, p, ta, t0, mu=(None, None), hard=False):
    """both views at once, st2 = sl = 0: positions and charges free per view, arrival times tied to DT0 (weight: DTS / 10, or rigidly) (no tie between the charges, so x-y agreement stays a test). Returns [dict x, dict y]"""
    PP = (PX, PY); MM = []
    for v, P, m in zip('xy', PP, mu):
        B = None if m is None else wm.build_matrix(v, P['pos'], *m, wm.HYPER); MM.append(None if B is None else B[:, B.max(0) > .02 * max(B.max(), 1e-9)])
    sg = [sigma(P, P['W']) for P in PP]; st = [{}, {}]
    def ev(x, sg):
        R = [np.array([(x[1] - t0[0] - x[3] + t0[1] - DT0) / (.02 if hard else DTS / 10.)])]
        for k in (0, 1):
            P = PP[k]; e = point_resp('xy'[k], P['pos'], x[2 * k], x[2 * k + 1], 0., 0., x[2 * k + 1] - t0[k]).reshape(-1, 1); A = e if MM[k] is None else np.hstack([e, MM[k]]); q, m, r, ok = solve(A, P, sg[k], 3)
            st[k].update(q=q, m=m, ok=ok, pt=(e[:, 0] * q[0]).reshape(P['W'].shape), r=r); R.append(r)
        return np.concatenate(R)
    lo = [p[0] - 3, ta[0] - 400, p[1] - 3, ta[1] - 400]; hi = [p[0] + 3, ta[0] + 400, p[1] + 3, ta[1] + 400]; xs = [.2, 15., .2, 15.]; T = .5 * (ta[0] - t0[0] + ta[1] - t0[1]); X = []
    for dt in (-90., -60., -30., 0., 30., 60.): x0 = [p[0], t0[0] + T + 4 + dt, p[1], t0[1] + T - 4 + dt]; X.append(((ev(x0, sg) ** 2).sum(), x0))
    b = least_squares(ev, min(X)[1], bounds=(lo, hi), args=(sg,), x_scale=xs, max_nfev=20)
    for _ in range(2): ev(b.x, sg); sg = [sigma(P, s['m'].reshape(P['W'].shape)) for P, s in zip(PP, st)]; b = least_squares(ev, b.x, bounds=(lo, hi), args=(sg,), x_scale=xs, max_nfev=12)
    ev(b.x, sg); O = []
    for k in (0, 1):
        P, s = PP[k], st[k]; near = s['pt'] > 3 * P['noise'][:, None]; nn = near & ~P['clip'] & ~P['bad'][:, None] & ~P.get('drop', np.zeros(near.shape, bool)); cl = P['clip'] & near
        O.append(dict(q=s['q'][0], p=b.x[2 * k], ta=b.x[2 * k + 1], chi2=(s['r'] ** 2).sum() / max(s['ok'].sum() - 3 - len(s['q']), 1), chi2n=(s['r'].reshape(near.shape)[nn] ** 2).mean() if nn.any() else np.nan, nclip=int(cl.sum()), nclipstrip=int(cl.any(1).sum()), fclip=float(s['pt'][cl].sum() / max(s['pt'][near].sum(), 1)), wing=float(s['pt'][nn].sum() / max(s['pt'][near].sum(), 1))))
    return O
