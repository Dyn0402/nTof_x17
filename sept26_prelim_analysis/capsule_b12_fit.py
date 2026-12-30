#!/usr/bin/env python3
"""capsule_b12_fit.py -- the capsule's pose from the 12B tracks after 40 ms (capsule_b12.py: tracks; capsule_profile.py: height unfolding).

height   the unfolded-profile likelihood with the source shape fixed to the posed CFRP wrap (fast beam) + a nose component (thermal captures), the height y_c free;
captures the 4-20 ms windows = the >= 40 ms sample (12B) + the Geant4 capture profile at a free height: an independent height from the other source
pose     x (A, C) and z (D) of the source against height: position x_c, z_c, tilt and fast-beam centre
         (2026-12-30: chi2 does not measure the beam centre, rms 4 between seeds and no clear minimum with the stage3_r5 tables; x_c, z_c and the tilt are right FOR a given beam centre)
    capsule_b12_fit.py height|captures|pose"""
import sys, json, os
from concurrent.futures import ProcessPoolExecutor as PP
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, uproot
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sept26_prelim_analysis import capsule_b12 as B, capsule_profile as Q, capsule_pose as P, capsule_tof as CT
from ear2_beam.beam import HALL_TURN_DEG
OLD_BEAM = os.environ.get('EAR2_OLD_BEAM') == '1'
DATA = B.VTX / 'data'; EXC = lambda y, S, R: np.interp(y, S, R)


@lru_cache(None)
def beam():
    """Fast beam (14-100 MeV, flux weighted) at the capsule: density on a mm grid, axes of the FLUKA geometry (dens() turns)."""
    f = uproot.open(DATA / 'ear2_profile_july2021_L19.3.root' if OLD_BEAM else Path('/media/dylan/data/x17/ear2_beam/ear2_profile_july2021_L19.65.root')); b = f['bands'].arrays(library='np'); v, e = uproot.open(DATA / 'Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); c = np.sqrt(e[1:] * e[:-1]); du = np.log(e[1:] / e[:-1]); H = 0
    for i, lo, hi in zip(b['band'], b['e_lo'], b['e_hi']):
        m = (c > max(lo, 1.4e7)) & (c < min(hi, 1e8)); w = (v * du)[m].sum()
        if w > 0: h, x, z = f[f'prof_{i:03d}'].to_numpy(); h = np.clip(h, 0, None); H = H + w * h / h.sum()
    x = 10 * x; return gaussian_filter(H, 1.0), x[0] + (x[1] - x[0]) / 2, x[1] - x[0]


def dens(x, z):
    """Beam density at chamber-frame (x, z) mm from the pipe axis.  EAR2_OLD_BEAM=1 repeats the results before 2026-12-30: 19.3 m, FLUKA axes used as ours."""
    if not OLD_BEAM: a = np.radians(HALL_TURN_DEG); x, z = -np.sin(a) * x + np.cos(a) * z, -np.cos(a) * x - np.sin(a) * z   # inverse of beam.to_chamber
    H, x0, s = beam(); return map_coordinates(H, [(x - x0) / s, (z - x0) / s], order=1)


@lru_cache(None)
def wrap(n=60000):
    """Points uniform in the CFRP volume, capsule frame (s along the axis, two transverse)."""
    r = np.random.default_rng(4); s = r.uniform(-35, 51, 40 * n); q = 11.6 * np.sqrt(r.random(40 * n)); m = (q < P._rad(s, P.S_AL, P.R_CF)) & (q > P._rad(s, P.S_AL, P.R_AL)); a = r.random(m.sum()) * 2 * np.pi; return s[m][:n], (q[m] * np.cos(a))[:n], (q[m] * np.sin(a))[:n]


def source(xc, yc, zc, ax, az, bx, bz):
    """Points and weights of a capsule at (xc, yc, zc) whose axis leans dx/dy = ax, dz/dy = az; beam centre (bx, bz) in the chamber frame.  The axis passes through (xc, yc, zc) at s = 0."""
    s, p, q = wrap(); n = (1 + ax * ax + az * az) ** .5; x, y, z = xc + (p + ax * s) / n ** 0, yc + s / n - ax * p - az * q, zc + q + az * s; return x, y, z, dens(x - bx, z - bz)


CAP = None
def cap_profile(a):
    """Heights of the capture source at the nominal pose, from the ray trace (Al, thermal beam)."""
    C, _ = P.beam_captures(P.NOMINAL, n=150000, window=(4., 40.)); return C.y.to_numpy(), C.w.to_numpy()


def slices(y, w): h = np.histogram(y, Q.SL, weights=w)[0]; return h / h.sum()


def like(N, comps, n_it=300):
    """Poisson fit of non-negative component yields with one free efficiency per chamber row."""
    M = np.array(comps); M = M / M.sum((1, 2))[:, None, None]; s = np.full(len(M), N.sum() / len(M))
    for _ in range(n_it):
        mu = np.maximum(np.tensordot(s, M, 1), 1e-12); e = N.sum(1) / np.maximum(mu.sum(1), 1e-9); A = M * e[None, :, None]; s = s * (A * (N / (mu * e[:, None] + 1e-12))).sum((1, 2)) / np.maximum(A.sum((1, 2)), 1e-12)
    mu = np.maximum(np.tensordot(s, M, 1) * e[:, None], 1e-9); ok = mu > 5; return 2 * (mu - N + N * np.log(np.maximum(N, 1e-9) / mu)).sum(), s / s.sum(), ((N - mu)[ok] ** 2 / mu[ok]).sum() / ok.sum()


@lru_cache(None)
def hists(a):
    d = CT.load('pass1', (a,)); d = d[d.wall] if a == 'D' else d; late = d[d.ms >= 40]; x0 = CT.crossing(late.pos, late.disp)[0]; m = (d.pos + d.disp - x0).abs(); o = {}
    for lo, hi in Q.WINS: w = (d.ms >= lo) & (d.ms < hi); o[(lo, hi)] = (Q.h2(d[w & (m < 15)]), Q.h2(d[w & (m > 45) & (m < 90)]) + 1e-3)
    return o


def height(a):
    T = Q.templates(a, np.random.default_rng(5)); H = hists(a); N, bg = H[(40, 75)]; yk, wk = cap_profile(a); F = lambda y, w: np.tensordot(slices(y, w), T, 1); R = []
    for off in (0, 5, 10):                                # beam centre relative to the capsule, worst azimuth averaged by the wrap's symmetry
        x, y, z, w = source(0, 0, 0, 0, 0, off, 0)
        for yc in np.arange(-60, 11, 2.): c, s, g = like(N, [F(y + yc, w), F(yk + yc, wk), bg]); R.append(dict(arm=a, beam_off=off, y_c=yc, dev=c, f_b12=s[0], f_nose=s[1], f_bg=s[2], chi2_cell=g))
    # captures: late sample as the 12B template
    K = []
    for win in Q.WINS[1:6]:
        n, b = H[win]
        for yc in np.arange(-70, 21, 2.): c, s, g = like(n, [N, F(yk + yc, wk), b]); K.append(dict(arm=a, window='%d-%d' % win, y_c=yc, dev=c, f_late=s[0], f_nose=s[1], f_bg=s[2], chi2_cell=g))
    return R, K


HH = np.arange(-80, 21, 10.)
FR = {'A': (np.array([1, 0, 0]), np.array([0, 0, 1]), 1), 'C': (np.array([-1, 0, 0]), np.array([0, 0, -1]), -1), 'D': (np.array([0, 0, -1]), np.array([1, 0, 0]), -1)}


def curve(T): return np.array([CT.crossing(T.pos[m], T.disp[m])[:2] if (m := (T.hgt >= h) & (T.hgt < h + 10)).sum() > 200 else (np.nan, np.nan) for h in HH])


@lru_cache(None)
def toylib(a, n=90000, seed=8):
    r = np.random.default_rng(seed); q = B.lib(a); q = q.iloc[r.integers(0, len(q), n)]; t = Q.tracks(a, q, r); t['ov'] = q.oy.to_numpy(); return t, (np.arange(n) + r.random(n)) / n, r.permutation(n)


def toy(a, p, bgT, f):
    x, y, z, w = source(*p); t, u, perm = toylib(a); k = np.searchsorted(np.cumsum(w) / w.sum(), u)[perm]; k = np.minimum(k, len(x) - 1); U, O, s = FR[a]; X = np.stack([x[k], y[k], z[k]]); du = U @ X - t.ou.to_numpy(); dw = O @ X - t.ow.to_numpy(); dv = X[1] - t.ov.to_numpy()
    uu, vv = t.u.to_numpy() + du - t.tu.to_numpy() * dw, t.v.to_numpy() + dv - t.tv.to_numpy() * dw; g = (abs(t.tu) < .5) & (abs(t.tv) < .5) & (abs(uu) < P.HALF) & (abs(vv) < P.HALF) & B.inside(a, uu, vv, t.tu, t.tv); g = g.to_numpy(); tu, tv = t.tu.to_numpy()[g], t.tv.to_numpy()[g]
    T = pd.DataFrame(dict(pos=s * (uu[g] - Q.FOOT[a]), disp=-s * tu * P.D_PLANE, hgt=vv[g] - tv * P.D_PLANE)); nb = int(f / (1 - f) * len(T)); return pd.concat([T, bgT.iloc[:nb]], ignore_index=True)


def pose_data(a):
    d = pd.read_parquet(B.OUT / f'late_{a}.parquet', columns=['ms', 'pos', 'disp', 'hgt', 'wall']); d = d[(d.ms >= 40) & (d.wall | (a != 'D'))]; c = curve(d); r = np.random.default_rng(1); b = d.sample(60000, random_state=1); i = r.permutation(len(b)); bg = pd.DataFrame(dict(pos=b.pos.to_numpy(), disp=b.disp.to_numpy()[i], hgt=b.hgt.to_numpy()[i])); return a, c, bg


FB = {'A': .13, 'C': .21, 'D': .31}; YC = -33.; SYS = .7; ZD = {}


def fit4(arg):
    """Best x_c, z_c and lean for one fast-beam centre (relative to the capsule), Gauss-Newton with common random numbers and finite steps."""
    b, yc, tilt = arg
    if not ZD: ZD.update({a: pose_data(a)[1:] for a in 'ACD'})
    def res(q):
        r = []
        for a in 'ACD': M = curve(toy(a, (q[0], yc, q[1], q[2], q[3], q[0] + b[0], q[1] + b[1]), ZD[a][1], FB[a])); c = ZD[a][0]; r.append((M[:, 0] - c[:, 0]) / np.sqrt(c[:, 1] ** 2 + M[:, 1] ** 2 + SYS ** 2))
        return np.nan_to_num(np.concatenate(r))
    q = np.array([-9., -5., -.15 * tilt, .03 * tilt]); st = np.array([2., 2., .08, .08]); fr = [0, 1, 2, 3] if tilt else [0, 1]; best = None
    for _ in range(4):
        r = res(q); c = (r ** 2).sum()
        if best is None or c < best[0]: best = (c, q.copy(), r)
        J = np.array([(res(q + np.eye(4)[k] * st[k]) - res(q - np.eye(4)[k] * st[k])) / 2 / st[k] for k in fr]).T; q = q.copy(); q[fr] -= np.linalg.solve(J.T @ J, J.T @ r)
    c, q, r = best; e = np.zeros(4); e[fr] = np.sqrt(np.diag(np.linalg.inv(J.T @ J))); return dict(beam_dx=b[0], beam_dz=b[1], y_c=yc, tilt=tilt, chi2=c, x_c=q[0], z_c=q[1], ax=q[2], az=q[3], **dict(zip(('e_x', 'e_z', 'e_ax', 'e_az'), e)), chi2_A=(r[:11] ** 2).sum(), chi2_C=(r[11:22] ** 2).sum(), chi2_D=(r[22:] ** 2).sum())


if __name__ == '__main__':
    pd.set_option('display.width', 230); st = sys.argv[1]
    if st == 'height':
        with PP(3) as p: Z = list(p.map(height, 'ACD'))
        R = pd.DataFrame(sum([z[0] for z in Z], [])); K = pd.DataFrame(sum([z[1] for z in Z], [])); R.to_csv(B.OUT / 'height_scan.csv', index=False); K.to_csv(B.OUT / 'capture_height_scan.csv', index=False)
        print(R.loc[R.groupby(['arm', 'beam_off']).dev.idxmin()].round(3).to_string()); print('drawn height:'); print(R[(R.y_c == 0)].round(3).to_string())
        k = K.loc[K.groupby(['arm', 'window']).dev.idxmin()]; k['dev_at_0'] = [K[(K.arm == r.arm) & (K.window == r.window) & (K.y_c == 0)].dev.iloc[0] - r.dev for r in k.itertuples()]; print(k.round(3).to_string())
    if st == 'pose':
        J = [((0, 0), YC, 0), ((8, 0), YC, 0), ((12, 0), YC, 0), ((0, 0), YC, 1), ((-8, 0), YC, 1), ((8, 0), YC - 5, 1), ((8, 0), YC + 3, 1)] + [((x, z), YC, 1) for x in (4, 8, 12, 16) for z in (-3, 3)] + [((x, 0), YC, 1) for x in (6, 8, 10, 12, 16)]
        with PP(8) as p: R = pd.DataFrame(p.map(fit4, J))
        R.to_csv(B.OUT / 'pose_fit.csv', index=False); print(R.round(3).to_string())
