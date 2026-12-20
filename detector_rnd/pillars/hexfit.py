"""Fit of the triangular pillar lattice found by spectrum.py, per chamber: spacing, rotation, shift, and the shadow size.

Lattice: r = d + M (n1 a1 + n2 a2), a1 = a (sqrt3/2, -1/2), a2 = a (0, 1).  Harmonics of the first three shells.
The shadowed fraction of a track is expanded as in search.py.  Free: spacing a, rotation, x/y scale ratio, shift d;
the loss amplitude per shell gives (lost area) x (its form factor), hence the effective radius."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.special import j1
from scipy.optimize import minimize
import search as SR
SH = [[(1, 0), (0, 1), (1, -1)], [(1, 1), (2, -1), (1, -2)], [(2, 0), (0, 2), (2, -2)]]      # shells |G|, sqrt3 |G|, 2 |G|
A0 = 4.494
def recip(a, rot=0., an=0.):
    G = np.array([[1 / (a * np.sqrt(3) / 2), 0.], [.5 / (a * np.sqrt(3) / 2), 1 / a]])     # rows G1, G2 (1/mm)
    c, s = np.cos(rot), np.sin(rot); return G @ np.array([[c, s], [-s, c]]) * np.array([1 - an / 2, 1 + an / 2])
def harm(x, y, tx, ty, D2, gap, spos, G, nz=12):
    """complex per-event factor of harmonic G (no disc form factor)"""
    z = (np.arange(nz) + .5) * gap / nz; s2 = spos ** 2 + D2 * z; k = 2 * np.pi * G; k2 = k @ k
    g = (np.exp(-k2 * s2 / 2)[:, None] * np.exp(1j * (k[0] * np.outer(z, tx) + k[1] * np.outer(z, ty)))).mean(0)
    return np.exp(1j * (k[0] * x + k[1] * y)) * g
class Fit:
    def __init__(s, x, y, tx, ty, r, D2, gap, spos, L=20.):
        s.x0, s.y0 = x.mean(), y.mean(); s.x, s.y = x - s.x0, y - s.y0; s.tx, s.ty, s.r = tx, ty, r - r.mean(); s.D2, s.gap, s.sp = D2, gap, spos; s.L = L
        px, py = np.floor(s.x / L).astype(int), np.floor(s.y / L).astype(int); u, inv = np.unique(px * 1000 + py, return_inverse=True)
        s.X = (np.round(u / 1000.)) * L + L / 2; s.Y = (u - np.round(u / 1000.) * 1000) * L + L / 2; s.inv = inv; s.nu = len(u); s.Gn = recip(A0); s.S = []; s.den = []
        for sh in SH:
            for m, n in sh:
                G = m * s.Gn[0] + n * s.Gn[1]; c = harm(s.x, s.y, tx, ty, D2, gap, spos, G); w = s.r * c
                s.S.append(np.bincount(inv, w.real, s.nu) + 1j * np.bincount(inv, w.imag, s.nu)); s.den.append(2 * (np.abs(c) ** 2).sum())
        s.S = np.array(s.S); s.den = np.array(s.den); s.sig = s.r.std(); s.mn = [h for sh in SH for h in sh]
    def amps(s, p):
        """per-harmonic loss amplitude A_k (fraction of charge, before diffusion) and error; p = a, rot, an, dx, dy"""
        a, rot, an, dx, dy = p; G = recip(a, rot, an); out = []
        for i, (m, n) in enumerate(s.mn):
            g = m * G[0] + n * G[1]; g0 = m * s.Gn[0] + n * s.Gn[1]; ph = 2 * np.pi * ((g[0] - g0[0]) * s.X + (g[1] - g0[1]) * s.Y - g[0] * dx - g[1] * dy)
            out.append(-2 * (s.S[i] * np.exp(1j * ph)).sum().real / s.den[i])
        return np.array(out), s.sig / np.sqrt(s.den)
    def obj(s, p, R=.4):
        A, e = s.amps(p); G = recip(p[0], p[1], p[2]); area = p[0] ** 2 * np.sqrt(3) / 2
        f = np.array([np.pi * R * R / area * 2 * j1(2 * np.pi * np.hypot(*(m * G[0] + n * G[1])) * R) / (2 * np.pi * np.hypot(*(m * G[0] + n * G[1])) * R) for m, n in s.mn])
        w = 1 / e ** 2; amp = (A * f * w).sum() / (f * f * w).sum(); return amp, 1 / np.sqrt((f * f * w).sum())
    def fit(s, R=.4):
        best = (-9, None)
        for rot in np.arange(-6, 6.1, 1.5) * 1e-3:
            for a in A0 * (1 + np.arange(-4, 4.1, 1.) * 1e-3):
                for i in range(8):
                    for j in range(8):
                        a2 = a * np.array([0, 1.]); a1 = a * np.array([np.sqrt(3) / 2, -.5]); d = i / 8 * a1 + j / 8 * a2; q, e = s.obj((a, rot, 0., *d), R)
                        if q / e > best[0]: best = (q / e, (a, rot, 0., *d))
        sc = np.array([1e-2, 2e-3, 2e-3, .2, .2]); p0 = np.array(best[1])
        f = lambda u: -(lambda t: t[0] / t[1])(s.obj(p0 + u * sc, R)); m = minimize(f, np.zeros(5), method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-3, fatol=1e-3, initial_simplex=np.vstack([np.zeros(5), np.eye(5)]))); return p0 + m.x * sc, -m.fun
def data(ch):
    if ch == 'SPS' or ch == 'SPStel':
        import sps_joint as J
        L = [J.get(k, 'tel' if ch == 'SPStel' else 'own') for k in ('53', '63', '66')]; x, y, r = (np.concatenate([l[i] for l in L]) for i in range(3)); return x, y, 0 * x, 0 * x, r, .0030, 30., L[0][5]
    (x, y, tx, ty, r), D2, gap, sp = SR.data(ch); return x, y, tx, ty, r, D2, gap, sp
if __name__ == '__main__':
    ch = sys.argv[1]; D = data(ch); F = Fit(*D); p, z = F.fit(); A, e = F.amps(p); area = p[0] ** 2 * np.sqrt(3) / 2; out = dict(chamber=ch, n=len(D[0]), p=list(map(float, p)), x0=F.x0, y0=F.y0, z=float(z))
    print(f'{ch}: n {len(D[0])}  Z {z:.1f}  spacing {p[0]:.4f} mm  rot {p[1]*1e3:+.2f} mrad  aniso {p[2]*1e3:+.2f} permil  shift ({p[3]:+.2f},{p[4]:+.2f})')
    for k, (l, r0) in enumerate((('|G|', 1), ('r3', np.sqrt(3)), ('2G', 2))):
        a_, e_ = A[3 * k:3 * k + 3], e[3 * k:3 * k + 3]; w = 1 / e_ ** 2; m = (a_ * w).sum() / w.sum(); em = 1 / np.sqrt(w.sum()); out[l] = [float(m), float(em)]
        print(f'   shell {l}: A = {100*m:.2f} ± {100*em:.2f} % ({m/em:+.1f}σ)  x cell = {m*area:.3f} ± {em*area:.3f} mm2   [{", ".join(f"{100*v:.2f}" for v in a_)}]')
    for R in (.25, .3, .35, .4, .45, .5, .55, .6): q, eq = F.obj(p, R); print(f'   R {R}: a {q:.2f} ± {eq:.2f}  (lost area {q*np.pi*R*R:.2f} mm2)  Z {q/eq:.1f}')
    json.dump(out, open(f'/media/ucla/work/pillars/hex_{ch}.json', 'w'), indent=1)
