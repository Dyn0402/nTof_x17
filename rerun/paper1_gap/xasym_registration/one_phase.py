"""one_phase.py -- does ONE registration phase per June board describe both the asymmetry and the sharing?  (raw October survey)

phi = phi0 + a U + b W, with U, W = column and row in units of 100 mm from the board centre.
1. Blind: phi is fitted to the asymmetry a1 ALONE, a1 = a0 + B_s sin(phi), B_s = size in session s (the cloud width differs),
   |B_s| <= 0.4 (model.py gives at most 0.33). The sharing s1, after removing its dependence on the Y share of the same event and
   a constant per session, is then projected on cos(phi) and sin(phi). Registration predicts a cos term and NO sin term:
   psi = atan2(sin, cos) = 0. The sign of the cos term is not a test, since a1 alone cannot tell phi from pi - phi.
2. Nulls: (i) the same projection with random phase planes; (ii) the planes of A and B laid on the boards without a 780 um print
   (May, det1), whose sharing has its own smooth structure.
3. Joint fit of a1 and s1, with bootstrap errors, compared with two free quadratics.
Sign convention: As < 0 and B < 0 (model.py, strips 486 on 780 um, every cloud width and blur tried). This makes the direction of
the phase physical: phi = 2 pi u / 780 um, u = pad centre minus strip centre.  a < 0 means a strip pitch LARGER than the pads'.
"""
import json
import numpy as np
from scipy.optimize import least_squares
import survey as S
rng = np.random.default_rng(11)
NB, NN, BMAX = 100, 3000, .4
JUNE = ('det3 June-15', 'det2', 'det6', 'det7', 'det4')


def prep(b, yshare=True):
    d = S.table(b)
    d = d[(d.s1.abs() < 3) & (d.a1.abs() < 1.5) & (d.s1y.abs() < 3)]
    d = d[d.groupby('sess').s1.transform('size') > 150]
    U, W = (d.c.values - 255.5) * .0078, (d.r.values - 255.5) * .0078
    ss = np.unique(d.sess); J = np.stack([(d.sess == x).values.astype(float) for x in ss], 1)
    y = d.s1y.values
    X = np.hstack([J, np.c_[y, y ** 2, y ** 3]]) if yshare else J
    clip = lambda v: np.clip(v, *(np.median(v) + np.array([-3.5, 3.5]) * 1.4826 * np.median(np.abs(v - np.median(v)))))
    s = d.s1.values
    for _ in range(3):
        c = np.linalg.lstsq(X, s, rcond=None)[0]
        r = clip(s - X @ c); s = X @ c + r
    return U, W, r - r.mean(), clip(d.a1.values), J, list(ss)


def ph(p, U, W):
    return p[0] + p[1] * U + p[2] * W


def fit(U, W, a, J, s=None, start=None):
    """blind (s None): p = phi0, a, b, a0, B_s...;  joint: p = ..., As, s0 at the end"""
    nj = J.shape[1]; sa, ss = np.std(a), 1 if s is None else np.std(s)

    def res(p):
        f = ph(p, U, W)
        r = (a - p[3] - (J @ p[4:4 + nj]) * np.sin(f)) / sa
        if s is not None:
            r = np.r_[r, (s - p[-1] - p[-2] * np.cos(f)) / ss]
        return np.r_[r, p[1:3] / 3., p[4:4 + nj] / .5]           # weak priors: gradient 3 rad/100 mm, size 0.5
    n = 4 + nj + (0 if s is None else 2)
    lo, hi = -np.full(n, np.inf), np.full(n, np.inf)
    lo[4:4 + nj], hi[4:4 + nj] = -BMAX, 0.
    if s is not None:
        lo[-2], hi[-2] = -BMAX, 0.
    st = [start] if start is not None else [np.r_[f, x, y, 0., np.full(nj, -.15), ([] if s is None else [-.1, 0.])]
                                           for f in (0, 1.57, 3.14, 4.71) for x in (-1.2, 0.1, 1.2) for y in (-1.2, 0.1, 1.2)]
    best = None
    for q in st:
        r = least_squares(res, np.clip(q, lo + 1e-6, hi - 1e-6), bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    return best.x, best.cost


def proj(s, f):
    return np.linalg.lstsq(np.c_[np.ones(len(s)), np.cos(f), np.sin(f)], s, rcond=None)[0][1:]


def quad(U, W, y):
    X = np.c_[np.ones_like(U), U, W, U * U, U * W, W * W]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


if __name__ == '__main__':
    out, planes = {}, {}
    for b in JUNE:
        n = S.NAME[b]; U, W, s, a, J, ss = prep(b); nj = J.shape[1]
        p, _ = fit(U, W, a, J)
        cc, cs = proj(s, ph(p, U, W))
        if cc > 0:                                     # phi -> pi - phi keeps a1 and flips the cosine
            p[:3] = [np.pi - p[0], -p[1], -p[2]]; cc = -cc
        j, _ = fit(U, W, a, J, s)
        B1, B2 = [], []
        for _ in range(NB):
            i = rng.integers(0, len(U), len(U))
            q, _ = fit(U[i], W[i], a[i], J[i], start=p)
            B1.append(np.r_[q[:3], proj(s[i], ph(q, U[i], W[i]))])
            B2.append(fit(U[i], W[i], a[i], J[i], s[i], start=j)[0])
        B1, B2 = np.array(B1), np.array(B2)
        psi = np.degrees(np.arctan2(cs, -cc)); bpsi = np.degrees(np.arctan2(B1[:, 4], -B1[:, 3]))
        k = max(np.hypot(p[1], p[2]), .5); nr = []
        for _ in range(NN):
            th, kk, f = rng.uniform(0, 2 * np.pi), rng.uniform(.5, 1.5) * k, rng.uniform(0, 2 * np.pi)
            nr.append(proj(s, f + kk * (np.cos(th) * U + np.sin(th) * W)))
        nr = np.array(nr); npsi = np.degrees(np.arctan2(nr[:, 1], np.abs(nr[:, 0])))
        pnull = float(((np.abs(nr[:, 0]) >= -cc) & (np.abs(npsi) <= max(abs(psi), bpsi.std()))).mean())
        va = np.var(a); vs = np.var(s); fj = ph(j, U, W)
        ra = a - j[3] - (J @ j[4:4 + nj]) * np.sin(fj); rs = s - j[-1] - j[-2] * np.cos(fj)
        N = len(U); dchi = lambda r, y, base: N * (np.var(y) - np.var(r)) / np.var(quad(U, W, y))
        e = B2.std(0); um = 780 * .0078 / (2 * np.pi)             # um per column for 1 rad / 100 mm
        o = dict(n=N, sessions=ss, blind=dict(phase=p[:3].tolist(), err=B1[:, :3].std(0).tolist(), B=p[4:4 + nj].tolist(),
                 cos=[float(cc), float(B1[:, 3].std())], sin=[float(cs), float(B1[:, 4].std())], psi=[float(psi), float(bpsi.std())], p_null=pnull),
                 joint=dict(phase=j[:3].tolist(), err=e[:3].tolist(), a0=[float(j[3]), float(e[3])], B=[[float(x), float(y)] for x, y in zip(j[4:4 + nj], e[4:4 + nj])],
                            As=[float(j[-2]), float(e[-2])], dchi2_phase=float(dchi(ra, a, 0) + dchi(rs, s, 0)), npar_phase=5 + nj,
                            dchi2_quadratics=float(dchi(quad(U, W, a), a, 0) + dchi(quad(U, W, s), s, 0)), npar_quadratics=12),
                 strip_pitch_minus_pad_um=[float(-j[1] * um), float(e[1] * um)], rotation_mrad=[float(j[2] * um / .78), float(e[2] * um / .78)])
        out[n] = o; planes[n] = p[:3].copy()
        bl, jo = o['blind'], o['joint']
        print(f"{n} n {N}\n  blind: phi0 {p[0]%(2*np.pi):.2f} a {p[1]:+.2f}+-{bl['err'][1]:.2f} b {p[2]:+.2f}+-{bl['err'][2]:.2f} B {np.round(bl['B'],3)} -> sharing cos {cc:+.3f}+-{bl['cos'][1]:.3f} "
              f"sin {cs:+.3f}+-{bl['sin'][1]:.3f} psi {psi:+.0f}+-{bpsi.std():.0f} deg, p(null) {pnull:.4f}\n  joint: phi0 {j[0]%(2*np.pi):.2f} a {j[1]:+.2f}+-{e[1]:.2f} b {j[2]:+.2f}+-{e[2]:.2f} "
              f"a0 {j[3]:+.3f}+-{e[3]:.3f} B {np.round(j[4:4+nj],3)}+-{np.round(e[4:4+nj],3)} As {j[-2]:+.3f}+-{e[-2]:.3f}  dchi2 phase {jo['dchi2_phase']:.0f} ({5+nj} par) vs quadratics {jo['dchi2_quadratics']:.0f} (12)\n"
              f"  strip pitch - pad pitch {o['strip_pitch_minus_pad_um'][0]:+.2f}+-{o['strip_pitch_minus_pad_um'][1]:.2f} um, rotation {o['rotation_mrad'][0]:+.2f}+-{o['rotation_mrad'][1]:.2f} mrad", flush=True)
    print('controls: planes of A and B on boards without the 780 um print (cos, sin of the sharing; sin of a1)')
    for b in ('det3 May', 'det1'):
        U, W, s, a, J, ss = prep(b)
        for q in 'AB':
            f = ph(planes[q], U, W); c = proj(s, f); d = proj(a, f); e = np.std(s) * np.sqrt(2 / len(s))
            out[f'{S.NAME[b]}|plane {q}'] = [*map(float, c), float(d[1]), float(e)]
            print(f'  {S.NAME[b]:5s} plane {q}: s1 cos {c[0]:+.3f} sin {c[1]:+.3f}, a1 sin {d[1]:+.3f} (+-{e:.3f})')
    json.dump(out, open('results/one_phase.json', 'w'), indent=1)
