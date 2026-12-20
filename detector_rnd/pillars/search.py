"""Lattice search with free shift, rotation and scale (harmonic matched filter), with off-lattice null and injections.

T_e(shift) is expanded in lattice harmonics k = 2 pi (m, n) / pitch, |m|,|n| <= 2:
  c_ek = coverage * [2 J1(kR)/(kR)] * < exp(-k^2 s(z)^2 / 2) exp(i k.(x_e + t_e z)) >_z
The sums over events are kept per 25 mm patch, so a rotation and a scale only change the phase of each patch.
usage: search.py CHAMBER   (A B C D E or SPS63 SPS66 SPS53)"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.special import j1
from shadow import PITCH, PHASE, NZ, Shadow
H = [(m, n) for m in range(0, 3) for n in range(-2, 3) if (m, n) > (0, 0)]
ROT = np.arange(-6, 6.01, .5) * 1e-3; SC = np.arange(-3, 3.01, .5) * 1e-3; NS = 16
def patches(x, y, tx, ty, r, R, D2, gap, spos, pitch, L=25.):
    z = (np.arange(NZ) + .5) * gap / NZ; s2 = spos ** 2 + D2 * z
    px, py = (x // L).astype(int), (y // L).astype(int); k0 = px * 1000 + py; u, inv = np.unique(k0, return_inverse=True)
    X = (u // 1000 + .5) * L; Y = (u % 1000 + .5) * L; C = []; den = 0.
    for m, n in H:
        kx, ky = 2 * np.pi * m / pitch, 2 * np.pi * n / pitch; k = np.hypot(kx, ky)
        f = np.pi * R * R / pitch ** 2 * 2 * j1(k * R) / (k * R)
        e = np.exp(1j * (kx * (x - PHASE) + ky * (y - PHASE)))
        g = (np.exp(-k * k * s2 / 2)[:, None] * np.exp(1j * (kx * np.outer(z, tx) + ky * np.outer(z, ty)))).mean(0)
        c = f * e * g; w = r * c
        C.append(np.bincount(inv, w.real, len(u)) + 1j * np.bincount(inv, w.imag, len(u))); den += 2 * (np.abs(c) ** 2).sum()
    return X, Y, np.array(C), den
def search(x, y, tx, ty, r, R, D2, gap, spos, pitch=PITCH, rot=ROT, sc=SC):
    r = r - r.mean(); X, Y, C, den = patches(x, y, tx, ty, r, R, D2, gap, spos, pitch)
    cx, cy = np.average(X, weights=np.abs(C[0]) + 1e-9), np.average(Y, weights=np.abs(C[0]) + 1e-9); sig = r.std() / np.sqrt(den)
    g = np.arange(NS) * pitch / NS; K = np.array([(2 * np.pi * m / pitch, 2 * np.pi * n / pitch) for m, n in H])
    E = np.exp(-1j * (K[:, 0, None] * g)), np.exp(-1j * (K[:, 1, None] * g)); best = dict(z=-9); zmin = 9
    for th in rot:
        for s in sc:
            ddx = s * (X - cx) - th * (Y - cy); ddy = s * (Y - cy) + th * (X - cx)
            Q = (C * np.exp(-1j * (K[:, 0, None] * ddx + K[:, 1, None] * ddy))).sum(1)
            a = -2 * np.einsum('k,ki,kj->ij', Q, *E).real / den; i = np.unravel_index(a.argmax(), a.shape); z = a[i] / sig; zmin = min(zmin, a.min() / sig)
            if z > best['z']: best = dict(z=float(z), a=float(a[i]), dx=float(g[i[0]]), dy=float(g[i[1]]), rot_mrad=float(th * 1e3), scale_pm=float(s * 1e3))
    best['sig_a'] = float(sig); best['zmin'] = float(zmin); return best
def inject(x, y, tx, ty, r, R, D2, gap, spos, a, rng, rot=1.7e-3, sc=.8e-3, d=(1.1, 2.0)):
    xt, yt = x + rng.normal(0, spos, len(x)), y + rng.normal(0, spos, len(x))
    xc, yc = x.mean(), y.mean(); T = Shadow(R, D2, gap, 1e-3)(xt - d[0] - sc * (x - xc) + rot * (y - yc), yt - d[1] - sc * (y - yc) - rot * (x - xc), tx, ty)
    return r + np.log(np.maximum(1 - a * T, .03))
def data(ch):
    if not ch.startswith('SPS'):
        import bench; det = {v: k for k, v in bench.PUB.items()}[ch]; d = bench.load(det)
        return [d[k].values for k in ('x', 'y', 'tx', 'ty', 'r')], bench.DP2[det], 28.5, .35
    os.environ.setdefault('SPS_REGION_DATA', '/media/ucla/work/pillars/eos/cosmic_bench/x17rerun/sps_region')
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'rerun', 'sps_region')); import common as C
    from shadow import smooth_resid
    d = C.load_tel('run' + ch[3:]); a = C.align(d); x, y = d.d4_x_c_pos.values, d.d4_y_c_pos.values; q = (d.d4_x_c_q_sum + d.d4_y_c_q_sum).values
    g = np.isfinite(x) & np.isfinite(y) & (np.abs(a['rx']) < 1.5) & (np.abs(a['ry']) < 1.5) & (np.abs(y - 156.5) > 3) & (np.abs(y - 250.4) > 1) & (q > 0)
    x, y, q = x[g], y[g], np.log(q[g]); r = smooth_resid(x, y, q, np.zeros(len(x), int), cell=5.)
    return [x, y, 0 * x, 0 * y, r], .0021, 30., .22
if __name__ == '__main__':
    ch = sys.argv[1]; D, D2, gap, sp = data(ch); rng = np.random.default_rng(3); out = dict(chamber=ch, n=len(D[0]), rms_r=float(D[4].std()))
    for R in (.3, .4, .5):
        b = search(*D, R, D2, gap, sp); nul = [search(*D, R, D2, gap, sp, pitch=PITCH * f)['z'] for f in (.86, .93, 1.07, 1.14)]
        Di = D[:4] + [inject(*D, R, D2, gap, sp, 1., rng)]; i = search(*Di, R, D2, gap, sp); Di = D[:4] + [inject(*D, R, D2, gap, sp, .5, rng)]; h = search(*Di, R, D2, gap, sp)
        out[f'R{R}'] = dict(data=b, null_z=nul, inj1=i, inj05=h)
        print(f"{ch} R {R}: n {len(D[0])} data max Z {b['z']:.1f} (a {b['a']:.2f}±{b['sig_a']:.2f}, rot {b['rot_mrad']:+.1f} mrad, scale {b['scale_pm']:+.1f} permil, min Z {b['zmin']:.1f}); off-lattice max {', '.join(f'{v:.1f}' for v in nul)} | injected a=1: Z {i['z']:.1f} a {i['a']:.2f} rot {i['rot_mrad']:+.1f} sc {i['scale_pm']:+.1f}; a=0.5: Z {h['z']:.1f} a {h['a']:.2f}", flush=True)
    json.dump(out, open(f'/media/ucla/work/pillars/search_{ch}.json', 'w'), indent=1)
