"""Chamber E in the SPS beam, runs 53 + 63 + 66 together.  Mixed lattice harmonics only (m != 0 and n != 0): blind to any
structure that depends on X alone or on Y alone (strip gains, broken-strip bands, telescope and centroid quantisation).
Two position sources: the chamber's own centroid, and the telescope."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search as SR
from shadow import *
SR.H = [(m, n) for m in range(1, 4) for n in (-3, -2, -1, 1, 2, 3)]
def demean1d(x, y, r, w=.195, it=3):
    for _ in range(it):
        for u in (x, y):
            k = (u / w).astype(int); k -= k.min(); n = np.bincount(k); r = r - (np.bincount(k, r) / np.maximum(n, 1))[k]
    return r
def get(run, src):
    [x, y, _, _, r], D2, gap, sp = SR.data('SPS' + run)
    if src == 'tel':
        import common as C
        d = C.load_tel('run' + run); a = C.align(d); X, Y = d.d4_x_c_pos.values, d.d4_y_c_pos.values; q = (d.d4_x_c_q_sum + d.d4_y_c_q_sum).values
        g = np.isfinite(X) & np.isfinite(Y) & (np.abs(a['rx']) < 1.5) & (np.abs(a['ry']) < 1.5) & (np.abs(Y - 156.5) > 3) & (np.abs(Y - 250.4) > 1) & (q > 0)
        x, y = a['px'][g], a['py'][g]; sp = .27
    return x, y, demean1d(x, y, r), D2, gap, sp
if __name__ == '__main__':
    src = sys.argv[1]; P = {k: get(k, src) for k in ('53', '63', '66')}; rng = np.random.default_rng(1)
    J = [np.concatenate([P[k][i] for k in P]) for i in range(3)]; D2, gap, sp = P['53'][3:]; P['all'] = (*J, D2, gap, sp)
    rot = np.arange(-6, 6.1, 1.) * 1e-3; sc = np.arange(-2, 2.1, 1.) * 1e-3; out = {}
    for k, (x, y, r, D2, gap, sp) in P.items():
        o = 0 * x; R = .3
        def S(rr, p=PITCH): return SR.search(x, y, o, o, rr, R, D2, gap, sp, pitch=p, rot=rot, sc=sc)
        b = S(r); nul = [S(r, PITCH * f)['z'] for f in (.86, .93, 1.07, 1.14)]; inj = {a: S(demean1d(x, y, SR.inject(x, y, o, o, r, R, D2, gap, sp, a, rng))) for a in (1., .5, .25)}
        # fixed at the Gerber phase
        X, Y, C, den = SR.patches(x, y, o, o, r - r.mean(), R, D2, gap, sp, PITCH); a0 = -2 * C.sum().real / den; e0 = r.std() / np.sqrt(den)
        out[k] = dict(n=len(x), gerber=[float(a0), float(e0)], data=b, null=nul, inj={str(a): v for a, v in inj.items()})
        print(f"{src} run {k}: n {len(x)} slope at Gerber phase {a0:+.3f} ± {e0:.3f} | free: max Z {b['z']:.1f} (a {b['a']:.2f}), min Z {b['zmin']:.1f}; off-lattice {', '.join(f'{v:.1f}' for v in nul)} | injected " + '; '.join(f"a={a}: Z {v['z']:.1f}, a {v['a']:.2f}" for a, v in inj.items()), flush=True)
    json.dump(out, open(f'/media/ucla/work/pillars/sps_joint_{src}.json', 'w'), indent=1)
