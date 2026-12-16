"""d_map.py -- how much does the charge spreading along the strips (hence the sheet resistance) vary over ONE board?

The bulk-lab notebook has nine points on PCB 4 after the sanding: 1.8 to 3.9 MOhm, rms 21 %. Here the same question for the chambers: the charge of
the 2nd and 3rd neighbours of the Y view (f2, f3; M3-selected near-vertical tracks, rerun/paper1_gap/sharing) is turned into the spreading
constant D with the forward model (results/model_shape.json: f3 against D), per cell. Only RATIOS inside one chamber are used.
Errors: bootstrap in each cell. 'intrinsic' = rms over the cells with the statistical part removed.
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[3]
SW = os.path.join(os.environ.get('WORK_DATA', os.path.expanduser('~/x17_local')), 'nTof_x17/paper1_gap_sharing')
m = json.load(open(REPO / 'rerun/paper1_gap/sharing/results/model_shape.json'))['y']
x = np.log([float(k) for k in m]); G = {i: np.polyfit(x, [np.log(v[i]) for v in m.values()], 2) for i in (1, 2)}
g = np.linspace(-2.5, 2.5, 2001); INV = {}
for i in (1, 2):
    s0 = np.polyval(np.polyder(G[i]), 0.); INV[i] = s0                   # d ln f / d ln D at the pass-1 value
print('d ln f2 / d ln D = %.2f,  d ln f3 / d ln D = %.2f' % (INV[1], INV[2]))
rng = np.random.default_rng(1); out = {}


def cen(v):                                                                  # robust mean
    md = np.median(v); s = 1.4826 * np.median(np.abs(v - md)) + 1e-9
    return v[np.abs(v - md) < 3.5 * s].mean()


def lnD(d, ref):
    return np.array([np.log(max(cen(d.f2.values), 1e-3) / ref[0]) / INV[1], np.log(max(cen(d.f3.values), 1e-3) / ref[1]) / INV[2]])


for ch, n in (('A', 4), ('E', 4), ('D', 2), ('B', 2)):
    d = pd.read_parquet(f'{SW}/shapes_{ch}.parquet'); d = d[(d.view == 'y') & ~d.sat & np.isfinite(d.f2) & np.isfinite(d.f3) & (d.f2 < 4) & (d.f3 < 3)]
    # take out the dependence on the slope and the amplitude, as the sharing study does
    for c in ('f2', 'f3'):
        X = np.c_[d.tan, d.tan ** 2, d.lnamp - d.lnamp.mean()]; X = X - X.mean(0)
        y = d[c].values; k = np.abs(y - np.median(y)) < 4 * 1.4826 * np.median(np.abs(y - np.median(y)))
        d[c] = y - X @ np.linalg.lstsq(np.c_[X, np.ones(len(X))][k], y[k], rcond=None)[0][:-1]
    ref = (cen(d.f2.values), cen(d.f3.values)); e = np.linspace(-1.7, 1.7, n + 1)
    i, j = np.clip(np.searchsorted(e, d.U) - 1, 0, n - 1), np.clip(np.searchsorted(e, d.W) - 1, 0, n - 1)
    M, S = np.full((2, n, n), np.nan), np.full((2, n, n), np.nan)
    for a in range(n):
        for b in range(n):
            c = d[(i == a) & (j == b)]
            if len(c) < 60: continue
            M[:, a, b] = lnD(c, ref); S[:, a, b] = np.std([lnD(c.iloc[rng.integers(0, len(c), len(c))], ref) for _ in range(60)], 0)
    r = {}
    for q, lab in enumerate(('f2', 'f3')):
        v, s = M[q][np.isfinite(M[q])], S[q][np.isfinite(M[q])]
        r[lab] = dict(rms=float(v.std(ddof=1)), stat=float(np.sqrt((s ** 2).mean())), intrinsic=float(np.sqrt(max(v.var(ddof=1) - (s ** 2).mean(), 0))),
                      ratio_max_min=float(np.exp(v.max() - v.min())), map=np.round(np.exp(M[q]), 2).tolist())
    ok = np.isfinite(M[0]); r['corr_f2_f3'] = float(np.corrcoef(M[0][ok], M[1][ok])[0, 1]); r['n'] = len(d); out[ch] = r
    print(f"{ch} n {len(d)}, {n}x{n} cells: " + '; '.join(f"{k}: rms of D {100*r[k]['rms']:.0f} % (stat {100*r[k]['stat']:.0f}, intrinsic {100*r[k]['intrinsic']:.0f}), max/min {r[k]['ratio_max_min']:.2f}" for k in ('f2', 'f3')) + f"; corr(f2, f3) {r['corr_f2_f3']:.2f}")
    print('   D/mean from f3, rows = x low to high, columns = y low to high\n  ', str(np.round(np.exp(M[1]), 2)).replace('\n', '\n   '))
    if ch == 'E':                                                        # the H4 beam spot: X 145-220 mm; region R of rerun/sps_region: Y 222-246 mm
        for lab, w in (('y as in the strip map', (0.0, .55)), ('y mirrored', (-.55, 0.))):
            c = d[d.U.between(-.55, .2) & d.W.between(*w)]; v = lnD(c, ref); s = np.std([lnD(c.iloc[rng.integers(0, len(c), len(c))], ref) for _ in range(100)], 0)
            r['beam spot, ' + lab] = [np.exp(v).tolist(), s.tolist(), len(c)]
            print(f"   beam spot ({lab}): D / board mean {np.exp(v[0]):.2f}+-{s[0]:.2f} (f2), {np.exp(v[1]):.2f}+-{s[1]:.2f} (f3), n {len(c)}")
json.dump(out, open('d_map.json', 'w'), indent=1)
