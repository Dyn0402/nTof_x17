"""Folded maps for the report: charge residual (bench) and efficiency (SPS) over the triangular cell; k-space power of chamber A."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hexfit as HF
from hexlat import *
from scipy.ndimage import gaussian_filter
out = {}; N = 36
def tile(u, v, w, lat):                                                     # rectangular view 2 rows x 2 pillars, periodic
    a = lat.a; LX, LY = np.sqrt(3) * a, a; n = np.c_[u - lat.x0 - lat.p[3], v - lat.y0 - lat.p[4]] @ lat.G.T; f = n - np.floor(n); p = f @ np.array([[a * np.sqrt(3) / 2, -a / 2], [0, a]])
    P = np.vstack([p, p + [a * np.sqrt(3) / 2, a / 2]]); w2 = np.r_[w, w]; ix = (np.mod(P[:, 0], LX) / LX * N).astype(int) % N; iy = (np.mod(P[:, 1], LY) / LY * (N // 2 + 3)).astype(int) % (N // 2 + 3)
    S = np.zeros((N // 2 + 3, N)); C = S.copy(); np.add.at(S, (iy, ix), w2); np.add.at(C, (iy, ix), 1); S, C = (gaussian_filter(q, .8, mode='wrap') for q in (S, C)); return S / C
for ch in 'ABC':
    x, y, tx, ty, r, *_ = HF.data(ch); m = np.hypot(tx, ty) < .2; out['map_' + ch] = tile(x[m] + 8 * tx[m], y[m] + 8 * ty[m], r[m] - r[m].mean(), Lat(ch))
    if ch == 'A':
        q = np.arange(-.36, .3601, .0015); L = 360.; ny = np.arange(0, .3601, .0015); X8, Y8 = x + 10 * tx, y + 10 * ty; E1 = np.exp(2j * np.pi * np.outer(q, X8 - 199)).astype('c8'); E2 = np.exp(2j * np.pi * np.outer(ny, Y8 - 199)).astype('c8'); out['pow'] = np.abs((E2 * r.astype('f4')) @ E1.T) ** 2 / (r ** 2).sum(); out['kx'] = q; out['ky'] = ny
z = np.load(W + 'sps63.npz'); s = z['live'] & (z['py'] > 180) & (z['py'] < 262) & (np.abs(z['py'] - 156.5) > 3); out['map_E'] = tile(z['px'][s], z['py'][s], z['both'][s].astype(float), Lat('SPStel'))
np.savez(W + 'folded.npz', **out); p = out['pow']; i = np.argsort(p.ravel())[::-1][:400]; seen = []
for k in i:
    b, a = np.unravel_index(k, p.shape); 
    if all(np.hypot(out['kx'][a] - u, out['ky'][b] - v) > .01 for u, v, _ in seen): seen.append((out['kx'][a], out['ky'][b], p[b, a]))
print([tuple(np.round(t, 4)) for t in seen[:6]]); print({k: (v.min().round(3), v.max().round(3)) for k, v in out.items() if k[:3] == 'map'})
