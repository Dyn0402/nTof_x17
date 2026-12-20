"""Does the bench regression return the true pillar radius?  Toy tracks with a known radius, bench-like angles and position error."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy as Y; from toy import F
from hexlat import *
rng = np.random.default_rng(int(sys.argv[2])); det = sys.argv[1]; P = F.params(det, 'full'); print(det, {k: P[k] for k in ('Dp', 'v', 'DL')}, 'Dp^2/v =', P['Dp'] ** 2 / P['v'], 'mm2/mm')
lat = Lat('A'); lat.p = [4.5, 0, 0, 0, 0]; lat.x0 = lat.y0 = 0; import hexfit as HF; lat.G = HF.recip(4.5); lat.A = np.linalg.inv(lat.G).T; N = 6000; tr = []
for i in range(N):
    tx, ty = rng.normal(0, .2, 2); th = np.hypot(tx, ty); z, s = F.electrons(th, P, rng); n = len(z); sT = P['Dp'] * np.sqrt(z / P['v']); c = rng.uniform(0, 60, 2); ph = np.arctan2(ty, tx)
    tr.append((c, tx, ty, c[0] + s * np.cos(ph) + rng.normal(0, 1, n) * sT, c[1] + s * np.sin(ph) + rng.normal(0, 1, n) * sT, rng.gamma(2, .5, n)))
c = np.array([t[0] for t in tr]); tx = np.array([t[1] for t in tr]); ty = np.array([t[2] for t in tr]); xm, ym = (c + rng.normal(0, .35, c.shape)).T
for R in (.3, .4, .5, .6):
    lost = np.array([t[5][lat.dist(t[3], t[4]) < R].sum() / t[5].sum() for t in tr]); r = np.log(np.clip(1 - lost, .03, 1)) + rng.normal(0, .3, N)
    Rs = np.arange(.2, 1.01, .05); L = []
    for q in Rs: T = Shade(lat, q, P['Dp'] ** 2 / P['v'], P.get('G', 28.5), .35)(xm, ym, tx, ty); L.append(N / 2 * np.log((r - np.log(1 - T)).var()))
    k = min(max(np.argmin(L), 1), len(L) - 2); f = np.polyfit(Rs[k - 1:k + 2], L[k - 1:k + 2], 2); print(f'  true R {R:.2f} (Ø {2*R:.1f}) -> fitted {-f[1]/2/f[0]:.3f}; mean lost {lost.mean():.4f}, area fraction {np.pi*R*R/(4.5**2*.866):.4f}')
