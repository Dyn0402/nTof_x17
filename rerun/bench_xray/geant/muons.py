"""muons.py [n] -- cosmic muons through the bench: Reyna 2006 spectrum (p > 0.3 GeV/c, mu+/mu- = 1.27), direction and place from straight lines through the
two 50 x 50 cm outer M3 planes (z = 24 and 1302 mm) that cross the 399 mm active area of a chamber at z = 702 mm. -> $WORK_DATA/.../geant/muons.csv (table format of mm_sim)"""
import numpy as np, os, sys
n = int(sys.argv[1]) if len(sys.argv) > 1 else 300000; rng = np.random.default_rng(5); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/nTof_x17/bench_xray/geant/'
def reyna(p, c): L = np.log10(p * c); return c ** 3 * .00253 * (p * c) ** -(.2455 + 1.288 * L - .2555 * L ** 2 + .0209 * L ** 3)
m = 40 * n; H = 1278.; a = rng.uniform(-250, 250, (m, 2)); b = rng.uniform(-250, 250, (m, 2)); t = (a - b) / H; c = 1 / np.sqrt(1 + (t ** 2).sum(1)); x = b + t * 678.; ok = (np.abs(x) < 199.7).all(1)
p = np.exp(rng.uniform(np.log(.3), np.log(1000), m)); f = reyna(p, c) * p * c ** 4; f[~ok] = 0      # dOmega dA between two planes ~ cos^4
k = f > rng.uniform(0, 1, m) * f.max(); print('kept', k.sum()); i = np.flatnonzero(k)[:n]; q = rng.uniform(size=len(i)) < .5595
z = -100.; r = np.c_[np.sqrt((p[i] * 1e3) ** 2 + 105.658 ** 2) - 105.658, t[i] * c[i, None], c[i], x[i] + t[i] * z]
with open(W + 'muons.csv', 'w') as o: o.writelines(f'{j},{"muon+" if q[j] else "muon"},{v[0]:.1f},{v[1]:.5f},{v[2]:.5f},{v[3]:.5f},{v[4]:.2f},{v[5]:.2f}\n' for j, v in enumerate(r))
th = np.degrees(np.arccos(c[i])); print(len(i), 'median p', np.median(p[i]), 'theta 16/50/84', np.percentile(th, [16, 50, 84]), 'mean 1/cos', (1 / c[i]).mean())
