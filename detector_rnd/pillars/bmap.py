import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hexfit as HF
from hexlat import *
from scipy.optimize import minimize
ch = sys.argv[1]; x, y, tx, ty, r, D2, gap, sp = HF.data(ch); lat = Lat(ch); N = 4; ex, ey = np.linspace(15, 383, N + 1), np.linspace(26, 372, N + 1); Rs = np.arange(.1, 1.36, .125); M = []; mp = np.zeros((N, N)); me = mp.copy(); mg = []
# local phase first: small shift of the lattice in each region (the film is not perfectly rigid), then the radius
for j in range(N - 1, -1, -1):
    row = []
    for i in range(N):
        m = (x >= ex[i]) & (x < ex[i + 1]) & (y >= ey[j]) & (y < ey[j + 1]); a = [v[m] for v in (x, y, tx, ty, r)]
        def L(R, o):
            lat.off = np.array(o); q = a[4] - np.log(1 - Shade(lat, R, D2, gap, sp, 6)(*a[:4])); return len(q) / 2 * np.log(q.var())
        g = [(L(.65, (u, v)), u, v) for u in (-.3, -.15, 0, .15, .3) for v in (-.3, -.15, 0, .15, .3)]; b = min(g); l = np.array([L(R, b[1:]) for R in Rs]); k = min(max(l.argmin(), 1), len(l) - 2); c = np.polyfit(Rs[k - 1:k + 2], l[k - 1:k + 2], 2); mp[j, i] = -c[1] / 2 / c[0]; me[j, i] = 1 / np.sqrt(2 * abs(c[0])); mg.append((i, j, b[1], b[2])); row.append(f'{2*mp[j,i]:.2f}±{2*me[j,i]:.2f} ({b[1]:+.2f},{b[2]:+.2f})')
    print(ch, 'y', int(ey[j]), ' | '.join(row))
v = mp.ravel(); e = me.ravel(); w = 1 / e ** 2; mu = (v * w).sum() / w.sum(); print(f'{ch} mean diameter {2*mu:.2f}; chi2 of uniform {((v-mu)**2*w).sum():.1f}/{v.size-1}'); json.dump(dict(R=mp.tolist(), e=me.tolist(), ex=ex.tolist(), ey=ey.tolist()), open(f'{W}map_{ch}.json', 'w'))
