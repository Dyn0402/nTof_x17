"""pcb4_map.py -- does the 3 x 3 map that Stephan measured on PCB 4 after sanding appear in one of the chambers?

Same inputs and reading as ../sheet_resistance_2026-12-16/d_map.py, but 3 x 3 cells and all five chambers. ln rho = -ln D. The notebook does
not say which way the board lay, so all 8 orientations are tried. Chamber C is PCB 3 and serves as the null test.
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; REPO = H.parents[2]
SW = os.path.join(os.environ.get('WORK_DATA', os.path.expanduser('~/x17_local')), 'nTof_x17/paper1_gap_sharing')
P = np.log([[3.15, 3.7, 3.9], [3.5, 3.1, 3.2], [2.8, 1.8, 2.5]]); P -= P.mean()
m = json.load(open(REPO / 'rerun/paper1_gap/sharing/results/model_shape.json'))['y']; x = np.log([float(k) for k in m])
slope = np.polyval(np.polyder(np.polyfit(x, [np.log(v[2]) for v in m.values()], 2)), 0.)
D4 = [np.rot90(q, k) for q in (P, P.T) for k in range(4)]
rng = np.random.default_rng(1); out = {}


def cen(v):
    md = np.median(v); s = 1.4826 * np.median(np.abs(v - md)) + 1e-9
    return v[np.abs(v - md) < 3.5 * s].mean()


print(f'PCB 4: rms of ln R {P.std(ddof=1):.2f}')
for ch in 'ABCDE':
    d = pd.read_parquet(f'{SW}/shapes_{ch}.parquet'); d = d[(d.view == 'y') & ~d.sat & np.isfinite(d.f3) & (d.f3 < 3)]
    X = np.c_[d.tan, d.tan ** 2, d.lnamp - d.lnamp.mean()]; X = X - X.mean(0); y = d.f3.values
    k = np.abs(y - np.median(y)) < 4 * 1.4826 * np.median(np.abs(y - np.median(y)))
    d = d.assign(f=y - X @ np.linalg.lstsq(np.c_[X, np.ones(len(X))][k], y[k], rcond=None)[0][:-1])
    e = np.linspace(-1.7, 1.7, 4); i, j = [np.clip(np.searchsorted(e, d[q]) - 1, 0, 2) for q in 'UW']
    M, S = np.zeros((3, 3)), np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            v = d.f.values[(i == a) & (j == b)]; M[a, b] = -np.log(max(cen(v), 1e-3)) / slope
            S[a, b] = np.std([np.log(max(cen(v[rng.integers(0, len(v), len(v))]), 1e-3)) / slope for _ in range(80)])
    M -= M.mean(); r = sorted((float(np.corrcoef(M.ravel(), q.ravel())[0, 1]), float((M * q).sum() / (q * q).sum())) for q in D4)[::-1]
    nul = [max(np.corrcoef(rng.permutation(M.ravel()), q.ravel())[0, 1] for q in D4) for _ in range(2000)]
    pv = float(np.mean(np.array(nul) >= r[0][0]))
    print(f'{ch} n {len(d):5d}  rms of ln rho {M.std(ddof=1):.2f} (stat {np.sqrt((S**2).mean()):.2f})  best r {r[0][0]:+.2f} with slope {r[0][1]:+.2f} (1 expected), next {r[1][0]:+.2f}; shuffled cells reach it in {100*pv:.0f} %')
    print('    rho / mean, rows x low to high, columns y low to high:', np.round(np.exp(M), 2).tolist())
    out[ch] = dict(n=len(d), map=np.exp(M).tolist(), stat=S.tolist(), best_r=r[0][0], slope=r[0][1], p=pv)
json.dump(out, open(H / 'pcb4_map.json', 'w'), indent=1)
