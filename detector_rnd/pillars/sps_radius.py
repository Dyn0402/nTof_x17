"""Pillar radius from SPS run 63, misses included: median amplitude (miss = 0) against distance to the pillar centre,
telescope position, compared with the geometric shadow for a list of radii.  Bootstrap error."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hexlat import *
z = np.load(W + 'sps63.npz'); s = z['live'] & (z['py'] > 180) & (z['py'] < 262) & (np.abs(z['py'] - 156.5) > 3); px, py = z['px'][s], z['py'][s]; b = z['both'][s]
amp = np.where(b, np.nan_to_num(z['ax'][s] + z['ay'][s]), 0.); lat = Lat('SPStel'); d = lat.dist(px, py); kx = np.round(px * 2).astype(int) * 100 + (py // 8).astype(int)
far = d > 1.2; import pandas as pd; m = pd.Series(amp[far]).groupby(kx[far]).agg(['median', 'size']); j = m.reindex(kx); a0 = j['median'].values; ok = (j['size'].values >= 10) & (a0 > 150); u = amp[ok] / a0[ok]; d = d[ok]; print('tracks', ok.sum())
ed = [0, .2, .35, .5, .65, .8, 1., 1.25, 1.6, 2., 2.7]; rng = np.random.default_rng(0); prof = []
for lo, hi in zip(ed[:-1], ed[1:]):
    v = u[(d >= lo) & (d < hi)]; bt = [np.median(rng.choice(v, len(v))) for _ in range(200)]; prof.append((d[(d >= lo) & (d < hi)].mean(), np.median(v), np.std(bt), len(v))); print(f'  d {prof[-1][0]:.2f}: {prof[-1][1]:.3f} ± {prof[-1][2]:.3f} (n {len(v)})')
p = np.array(prof); out = dict(profile=p.tolist()); dd = np.linspace(0, 2.6, 80)
for spos in (.1, .2, .27):
    best = []
    for R in np.arange(.2, .71, .01):
        T = np.zeros(len(p)); sh = Shade(lat, R, .0030, 30., spos)
        T = sum(np.interp(p[:, 0], sh.d, t) for t in sh.t) / len(sh.t); w = 1 / (p[:, 2] ** 2 + .01 ** 2); g = ((1 - T) * p[:, 1] * w).sum() / ((1 - T) ** 2 * w).sum(); best.append((((p[:, 1] - g * (1 - T)) ** 2 * w).sum(), R, g))
    c = np.array(best); k = c[:, 0].argmin(); e = c[c[:, 0] < c[k, 0] + 1, 1]; out[str(spos)] = [float(c[k, 1]), float((e.max() - e.min()) / 2), float(c[k, 0])]; print(f'  telescope error {spos}: R = {c[k,1]:.2f} ± {(e.max()-e.min())/2:.2f} mm, chi2 {c[k,0]:.1f}/{len(p)-2}')
json.dump(out, open(W + 'sps_radius.json', 'w'))
