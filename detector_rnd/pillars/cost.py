"""What a pillar costs a reconstructed track: angle, position and efficiency against the shadowed fraction / distance."""
import sys, os, glob, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench
from hexlat import *
ch = sys.argv[1]; det = {v: k for k, v in bench.PUB.items()}[ch]; D2 = bench.DP2[det]; lat = Lat(ch); R0 = json.load(open(f'{W}dead_{ch}.json'))['R']['0.35'][0]; sh = Shade(lat, R0, D2, 28.5, .35)
s68 = lambda a: np.percentile(np.abs(a - np.median(a)), 68)
def bs(f, a, rng=np.random.default_rng(0)): return np.std([f(rng.choice(a, len(a))) for _ in range(60)])
D = []
for f in sorted(glob.glob(bench.B + f'*/*/{det}/wft/bow_gate_table.parquet')):
    sub = f[len(bench.B):].split('/'); gold = {'A': ('saturday_scan', 'long_run_resist_490'), 'A2': 0}
    if det == 'mx17_3' and 'det3_det4' in f: continue
    if not any(k in f for k in ('long_run', 'longer_run', 'short_run')): continue
    if det == 'mx17_2' and '6-17' in f: continue
    d = pd.read_parquet(f); d['run'] = sub[0] + '/' + sub[1]; D.append(d)
d = pd.concat(D, ignore_index=True); d = d[(d.Chi2X < 1) & (d.Chi2Y < 1) & (d.NClusX >= 4) & (d.NClusY >= 4)]
m = (d.ref_mesh_x > 35) & (d.ref_mesh_x < 363) & (d.ref_mesh_y > 35) & (d.ref_mesh_y < 363) & (d.tan_ref_x.abs() < .5) & (d.tan_ref_y.abs() < .5)
if det == 'mx17_7': m &= d.ref_mesh_x > 205
d = d[m & ~d.spark].reset_index(drop=True); ok = d.x_ok & d.y_ok & d.x_quality_ok & d.y_quality_ok & (d.n_tracks == 1)
near = (np.abs(d.x_p0 - d.ref_mesh_x) < 5) & (np.abs(d.y_p0 - d.ref_mesh_y) < 5); out = dict(chamber=ch, R=R0)
# --- resolution of matched tracks against T
g = d[ok & near].copy(); g = g[(g.x_p0 - g.ref_mesh_x).abs() < 3]; T = sh(g.x_p0.values, g.y_p0.values, g.x_tan_theta.values, g.y_tan_theta.values); tv = np.hypot(g.tan_ref_x, g.tan_ref_y).values
for v in 'xy':
    g['dt' + v] = np.degrees(np.arctan(g[f'{v}_tan_theta']) - np.arctan(g[f'tan_ref_{v}'])); g['dp' + v] = g[f'{v}_p0'] + 12 * g[f'{v}_tan_theta'] - g[f'ref_mesh_{v}'] - 12 * g[f'tan_ref_{v}']
    for q in ('dt', 'dp'):                                                 # remove the slow (25 mm) bias maps of the chamber and the per-run offset
        g[q + v] -= g.groupby('run')[q + v].transform('median'); k = (g.x_p0 // 25).astype(int) * 100 + (g.y_p0 // 25).astype(int); g[q + v] -= g.groupby(k)[q + v].transform('median')
print(f'{ch}: tracks {len(g)}, R_eff {R0:.2f}, <T> {T.mean():.3f}')
bins = [0, .01, .04, .08, .13, .2, .5]; tab = []
for a, b in zip(bins[:-1], bins[1:]):
    q = (T >= a) & (T < b) & (tv < .35)
    if q.sum() < 40: continue
    r = [float(T[q].mean()), int(q.sum())]
    for c in ('dtx', 'dty', 'dpx', 'dpy'): u = g[c].values[q]; u = u[np.abs(u) < (5 if c[1] == 't' else 2.5)]; r += [float(s68(u)), float(bs(s68, u))]
    tab.append(r); print(f'  T {a:.2f}-{b:.2f} (mean {r[0]:.3f}, n {r[1]:5d}): s68 angle X {r[2]:.2f}±{r[3]:.2f}° Y {r[4]:.2f}±{r[5]:.2f}°; position X {r[6]:.3f}±{r[7]:.3f} Y {r[8]:.3f}±{r[9]:.3f} mm')
out['res'] = tab
# --- efficiency against distance (reference track; sigma about 0.8 mm)
gp = d[ok & near]; ox, oy = np.median(gp.x_p0 - gp.ref_mesh_x), np.median(gp.y_p0 - gp.ref_mesh_y)
sm = Shade(lat, R0, D2, 28.5, .8); Tm = sm((d.ref_mesh_x + ox).values, (d.ref_mesh_y + oy).values, d.tan_ref_x.values, d.tan_ref_y.values); tv = np.hypot(d.tan_ref_x, d.tan_ref_y).values
e = ((np.abs(d.x_p0 - d.ref_mesh_x) < 5) & (np.abs(d.y_p0 - d.ref_mesh_y) < 5) & d.x_ok & d.y_ok).values.astype(float)
k = (d.ref_mesh_x // 25).astype(int) * 100 + (d.ref_mesh_y // 25).astype(int); r = e - pd.Series(e).groupby([k, d.run]).transform('mean').values
for lab, q in (('all', tv < 9), ('tan<0.12', tv < .12)):
    t = Tm[q] - Tm[q].mean(); s = (t * r[q]).sum() / (t * t).sum(); es = r[q].std() / np.sqrt((t * t).sum()); loss = -s * Tm[q].mean(); out['eff_' + lab] = [float(e[q].mean()), float(s), float(es), float(loss), float(es * Tm[q].mean())]
    print(f'  efficiency {lab}: {e[q].mean():.4f} (n {q.sum()}); d eff / d T = {s:+.3f} ± {es:.3f}; loss due to pillars, chamber average {100*loss:+.2f} ± {100*es*Tm[q].mean():.2f} %')
json.dump(out, open(f'{W}cost_{ch}.json', 'w'), indent=1)
