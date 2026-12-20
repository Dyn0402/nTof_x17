"""Bench efficiency against the pillar shadow with the full denominator (rerun/effbudget rays tables), every loss class,
and the charge reserve from the HV scans.  -> effb_<chamber>.json"""
import sys, os, glob, json, re, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench
from hexlat import *
ch = sys.argv[1]; det = {v: k for k, v in bench.PUB.items()}[ch]; D2 = bench.DP2[det]; lat = Lat(ch); R0 = json.load(open(f'{W}dead_{ch}.json'))['R']['0.35'][0]
GOLD = {'A': ['saturday_scan_6-27-26/long_run', 'p2_det1_overnight_6-27-26/long_run'], 'B': ['6-22-26/long_run', '6-22-26/longer_run', '6-22-26/short_run'], 'C': ['overnight_6-26-26/long_run', 'overnight_6-26-26/longer_run'], 'D': ['overnight_6-26-26/long_run', 'overnight_6-26-26/longer_run', 'overnight_6-26-26/short_run']}[ch]
fs = sorted(glob.glob(f'/media/ucla/work/paper1_figs/budget/*/*/{det}/rays_*.parquet')); d0 = pd.read_parquet(fs[0]); cat = [c for c in d0.columns if c.startswith('cat')]
if ch == 'A': print(list(d0.columns))
c5 = 'cat_5' if 'cat_5' in cat else cat[0]; out = dict(chamber=ch)
def load(f):
    d = pd.read_parquet(f); d['run'] = '/'.join(f.split('/')[6:8]); return d[(d.region == 'interior') & d.good_x]
d = pd.concat([load(f) for f in fs if any(g in f for g in GOLD)], ignore_index=True)
evt = pd.concat([pd.read_parquet(f, columns=['x_p0', 'y_p0', 'ref_mesh_x', 'ref_mesh_y', 'x_ok', 'y_ok']) for f in glob.glob(bench.B + f'*/*/{det}/wft/bow_gate_table.parquet') if any(g in f for g in GOLD)])
evt = evt[evt.x_ok & evt.y_ok]; ox, oy = [float(np.median(u[np.abs(u) < 5])) for u in (evt.x_p0 - evt.ref_mesh_x, evt.y_p0 - evt.ref_mesh_y)]
T = Shade(lat, R0, D2, 28.5, .75)((d.mesh_x + ox).values, (d.mesh_y + oy).values, d.tan_x.values, d.tan_y.values); tv = np.hypot(d.tan_x, d.tan_y).values
k = [(d.mesh_x // 30).astype(int), (d.mesh_y // 30).astype(int), d.run]; print(f'{ch}: rays {len(d)}  <T> {T.mean():.3f} rms {T.std():.3f} max {T.max():.2f}  offset ({ox:.2f},{oy:.2f})')
for lab, q in (('all angles', tv < 9), ('tan<0.12', tv < .12)):
    for c in ['detected'] + [x for x in d[c5].value_counts().index if x != 'detected'][:7]:
        e = (d[c5] == c).values.astype(float); r = e - pd.Series(e).groupby([np.asarray(u) for u in k]).transform('mean').values; t = T[q] - T[q].mean(); s = (t * r[q]).sum() / (t * t).sum(); es = r[q].std() / np.sqrt((t * t).sum())
        if c == 'detected' or lab[0] == 'a': print(f'   {lab:10s} {c:16s} {100*e[q].mean():6.2f} %   d/dT {s:+.3f} ± {es:.3f}   pillar contribution {100*s*T[q].mean():+.2f} ± {100*es*T[q].mean():.2f} %')
        out[f'{lab}|{c}'] = [float(e[q].mean()), float(s), float(es), float(s * T[q].mean()), float(es * T[q].mean())]
# reserve
L = []
for f in fs:
    s = '/'.join(f.split('/')[6:8])
    if 'resist_' not in s or 'drift_scan' in s or '6-17' in s or '6-23' in s or (ch == 'A' and 'saturday' not in s) : continue
    V = re.search({'C': 'det6_', 'D': 'det7_'}.get(ch, 'resist_') + r'(\d+)V', s); r = load(f); b = bench.B + s + f'/{det}/wft/bow_gate_table.parquet'
    if not V or len(r) < 100 or not os.path.exists(b): continue
    w = pd.read_parquet(b); w = w[w.x_ok & w.y_ok & ((w.x_p0 - w.ref_mesh_x).abs() < 5) & ((w.y_p0 - w.ref_mesh_y).abs() < 5)]; nsp = r[c5] != 'spark'; L.append((int(V.group(1)), len(r), float((r[c5] == 'detected').mean()), float((r[c5][nsp] == 'detected').mean()), float((~nsp).mean()), float(np.median(.5 * (w.x_q_sum + w.y_q_sum)))))
L.sort(); out['reserve'] = L; print('   HV: eff (eff without discharge events) [discharge %] charge:', ' '.join(f'{v}:{e:.2f}({n:.2f})[{100*s:.0f}]q{q:.0f}' for v, _, e, n, s, q in L)); json.dump(out, open(f'{W}effb_{ch}.json', 'w'), indent=1)
