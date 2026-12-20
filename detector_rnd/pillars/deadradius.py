import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hexfit as HF
from hexlat import *
ch = sys.argv[1]; x, y, tx, ty, r, D2, gap, sp = HF.data(ch); lat = Lat(ch); out = {}
def nll(R, s):
    T = Shade(lat, R, D2, gap, s)(x, y, tx, ty); m = np.log(1 - T); q = r - m; return len(r) / 2 * np.log(q.var()), T
for s in ((sp - .1, sp, sp + .1) if ch[0] != 'S' else (sp,)):
    Rs = np.arange(.0, 1.05, .05) if ch != 'SPS' else np.arange(0, .7, .05); L = np.array([nll(R, s)[0] if R else len(r) / 2 * np.log(r.var()) for R in Rs]); k = np.argmin(L); k = min(max(k, 1), len(L) - 2); c = np.polyfit(Rs[k - 1:k + 2], L[k - 1:k + 2], 2); R0 = -c[1] / 2 / c[0]; e = 1 / np.sqrt(2 * c[0])
    out[f'{s:.2f}'] = (float(R0), float(e), float(L[0] - L.min())); print(f'{ch} s_pos {s:.2f}: effective dead radius {R0:.3f} ± {e:.3f} mm (diameter {2*R0:.2f}); ΔlnL vs no pillar {L[0]-L.min():.0f}')
R0 = out[f'{sp:.2f}'][0]; z8 = 8.; v = np.hypot(tx, ty) < .12; d = lat.dist(x + 10 * tx, y + 10 * ty); T = Shade(lat, R0, D2, gap, sp)(x, y, tx, ty); m = np.log(1 - T); off = (r - m).mean()
prof = []
for a, b in zip(np.r_[0, .25, .45, .65, .85, 1.1, 1.4, 1.7, 2.0, 2.3], np.r_[.25, .45, .65, .85, 1.1, 1.4, 1.7, 2.0, 2.3, 2.7]):
    q = v & (d >= a) & (d < b); n = q.sum()
    if n > 10: prof.append((float(d[q].mean()), float((r[q] - off).mean()), float(r[q].std() / np.sqrt(n)), float(m[q].mean()), int(n)))
print('  near-vertical profile  d: data±err (model):', ' '.join(f'{p[0]:.2f}:{p[1]:+.3f}±{p[2]:.3f}({p[3]:+.3f})' for p in prof))
json.dump(dict(R=out, profile=prof, sp=sp, spacing=lat.a, area=lat.area), open(f'{W}dead_{ch}.json', 'w'), indent=1)
