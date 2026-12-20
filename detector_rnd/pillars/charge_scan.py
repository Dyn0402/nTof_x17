"""Share of the charge lost to the pillars, per track: no fit, so many tracks.  charge_scan.py TAG DP_SCALE  -> charge_TAG.json"""
import sys, json, numpy as np
import toy as Y; from toy import F, CF, TH
tag, dp, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); P = F.params('det3', 'full'); rng = np.random.default_rng(7); out = {}
for th in TH:
    tt = np.tan(np.radians(th)); L = np.zeros((n, len(CF)))
    for e in range(n):
        z, s = F.electrons(tt, P, rng); m = len(z); ph = rng.uniform(0, 2 * np.pi); c = rng.uniform(0, 60, 2); sT = dp * P['Dp'] * np.sqrt(z / P['v']); x = c[0] + s * np.cos(ph) + rng.normal(0, 1, m) * sT; y = c[1] + s * np.sin(ph) + rng.normal(0, 1, m) * sT; g = rng.gamma(2, .5, m); g /= g.sum()
        for k, cf in enumerate(CF): L[e, k] = g[Y.blocked(x, y, *cf)].sum()
    out[th] = dict(mean=L.mean(0).tolist(), **{f'p{int(100*c)}': (L > c).mean(0).tolist() for c in (.5, .7, .8, .9, .95)})
out['cf'] = CF; out['n'] = n; json.dump(out, open(f'/media/ucla/work/pillars/charge_{tag}.json', 'w'))
print(tag, 'diffusion', dp * P['Dp'] * np.sqrt(10 / P['v']), 'mm per sqrt(cm)')
for k, cf in enumerate(CF): print(f'  Ø{2*cf[0]:.2f} a {cf[1]} L {cf[2] if len(cf)>2 else 0}: mean {100*out[0]["mean"][k]:.1f}% |', ' '.join(f'{th}°: >50 {100*out[th]["p50"][k]:.1f} >80 {100*out[th]["p80"][k]:.2f} >90 {100*out[th]["p90"][k]:.2f} |' for th in TH))
