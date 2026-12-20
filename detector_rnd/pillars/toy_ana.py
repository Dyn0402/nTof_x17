"""Summary of a toy scan: charge lost, angle and position resolution, bad tracks per pillar configuration.  toy_ana.py TAG"""
import sys, json, numpy as np
from toy import CF, TH
W = '/media/ucla/work/pillars/'; tag = sys.argv[1]; o = np.load(f'{W}toy_{tag}.npy'); s68 = lambda a: np.percentile(np.abs(a - np.median(a)), 68); rng = np.random.default_rng(0); out = []; A = 4.5 ** 2 * np.sqrt(3) / 2
for c, cf in enumerate(CF):
    R, a, L = (*cf, 0.)[:3]; cov = (np.pi * R * R + 2 * R * L) / (a * a * np.sqrt(3) / 2); row = dict(D=2 * R, a=a, L=L, cov=cov, th=[]); s = f'Ø{2*R:.2f} a {a:.2f} L {L:.0f} cover {100*cov:5.1f}% |'
    for t, th in enumerate(TH):
        f, dt, dp, dm = o[t, :, c].T; n = len(f); ref = np.nan_to_num(o[t, :, 0, 1], nan=9.); g = np.isfinite(dt); dd = np.where(g, dt, 99.); r0 = s68(ref)
        bi = rng.integers(0, n, (80, n)); rat = np.std([s68(dd[i]) / s68(ref[i]) for i in bi]); rr = s68(dd) / r0
        row['th'].append(dict(th=th, lost=f.mean(), p50=(f > .5).mean(), p80=(f > .8).mean(), p90=(f > .9).mean(), s=s68(dd), ratio=rr, eratio=rat, bad=(np.abs(dd) > 3).mean(), bad0=(np.abs(ref) > 3).mean(), pos=s68(np.where(g, dm, 99.)), p0=s68(np.where(g, dp, 99.)), n=n)); s += f' {th}°: {rr:.2f}±{rat:.2f} >50%:{100*(f>.5).mean():.1f} >80%:{100*(f>.8).mean():.1f} |'
    out.append(row); print(s)
json.dump(out, open(f'{W}toysum_{tag}.json', 'w'), indent=1)
