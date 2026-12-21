"""Pillar excess with the track angle controlled: in bins of the reference |tan| (both views), compare s68 of the map CV
residual for low shadow (T < 0.03) and the full sample; the excess s68^2(all)-s68^2(low T) is averaged over angle bins
weighted by count. Also T quantiles inside each angle bin (T distribution depends on angle)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remainder_phase as R, remainder_maps as M
rng = np.random.default_rng(11)
for ch in (sys.argv[1:] or ['A', 'B']):
    d = M.load(ch); c = d[d.clean].copy(); T, _ = R.T_shadow(ch, c); c['T'] = T
    tv = np.hypot(c.tan_ref_x, c.tan_ref_y).values; ab = np.digitize(tv, [.05, .1, .15, .2, .3])
    for v in 'xy':
        al = c[f'M_{v}'].values; ok = np.abs(al) <= 5; Tv = c['T'].values
        def est(idx):
            num = den = 0.
            for b in np.unique(ab):
                s = idx[ab[idx] == b]; s = s[ok[s]]
                q = np.quantile(Tv[s], .3); lo = s[Tv[s] <= q]                      # lowest-shadow 30 % within the angle bin
                if len(lo) < 30: continue
                num += len(s) * (R.s68(al[s]) ** 2 - R.s68(al[lo]) ** 2); den += len(s)
            return num / den
        idx = np.arange(len(c)); e0 = est(idx); bs = [est(rng.choice(idx, len(idx))) for _ in range(100)]
        print(f'{ch} {v.upper()}: angle-controlled pillar excess (all vs lowest-30%-T per angle bin) {e0:+.3f} ± {np.std(bs):.3f} deg2; '
              f'mean T by angle bin ' + ' '.join(f'{Tv[ab==b].mean():.3f}' for b in np.unique(ab)))
