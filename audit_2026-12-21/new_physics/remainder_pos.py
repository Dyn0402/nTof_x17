"""Follow-up of remainder_phase.py: (a) clean-event angle spread against position across the board (is the
registration-phase trend on chamber A just a position trend?), (b) bootstrap errors on the pillar excess
s68^2(all clean) - s68^2(T<0.03)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remainder_phase as R
rng = np.random.default_rng(5)
for ch in (sys.argv[1:] or ['A', 'B']):
    d = R.load(ch); c = d[d.clean].copy(); T, R0 = R.T_shadow(ch, c); c['T'] = T
    print(f'=== {ch} clean {len(c)}')
    for col in ('dx', 'dy'):
        for pos in ('x_p0', 'y_p0'):
            e = np.quantile(c[pos], np.linspace(0, 1, 6)); s = []
            for a, b in zip(e[:-1], e[1:]):
                u = c[col][(c[pos] >= a) & (c[pos] < b)].values; u = u[np.abs(u) <= 5]; s.append(f'{(a+b)/2:5.0f}:{R.s68(u):.2f}±{R.boot(R.s68, u, 60):.2f}')
            print(f'  {col} s68 vs {pos} quintiles  ' + '  '.join(s))
        al = c[col].values; m = np.abs(al) <= 5; lo = (c['T'].values < .03)
        ex = []
        for _ in range(200):
            i = rng.integers(0, len(c), len(c)); a = al[i][m[i]]; l = al[i][m[i] & lo[i]]; ex.append(R.s68(a) ** 2 - R.s68(l) ** 2)
        ex = np.array(ex); print(f'  {col} pillar excess s68^2(all)-s68^2(T<0.03): {ex.mean():+.3f} ± {ex.std():.3f} deg2')
