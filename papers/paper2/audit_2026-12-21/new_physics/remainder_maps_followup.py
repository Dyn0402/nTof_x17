"""On the per-mounting map angles (map CV, remainder_maps.load): do the sub-pitch, across-board and pillar
dependences of the clean-event spread found on the bow-block angles survive?"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remainder_phase as R, remainder_maps as M
rng = np.random.default_rng(7)
def row(c, col, var, edges):
    s, e = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        u = c[col][(c[var] >= a) & (c[var] < b)].values; u = u[np.abs(u) <= 5]; s.append(R.s68(u)); e.append(R.boot(R.s68, u, 80))
    s, e = np.array(s), np.array(e); w = 1 / e**2; m = (s * w).sum() / w.sum(); return s, e, (((s - m) / e) ** 2).sum()
for ch in (sys.argv[1:] or ['A', 'B']):
    d = M.load(ch); c = d[d.clean].copy(); c['phx'] = (c.x_p0 / R.P) % 1; c['phy'] = (c.y_p0 / R.P) % 1
    T, R0 = R.T_shadow(ch, c); c['T'] = T; print(f'=== {ch} clean {len(c)} (map CV angles)')
    for arm in ('P', 'M'):
        for v, ph in (('x', 'phx'), ('y', 'phy')):
            cc = c[c[f'tan_ref_{v}'].abs() < .15]; s, e, chi = row(cc, f'{arm}_{v}', ph, np.linspace(0, 1, 7))
            print(f'  [{arm}] {v} vs sub-pitch |tan|<.15: ' + ' '.join(f'{a:.2f}±{b:.2f}' for a, b in zip(s, e)) + f'  chi2/5 {chi:.1f}')
        for v in 'xy':
            s, e, chi = row(c, f'{arm}_{v}', 'x_p0', np.quantile(c.x_p0, np.linspace(0, 1, 6)))
            print(f'  [{arm}] {v} vs x quintiles: ' + ' '.join(f'{a:.2f}±{b:.2f}' for a, b in zip(s, e)) + f'  chi2/4 {chi:.1f}')
            s, e, chi = row(c, f'{arm}_{v}', 'y_p0', np.quantile(c.y_p0, np.linspace(0, 1, 6)))
            print(f'  [{arm}] {v} vs y quintiles: ' + ' '.join(f'{a:.2f}±{b:.2f}' for a, b in zip(s, e)) + f'  chi2/4 {chi:.1f}')
            al = c[f'{arm}_{v}'].values; m = np.abs(al) <= 5; lo = c['T'].values < .03; ex = []
            for _ in range(200):
                i = rng.integers(0, len(c), len(c)); ex.append(R.s68(al[i][m[i]]) ** 2 - R.s68(al[i][m[i] & lo[i]]) ** 2)
            print(f'  [{arm}] {v} pillar excess s68^2(all)-s68^2(T<0.03): {np.mean(ex):+.3f} ± {np.std(ex):.3f} deg2   (T>0.15: {R.s68(al[(c['T'].values>.15)&m]):.2f} vs T<0.03: {R.s68(al[lo&m]):.2f})')
