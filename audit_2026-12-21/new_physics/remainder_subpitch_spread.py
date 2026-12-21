"""Spread (s68) of the clean-event angle residual against the sub-pitch track position, near-normal tracks only
(the column then stays within ~1-2 strips, where pinning of the charge to the resistive strips would act most).
chi2 of the s68 values against their mean, using bootstrap errors; variance spread = var of s68^2 across bins."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remainder_phase as R
for ch in (sys.argv[1:] or ['A', 'B']):
    d = R.load(ch); c = d[d.clean]
    for v, ph, tcut in (('x', 'phx', .05), ('x', 'psi', .05), ('y', 'phy', .05), ('x', 'phx', .15), ('y', 'phy', .15)):
        cc = c[c[f'tan_ref_{v}'].abs() < tcut]; e = np.linspace(0, 1, 7); s, eb = [], []
        for a, b in zip(e[:-1], e[1:]):
            u = cc['d' + v][(cc[ph] >= a) & (cc[ph] < b)].values; u = u[np.abs(u) <= 5]; s.append(R.s68(u)); eb.append(R.boot(R.s68, u, 100))
        s, eb = np.array(s), np.array(eb); w = 1 / eb**2; m = (s * w).sum() / w.sum(); chi = (((s - m) / eb) ** 2).sum()
        print(f'{ch} {v} vs {ph} |tan_ref|<{tcut}: n {len(cc)} s68 ' + ' '.join(f'{a:.2f}±{b:.2f}' for a, b in zip(s, eb)) + f'  chi2/5 {chi:.1f}  max-min of s68^2 {np.ptp(s**2):.2f} deg2')
