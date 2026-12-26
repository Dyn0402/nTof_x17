#!/usr/bin/env python3
"""make_footprint_calc.py -> out/footprint_calc.pdf (technical report, app:footprint), from the calculation of
papers/paper2/hits_daq/coupling/imaging_kernel.py (results/coupling_imaging_kernel.json, 2026-12-16).  PNG=<path> also writes a preview."""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import erf
plt.rcParams.update({'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.titlesize': 9, 'pdf.fonttype': 42})
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(H, '..', '..'))
K = json.load(open(os.path.join(R, 'paper2/hits_daq/results/coupling_imaging_kernel.json')))['kernels']
g = lambda u, k: K[f'greens_comb_w2_p780_u{u:+d}_rho4M.npz']['views']['x'][f'x|{k}|smear0']
P = .78; x = np.linspace(-.5, .5, 401)


def near(s):
    F = lambda k: .5 * (erf((k + .5 - np.abs(x)) * P / (2**.5 * s)) - erf((k - .5 - np.abs(x)) * P / (2**.5 * s)))
    return F(1) / F(0)


fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
a.fill_between(x * 780, near(.26), near(.34), color='0.85', label='Gaussian, 0.26 to 0.34 mm')
for u, k, c, ls, lab in ((390, 'ions_feff02|funnel0', '#1f5fa8', '-', 'as designed, charge stays in the gap'),
                         (390, 'ions_feff02|funnel1', '#c4622d', '--', 'as designed, charge moves to the strip'),
                         (0, 'ions_feff02|funnel0', '0.2', ':', 'strips centered on the columns')):
    r = g(u, k); a.plot(np.array(r['phase']) * 780, r['near_peak'], ls, color=c, label=lab)
a.set(xlabel='landing position from the column center (µm)', ylabel='nearer neighbor / column', xlim=(-390, 390), ylim=(0, 1.55), title='(a)')
a.legend(fontsize=7, loc='upper center', frameon=False)
us = [0, 100, 200, 300, 390]
for k, c, m, lab in (('ions', '#c4622d', 'o', '91 % of the signal from the ions'), ('ions_feff02', '#1f5fa8', 's', '20 %'), ('no_ions', '0.3', '^', 'none')):
    b.plot(us, [g(u, k + '|funnel0')['fit_gauss']['sigma'] for u in us], '-', marker=m, ms=4, color=c, label=lab)
b.axhspan(.17, .35, color='0.9', zorder=0); b.text(8, .335, 'measured, five chambers', fontsize=7, va='top', color='0.3')
b.set(xlabel='offset of the strips from the column centers (µm)', ylabel='equivalent Gaussian width (mm)', ylim=(0, .4), title='(b)')
b.legend(fontsize=7, loc='lower right', frameon=False)
fig.savefig(os.path.join(H, 'out', 'footprint_calc.pdf'))
if os.environ.get('PNG'):
    fig.savefig(os.environ['PNG'], dpi=130)
