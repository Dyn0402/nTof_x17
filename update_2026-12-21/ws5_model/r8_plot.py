#!/usr/bin/env python3
"""r8_plot.py -- figure of R8: neighbour profile a(d)/a(0) of the run71 raw700 head-on planes, data against the model
fitted to the same planes (r8_kernel_overlay.py output).  -> figures/r8_overlay.png

    r8_plot.py [$WORK_DATA/paper2_update/ws5/r8_raw700.json]
"""
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws5', 'r8_raw700.json')
S = json.load(open(src))['summary']
d = list(range(-3, 4))
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
for ax, v in zip(axs, 'xy'):
    ax.plot(d, S[v]['p1']['data']['prof'], 'o', color='#1f2328', ms=6, label='data (800 planes)', zorder=3)
    ax.plot(d, S[v]['p1']['model_noisy']['prof'], 's-', color='#2a78d6', ms=4, lw=1.2,
            label='model, $\\sigma_0$ 0.30, $D_p$ 0.005, with noise')
    ax.plot(d, S[v]['p1']['model_clean']['prof'], 's--', color='#2a78d6', ms=3, lw=0.9, mfc='white', label='same, noise-free')
    ax.plot(d, S[v]['p1Dp20']['model_noisy']['prof'], '^-', color='#eb6834', ms=4, lw=1.0,
            label='model, $D_p$ 0.020 (bench), with noise')
    ax.set_yscale('log'); ax.set_ylim(5e-3, 1.5); ax.set_xlabel('strip offset from the lead strip')
    s = S[v]['p1']
    ax.set_title(f'{v.upper()} view: second/first {s["data"]["r2_over_r1"]:.2f} (data), '
                 f'{s["model_noisy"]["r2_over_r1"]:.2f} (model)', fontsize=9)
    ax.grid(alpha=0.3)
axs[0].set_ylabel('peak amplitude / lead (kernel_job estimator)')
axs[0].legend(fontsize=7, loc='lower center')
fig.suptitle('Chamber E, SPS run 71, RAW, 243 V/cm, tracks at normal incidence', fontsize=9.5)
fig.tight_layout()
os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
fig.savefig(os.path.join(HERE, 'figures', 'r8_overlay.png'), dpi=130)
print('wrote', os.path.join(HERE, 'figures', 'r8_overlay.png'))
