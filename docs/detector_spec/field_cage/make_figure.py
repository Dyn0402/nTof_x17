#!/usr/bin/env python3
"""make_figure.py -- the field cage: the wall as built (CAD) and the ring potentials against the interior.

Reads out/field_cage_cad.json (field_cage_cad.py) and writes out/field_cage.png + out/field_cage.csv.
Left: a cut through the side wall, depth above the mesh plane against the board, with the copper rings, the
pogo pin to the cathode and the resistor chain as built (Dylan, 2026-12-16). Right: the potential of each ring,
as a fraction of HV_drift, against the potential of a uniform drift field at the same depth, for the chain of three
equal resistors (A, C, D) and for a chain of two (E, if the bottom ring is wired straight to ground).
    .venv/bin/python docs/detector_spec/field_cage/make_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
CAD = json.loads((HERE / 'out' / 'field_cage_cad.json').read_text())
B = CAD['board']
G = CAD['cathode_depth_mm']                     # 30.0: the design gap

plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.titlesize': 10.5})
CU, FR4, INK = '#c8752a', '#a8c49a', '0.25'

rings = [b for b in B['bands'] if b['copper']]
chains = {'three resistors (A, C, D)': [1 / 3, 2 / 3, 1.0], 'two resistors (E, bottom ring to ground)': [0.0, 0.5, 1.0]}

fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.6, 4.4), gridspec_kw=dict(width_ratios=[1, 1.5]))

# ---- left: the wall
a0.add_patch(plt.Rectangle((0, B['bottom_mm']), 1.6, B['height_mm'], color=FR4, lw=0))
for r in rings:
    a0.add_patch(plt.Rectangle((-0.25, r['from_mm']), 0.25, r['to_mm'] - r['from_mm'], color=CU, lw=0))
a0.axhline(0, color=INK, lw=1.4); a0.text(-5.3, 0.5, 'mesh (ground)', fontsize=9, va='bottom')
a0.plot([-6, -0.25], [G, G], color='#d9a400', lw=2.2); a0.text(-5.3, G + 0.5, 'cathode', fontsize=9, va='bottom')
a0.plot([-0.6, -0.6], [G - 2.5, G], color=INK, lw=1.0); a0.text(-0.9, G - 1.6, 'pogo\npin', fontsize=8, ha='right')
# resistor chain, drawn on the outer side of the board
xr = 2.8
def zigzag(z0, z1, x=xr, n=6, w=0.35):
    zs = np.linspace(z0 + 1, z1 - 1, 2 * n + 1)
    xs = x + w * np.array([0] + [(-1) ** k for k in range(2 * n - 1)] + [0])
    a0.plot([x, x], [z0, z0 + 1], color=INK, lw=0.9); a0.plot([x, x], [z1 - 1, z1], color=INK, lw=0.9)
    a0.plot(xs, zs, color=INK, lw=0.9)
mids = [0.5 * (r['from_mm'] + r['to_mm']) for r in rings]
for m in mids:
    a0.plot([1.6, xr], [m, m], color=INK, lw=0.6, ls=':')
zigzag(mids[1], mids[2]); zigzag(mids[0], mids[1]); zigzag(0.6, mids[0])
a0.plot([xr - 0.5, xr + 0.5], [0.6, 0.6], color=INK, lw=1.2)
a0.text(xr + 0.6, 0.5 * (mids[1] + mids[2]), '~1 GΩ', fontsize=8.5, va='center')
a0.text(xr + 0.6, 0.5 * (mids[0] + mids[1]), '~1 GΩ', fontsize=8.5, va='center')
a0.text(xr + 0.6, 0.5 * (0.6 + mids[0]), '~1 GΩ\n(not on E)', fontsize=8.5, va='center')
a0.set_xlim(-6, 6.5); a0.set_ylim(-1.5, 33)
a0.set_xticks([]); a0.spines['bottom'].set_visible(False)
a0.set_ylabel('height above the mesh plane (mm)')
a0.set_title('(a) the side wall, as built', loc='left')

# ---- right: potentials
z = np.linspace(0, G, 200)
a1.plot(z / G, z, color=INK, lw=1.0, label='uniform drift field (interior)')
rows = []
for (lab, pots), col, ls in zip(chains.items(), ['#0072B2', '#D55E00'], ['-', '--']):
    for k, (r, p) in enumerate(zip(rings, pots)):
        a1.plot([p, p], [r['from_mm'], r['to_mm']], color=col, lw=3.0 if ls == '-' else 1.6, ls=ls,
                label=lab if k == 0 else None, solid_capstyle='butt')
        zc = 0.5 * (r['from_mm'] + r['to_mm'])
        rows.append(dict(chain=lab, ring=k + 1, from_mm=r['from_mm'], to_mm=r['to_mm'], potential_frac=p,
                         interior_at_centre=zc / G, offset_frac=p - zc / G))
for r in [b for b in B['bands'] if not b['copper'] and b['to_mm'] <= G]:
    a1.axhspan(r['from_mm'], r['to_mm'], color='0.93', lw=0, zorder=0)
a1.text(0.02, 22.5, 'bare FR4 between the rings\n(no defined potential)', fontsize=8, color='0.4', va='center')
a1.annotate('each ring sits at the potential\nof its upper edge: +1/12 of\n$HV_\\mathrm{drift}$ at its centre',
            xy=(2 / 3, 17.5), xytext=(0.66, 5.5), fontsize=8.5, arrowprops=dict(arrowstyle='->', lw=0.6, color=INK))
a1.set_xlim(-0.03, 1.05); a1.set_ylim(-1.5, 33)
a1.set_xlabel('potential / $HV_\\mathrm{drift}$'); a1.set_yticklabels([])
a1.grid(alpha=0.25, lw=0.5)
a1.legend(loc='upper left', fontsize=8.5, frameon=False)
a1.set_title('(b) ring potentials against the interior', loc='left')

fig.tight_layout()
fig.savefig(HERE / 'out' / 'field_cage.png', dpi=200)
import csv  # noqa: E402
with open(HERE / 'out' / 'field_cage.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
print('->', HERE / 'out' / 'field_cage.png')
