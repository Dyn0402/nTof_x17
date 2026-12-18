#!/usr/bin/env python3
"""make_material_scatter.py -- technical report of Paper I (material section): the multiple scattering that the
material in front of the drift gas causes, against the electron kinetic energy, with the cathode copper alone.

    .venv/bin/python papers/paper1_v2/figs/make_material_scatter.py

Dylan, 2026-12-18: this was panel (c) of the material pies of Paper I (make_material_pies.py), which repeated
Figure 2(b) of the paper. It moves to the technical report with a linear angle axis and the copper of the drift cathode
drawn on its own (dashed), since that copper is the part of the front material that could be made thinner.
Curves (Highland per projection on the summed x/X0, same LAYERS as make_material_stack.py):
  chamber in front of the drift gas (solid), the same with the 200 mm of air at n_TOF (dash-dot),
  the cathode copper alone (dashed), and the 1 degree benchmark of Paper I Section 1 (dotted).

Writes out/material_scatter.{pdf,png,json}.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import paper_style as ps                 # noqa: E402
import mcs_common as mc                  # noqa: E402
import make_material_stack as M          # noqa: E402  (LAYERS, colors)

FRONT_KEYS = ('window_al', 'window', 'gap5', 'kapton', 'cu')
RES_DEG = 1.0
TS = (4, 8, 16)


def main():
    ps.use()
    xs = {key: mc.x_over_X0(m, t) * fill for key, _, m, t, fill, _, _ in M.LAYERS}
    x_front = sum(xs[k] for k in FRONT_KEYS)
    x_cu = xs['cu']
    x_nocu = x_front - x_cu
    x_air = xs['air']

    def th(x, T):
        return np.degrees(mc.highland(x, np.asarray(T, float)))

    T = np.linspace(2, 20, 300)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.96, bottom=0.16)
    ax.plot(T, th(x_front + x_air, T), color=ps.MODEL, lw=1.0, ls='-.', label='chamber + 200 mm of air')
    ax.plot(T, th(x_front, T), color=ps.MODEL, lw=1.6, label='chamber')
    ax.plot(T, th(x_cu, T), color=M.CU, lw=1.5, ls='--', label='cathode copper alone')
    ax.axhline(RES_DEG, color=ps.ACCENT, lw=0.9, ls=':')
    ax.text(2.25, RES_DEG + 0.12, '1°', color=ps.ACCENT, fontsize=7.5, ha='left', va='bottom')
    ax.set_xlim(2, 20)
    ax.set_ylim(0, 10.5)
    ax.set_yticks(range(0, 11, 2))
    ax.set_yticklabels([f'{v}°' for v in range(0, 11, 2)])
    ax.set_xlabel('electron kinetic energy (MeV)')
    ax.set_ylabel(r'$\theta_0$ per projection')
    ax.legend(loc='upper right', fontsize=7, handlelength=2.2, borderaxespad=0.3)
    out = HERE / 'out' / 'material_scatter'
    ps.save(fig, out)

    def row(x):
        return {f'{t}MeV': round(float(th(x, t)), 3) for t in TS}
    js = dict(front_chamber_pct=round(100 * x_front, 4), cathode_cu_pct=round(100 * x_cu, 4),
              front_without_cu_pct=round(100 * x_nocu, 4), air_200mm_pct=round(100 * x_air, 4),
              theta0_front_deg=row(x_front), theta0_front_plus_air_deg=row(x_front + x_air),
              theta0_cu_alone_deg=row(x_cu), theta0_front_without_cu_deg=row(x_nocu),
              theta0_front_without_cu_plus_air_deg=row(x_nocu + x_air),
              notes='Highland per projection on the summed x/X0; cathode copper 9 um on one side (Stephan, 2026-12-15).')
    out.with_suffix('.json').write_text(json.dumps(js, indent=1))
    print(json.dumps(js, indent=1))


if __name__ == '__main__':
    main()
