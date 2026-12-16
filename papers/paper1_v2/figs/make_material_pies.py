#!/usr/bin/env python3
"""make_material_pies.py -- Paper I (v5 Section 2): the material of a chamber in two pie charts and one curve.

    .venv/bin/python papers/paper1_v2/figs/make_material_pies.py

Dylan, 2026-12-16: the material section of the paper is cut down to pie charts, with the weight on the material in
front of the drift gas, and the full layer-by-layer stack (make_material_stack.py, Figure and Table of the technical
report) goes to the technical report. Three panels:
  (a) x/X0 of the chamber in front of the drift gas (window, gas gap, cathode), by layer. The air between the target
      and the window is left out: it belongs to a setup, not to the chamber (Dylan, 2026-12-16).
  (b) x/X0 of the whole chamber, window to back foil, by part.
  (c) the rms multiple-scattering angle per projection that the material in front of the drift gas causes, against the
      electron kinetic energy (Highland on the summed x/X0), with the 1 degree benchmark of Section 1.
Numbers come from the same LAYERS list as make_material_stack.py, so the two figures cannot disagree.

Writes out/material_pies.{pdf,png,json}.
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
import make_material_stack as M          # noqa: E402  (LAYERS, colors, extra materials)

# (a) the chamber in front of the drift gas, by layer
FRONT = [('window', 'window (Mylar + Al)', ('window_al', 'window'), M.MYL),
         ('gap5', 'gas gap', ('gap5',), M.GAS),
         ('kapton', 'cathode Kapton', ('kapton',), M.KAP),
         ('cu', r'cathode copper$^\dagger$', ('cu',), M.CU)]
# (b) the whole chamber, by part
WHOLE = [('front', 'in front of drift gas', ('window_al', 'window', 'gap5', 'kapton', 'cu'), '#8fc8e6'),
         ('drift', 'drift gas', ('drift',), '#d7e8f3'),
         ('mesh', 'mesh', ('mesh',), M.STEEL),
         ('boardcu', 'board copper', ('pads', 'ystr', 'xstr', 'l7', 'vias'), M.CU),
         ('boardfr4', 'board dielectric', ('ins', 'd2', 'd3', 'd4', 'd5'), M.FR4),
         ('roh', 'Rohacell', ('roh',), '#e3d3a4'),
         ('back', 'back foil', ('backfoil', 'backfoil_al'), '#5aa9d6'),
         ('other', 'other', ('ampgap', 'esl'), '#cccccc')]
RES_DEG = 1.0          # the benchmark angular resolution of Section 1
TS = (4, 8, 16)


def x_of(keys, xs):
    return sum(xs[k] for k in keys)


def pie(ax, parts, xs, title):
    """A pie with its slices listed, in the order they are drawn (clockwise from the top), in a legend beside it."""
    vals = [x_of(keys, xs) for _, _, keys, _ in parts]
    tot = sum(vals)
    wedges, _ = ax.pie(vals, colors=[c for *_, c in parts], startangle=90, counterclock=False,
                       wedgeprops=dict(edgecolor='white', linewidth=1.0))
    labels = [f'{name}: {100 * v / tot:.0f} %' if v / tot >= 0.005 else f'{name}: < 1 %'
              for (_, name, _, _), v in zip(parts, vals)]
    ax.legend(wedges, labels, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False,
              handlelength=0.9, handleheight=0.9, labelspacing=0.35, borderaxespad=0.2)
    ax.text(0.17, 1.13, f'{title}, $x/X_0$ = {100 * tot:.2f} %', transform=ax.transAxes, fontsize=8,
            ha='left', va='bottom', color=ps.INK)
    ax.set_aspect('equal')
    return tot


def main():
    ps.use()
    xs = {key: mc.x_over_X0(m, t) * fill for key, _, m, t, fill, _, _ in M.LAYERS}
    used = {k for _, _, keys, _ in WHOLE for k in keys}
    missing = set(xs) - used - {'air'}
    assert not missing, f'layers not in a slice: {missing}'

    fig = plt.figure(figsize=(6.1, 3.9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9], width_ratios=[0.8, 1.0, 0.8, 1.0], left=0.03, right=0.99,
                          top=0.90, bottom=0.11, wspace=0.05, hspace=0.62)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 2])
    axc = fig.add_subplot(gs[1, 0:4])
    axc.set_position([0.12, 0.11, 0.84, 0.33])
    x_front = pie(axa, FRONT, xs, 'in front of the drift gas')
    x_whole = pie(axb, WHOLE, xs, 'whole chamber')

    T = np.linspace(2, 20, 200)
    th = np.degrees([mc.highland(x_front, t) for t in T])
    th_air = np.degrees([mc.highland(x_front + xs['air'], t) for t in T])
    axc.plot(T, th, color=ps.MODEL, lw=1.6, label='chamber')
    axc.plot(T, th_air, color=ps.MODEL, lw=1.0, ls='--', label='+ 200 mm of air')
    axc.axhline(RES_DEG, color=ps.ACCENT, lw=0.9, ls=':')
    axc.text(2.2, RES_DEG * 1.06, '1°', color=ps.ACCENT, fontsize=7.5, ha='left', va='bottom')
    axc.set_yscale('log')
    axc.set_ylim(0.4, 10)
    axc.set_yticks([0.5, 1, 2, 5, 10])
    axc.set_yticklabels(['0.5°', '1°', '2°', '5°', '10°'])
    axc.set_xlim(2, 20)
    axc.set_xlabel('electron kinetic energy (MeV)')
    axc.set_ylabel(r'$\theta_0$ per projection')
    axc.legend(loc='upper right', fontsize=7, handlelength=1.8, borderaxespad=0.3)
    axc.set_title('multiple scattering in front of the drift gas', fontsize=8, pad=4)
    for ax, k in zip((axa, axb, axc), 'abc'):
        ax.text(-0.02 if k != 'c' else -0.10, 1.13 if k != 'c' else 1.04, f'({k})', transform=ax.transAxes,
                fontweight='bold', ha='left', va='bottom')
    out = HERE / 'out' / 'material_pies'
    ps.save(fig, out)

    js = dict(front_chamber_pct=round(100 * x_front, 4), whole_chamber_pct=round(100 * x_whole, 4),
              air_200mm_pct=round(100 * xs['air'], 4),
              front_slices_pct={k: round(100 * x_of(keys, xs), 4) for k, _, keys, _ in FRONT},
              whole_slices_pct={k: round(100 * x_of(keys, xs), 4) for k, _, keys, _ in WHOLE},
              theta0_front_deg={f'{t}MeV': round(float(np.degrees(mc.highland(x_front, t))), 3) for t in TS},
              theta0_front_plus_air_deg={f'{t}MeV': round(float(np.degrees(mc.highland(x_front + xs['air'], t))), 3)
                                         for t in TS},
              theta0_whole_deg={f'{t}MeV': round(float(np.degrees(mc.highland(x_whole, t))), 3) for t in TS},
              notes='Highland per projection on the summed x/X0; patterned layers averaged over their pattern; '
                    'dagger = assumed thickness (cathode copper 9 um).')
    out.with_suffix('.json').write_text(json.dumps(js, indent=1))
    print(json.dumps(js, indent=1))


if __name__ == '__main__':
    main()
