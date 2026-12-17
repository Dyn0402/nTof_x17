#!/usr/bin/env python3
"""make_material_stack.py -- Paper I v2, Section 3: the chamber as a stack of layers, drawn three ways.

    .venv/bin/python papers/paper1_v2/figs/make_material_stack.py

Replaces Tables 1 and 2 of the v2 draft (Stephan's suggestion, 2026-11-25). One row per layer at the center of the
active area, in the order a lepton from the target meets them. Three aligned panels:
  (a) the physical thickness of the layer (log scale);
  (b) its radiation length fraction x/X0, averaged over the pattern for patterned layers (pads, strips, mesh);
  (c) the rms multiple-scattering angle it causes alone (Highland, per projection), for electrons of 4, 8, 16 MeV.
Summary rows give the totals in front of the drift volume and including the drift gas (Highland on the summed x/X0).

Writes out/material_stack.{pdf,png,json} and out/material_stack_table.tex (the full numbers for the appendix).

Sources (docs/detector_spec/CONSTRUCTION_DOSSIER.md has each one):
  window, gas gap, cathode, drift gap: docs/detector_spec/spec.py and mcs_common (drift gap 28.2 mm measured on A)
  mesh: Asada MS-400/19 (400 mesh, 63.5 um pitch, 19 um wire, 45 um opening), calendered to 23 um (Dylan,
        2026-12-14; catalogue: 42 um as woven, 23 +- 1 um with the middle calender). Stainless steel; the grade is not on the
        catalogue page, and X0 is that of AISI 316 (Stephan, 2026-11-24; Dylan 2026-12-16: grade not known). Calendering removes no steel, so the areal mass is that of
        two 19 um wires per 63.5 um pitch: 2 * pi/4 * 19^2 / 63.5 = 8.93 um of solid steel.
  resistive strips: 486 um wide on a 780 um pitch (microscope photos of the June boards, 2026-12-15; Dylan agreed
        2026-12-16); 10 um thick (Stephan, 2026-12-15); paste as C/H/O 1.4 g/cm3.
  readout board: the production stack-up of board 3498-A (Bertrand Mehl, CERN MPT, 2026-12-14;
        docs/detector_spec/stackup_3498A): 25 um UBE Upisel + 28 um prepreg, pads 30 um, 100 um prepreg, Y strips 17 um,
        100 um core, X strips 17 um, 100 um prepreg, via lands 30 um, 28 um prepreg + 25 um UBE Upisel. 500 um in the active area, where the
        L3 top copper is absent (530 um with it). Copper coverages from the Gerbers (spec.py): pads 0.760, Y 0.458,
        X 0.457, L7 lands 0.53.
  pad vias (row added 2026-12-14, bores removed 2026-12-17): every one of the 512 x 512 pads has a plated via from L4
        to L7, drilled 0.25 mm (Gerber DFS3498A_pla2-5, "Plated,4,7,PTH": 262144 flashes, one per 0.78 mm cell). The
        vias are NOT filled (Dylan, 2026-12-17). The plating thickness t is not given by Bertrand; we assume t = 20 um
        (the L4 and L7 foils are plated from 9 to about 30 um in the same step), hence the dagger. The plating sits
        inside the drilled hole: a copper annulus from r_o = d/2 = 125 um to r_i = r_o - t = 105 um, and an empty bore
        of radius r_i. Averaged over one pad cell of p x p:
            barrel fill f_b = pi (r_o^2 - r_i^2) / p^2 = pi (125^2 - 105^2) / 780^2 = 0.0238
            bore fill   f_h = pi r_i^2 / p^2         = pi 105^2 / 780^2         = 0.0569
        The barrel row is the copper annulus in the three 100 um dielectrics (L = 300 um): 7.1 um of copper, 0.050 % X0.
        The bore takes material away where the Gerber counted it. The Gerber flashes of the pads, the Y and X strip dots
        and the L7 lands cover the drilled hole, so f_h is taken off their coverage (pads 0.760 -> 0.703, Y 0.458 ->
        0.401, X 0.457 -> 0.400, L7 0.53 -> 0.473): 5.4 um of copper, -0.037 % X0. The barrel and the bore together
        replace f_b + f_h = 0.081 of the three glass-epoxy dielectrics (-0.012 % X0). The net change from the vias is
        therefore about zero (-0.000 % X0 at t = 20 um; -0.015 and +0.014 % at 15 and 25 um). Until 2026-12-17 this
        script counted the barrel over 334 um (through the strip copper too) and removed no bore: +0.055 % X0. The
        Geant4 header does the same since MX17_Geant dcb8e88.
  Glass-epoxy radiation length: 'fr4' below is X0 = 33.0 g/cm2 at 1.70 g/cm3, i.e. 19.4 cm (the value commonly
        quoted for G10 in detector material budgets). The Geant4 material FR4 of MX17_Geant (DetectorConstruction.cc:
        1.85 g/cm3, Si 0.2805, O 0.4195, C 0.2750, H 0.0250 by mass) has 31.3 g/cm2, i.e. 16.9 cm. Bertrand gave no
        composition for EM-370 (glass-epoxy laminate) or EM-528 (a thin, resin-rich prepreg, so lighter and with a
        longer X0 than a standard laminate). 19.4 cm is kept; 16.9 cm would raise the glass-epoxy rows by 15 %, i.e.
        the material behind the drift gas by about 0.03 % X0. The two 25 um polyimide films are counted as glass-epoxy
        (polyimide X0 = 28.6 cm), which overstates them by about 0.008 % X0.
  Rohacell 5 mm (grade assumed 51). Window and back foil: 60 um Mylar with 0.2 um Al on the side away from the
        chamber (Stephan, 2026-12-15). The Al plate has an aperture: nothing behind the active area.
Assumed values are flagged (dagger) in the figure and the table.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import paper_style as ps        # noqa: E402
import mcs_common as mc         # noqa: E402

# extra materials (PDG): X0 [g/cm2], density [g/cm3]
mc.MAT.setdefault('steel', dict(X0=13.84, rho=8.00, label='stainless steel'))
mc.MAT.setdefault('fr4', dict(X0=33.0, rho=1.70, label='glass-epoxy (G10)'))
mc.MAT.setdefault('rohacell', dict(X0=40.0, rho=0.052, label='Rohacell'))
mc.MAT.setdefault('paste', dict(X0=40.0, rho=1.40, label='resistive paste (C/H/O)'))
mc.MAT.setdefault('Al', dict(X0=24.01, rho=2.699, label='aluminum'))

# colors as in the chamber figure (make_chamber_stack.py)
CU, KAP, FR4, GAS, ROH, MYL, ESL, AIR, STEEL, ALU = ('#b87333', '#f0d28a', '#cfdccd', '#d7e8f3', '#efe4c6',
                                                    '#8fc8e6', '#444444', '#eeeeee', '#7d8590', '#b9bec4')
COL = dict(air=AIR, mylar=MYL, gas=GAS, kapton=KAP, Cu=CU, steel=STEEL, paste=ESL, fr4=FR4, rohacell=ROH, Al=ALU)
# Window and back foil: 60 um Mylar aluminized on one side with 0.2 um of Al, the Al facing away from the chamber on
# both (Stephan, 2026-12-15 meeting). So the Al is the first layer of the window and the last of the back foil.
T_AL = 0.0002

# (key, label, material, thickness mm, areal fill, assumed?, group)
#   group: 'front' = in front of the drift volume, 'drift' = the drift gas, 'back' = behind the measured segment
G = mc.G_DRIFT
# pad via barrels (docstring): drill, assumed plating, pad pitch, barrel length between the L4 and L7 copper [mm]
# the barrel copper sits in the three 100 um dielectrics; the empty bore is taken off every layer the via crosses
VIA_D, VIA_T, VIA_P, VIA_L = 0.250, 0.020, 0.780, 0.100 + 0.100 + 0.100


def via_fills(t=VIA_T, d=VIA_D, p=VIA_P):
    """(barrel, bore) area fractions of one pad cell for a plating t [mm]."""
    return np.pi * ((d / 2) ** 2 - (d / 2 - t) ** 2) / p ** 2, np.pi * (d / 2 - t) ** 2 / p ** 2


VIA_FILL, VIA_HOLE = via_fills()


def via_net(t):
    """Net x/X0 of the open vias for a plating t [mm]: barrel copper in the dielectrics, minus the bore in the four
    copper layers, minus the glass-epoxy the barrel and the bore replace."""
    fb, fh = via_fills(t)
    return (fb * mc.x_over_X0('Cu', VIA_L) - fh * mc.x_over_X0('Cu', 0.030 + 0.017 + 0.017 + 0.030)
            - (fb + fh) * mc.x_over_X0('fr4', VIA_L))
DIEL_FILL = 1 - VIA_FILL - VIA_HOLE      # glass-epoxy left in the three dielectrics the vias cross
LAYERS = [
    ('air', 'air, target to window', 'air', mc.D_WIN, 1, False, 'front'),
    ('window_al', 'entrance window, aluminum', 'Al', T_AL, 1, False, 'front'),
    ('window', 'entrance window, Mylar', 'mylar', mc.T_WIN, 1, False, 'front'),
    ('gap5', 'gas gap', 'gas', mc.T_GAP5, 1, False, 'front'),
    ('kapton', 'drift cathode, Kapton', 'kapton', mc.T_KAP, 1, False, 'front'),
    ('cu', 'drift cathode, copper', 'Cu', mc.T_CU, 1, False, 'front'),   # 9 um, one side: Stephan, 2026-12-15
    ('drift', f'drift gas ({G:.1f} mm measured)', 'gas', G, 1, False, 'drift'),
    ('mesh', 'mesh, steel (calendered)', 'steel', 0.023, 2 * np.pi / 4 * 19.0 ** 2 / 63.5 / 23.0, False, 'back'),
    ('ampgap', 'amplification gap', 'gas', 0.150, 1, False, 'back'),
    ('esl', 'resistive strips', 'paste', 0.010, 486 / 780, False, 'back'),   # 486 on 780 um (microscope), 10 um (Stephan)
    ('ins', 'insulator, polyimide + prepreg', 'fr4', 0.053, 1, False, 'back'),
    ('pads', 'pads, copper', 'Cu', 0.030, 0.760 - VIA_HOLE, False, 'back'),   # minus the via bores
    ('d2', 'prepreg', 'fr4', 0.100, DIEL_FILL, False, 'back'),
    ('ystr', 'Y strips, copper', 'Cu', 0.017, 0.458 - VIA_HOLE, False, 'back'),
    ('d3', 'core', 'fr4', 0.100, DIEL_FILL, False, 'back'),     # EM-370 core, not prepreg (production stack-up)
    ('xstr', 'X strips, copper', 'Cu', 0.017, 0.457 - VIA_HOLE, False, 'back'),
    ('d4', 'prepreg', 'fr4', 0.100, DIEL_FILL, False, 'back'),
    ('l7', 'via lands, copper', 'Cu', 0.030, 0.53 - VIA_HOLE, False, 'back'),
    ('vias', 'via barrels, copper (L4 to L7)', 'Cu', VIA_L, VIA_FILL, True, 'back'),   # plating 20 um assumed; in d2-d4
    ('d5', 'prepreg + polyimide', 'fr4', 0.053, 1, False, 'back'),
    ('roh', 'Rohacell', 'rohacell', 5.0, 1, True, 'back'),
    ('backfoil', 'back foil, Mylar', 'mylar', 0.060, 1, False, 'back'),
    ('backfoil_al', 'back foil, aluminum', 'Al', T_AL, 1, False, 'back'),
]
TS = (4, 8, 16)
TMARK = {4: ('o', '#9ecae1'), 8: ('o', '#2171b5'), 16: ('o', '#08306b')}


def th(x, T):
    return float(np.degrees(mc.highland(x, T)))


def fmt_t(mm):
    if mm >= 1:
        return f'{mm:g} mm'
    return f'{mm * 1000:.3g} µm'


def main():
    ps.use()
    rows = []
    for key, lab, m, t, fill, asm, grp in LAYERS:
        x = mc.x_over_X0(m, t) * fill
        rows.append(dict(key=key, label=lab, material=m, thickness_mm=t, fill=round(fill, 4), assumed=asm, group=grp,
                         X0_cm=round(mc.X0_cm(m), 3), x_over_X0_pct=100 * x,
                         theta0_deg={T: th(x, T) for T in TS}))
    xs_front = sum(r['x_over_X0_pct'] for r in rows if r['group'] == 'front') / 100
    x_drift = sum(r['x_over_X0_pct'] for r in rows if r['group'] == 'drift') / 100
    xs_back = sum(r['x_over_X0_pct'] for r in rows if r['group'] == 'back') / 100
    xs_front_nocu = xs_front - [r for r in rows if r['key'] == 'cu'][0]['x_over_X0_pct'] / 100
    board = sum(r['thickness_mm'] for r in rows if r['key'] in ('ins', 'pads', 'd2', 'ystr', 'd3', 'xstr', 'd4',
                                                                 'l7', 'd5'))
    tot = {'front': xs_front, 'front_noCu': xs_front_nocu, 'with_drift': xs_front + x_drift, 'behind': xs_back}

    # ------------------------------------------------------------------ figure
    n = len(rows)
    ysum = [n + 0.9, n + 1.9]                     # two summary rows under the layers
    fig = plt.figure(figsize=(6.1, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], left=0.335, right=0.985, top=0.915, bottom=0.075, wspace=0.12)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ylim = (ysum[-1] + 0.7, -0.7)

    def ybar(ax, i, v, col, x0, hatch=None, alpha=1.0):
        ax.add_patch(Rectangle((x0, i - 0.36), v - x0, 0.72, fc=col, ec='#555555', lw=0.4, alpha=alpha, hatch=hatch,
                               zorder=3))

    # (a) thickness
    ax = axs[0]
    for i, r in enumerate(rows):
        ybar(ax, i, r['thickness_mm'], COL[r['material']], 1e-4)
        ax.text(r['thickness_mm'] * 1.25, i, fmt_t(r['thickness_mm']), va='center', ha='left', fontsize=7,
                color=ps.INK, zorder=4)
    ax.set_xscale('log')
    ax.set_xlim(1e-4, 2e4)
    ax.set_xticks([1e-3, 1, 1e3])
    ax.set_xticklabels(['1 µm', '1 mm', '1 m'])
    ax.set_xlabel('thickness')
    # (b) x/X0
    ax = axs[1]
    for i, r in enumerate(rows):
        ybar(ax, i, r['x_over_X0_pct'], COL[r['material']], 1e-5)
    for y, (lab, x) in zip(ysum, (('front', xs_front), ('with_drift', xs_front + x_drift))):
        ybar(ax, y, 100 * x, '#bbbbbb', 1e-5)
        ax.text(100 * x * 1.2, y, f'{100 * x:.2f} %', va='center', ha='left', fontsize=7, color=ps.INK, zorder=4)
    ax.set_xscale('log')
    ax.set_xlim(1e-4, 3)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_xticklabels(['$10^{-4}$', '', '0.01', '', '1'])
    ax.set_xlabel('$x/X_0$ (%)')
    # (c) theta0
    ax = axs[2]
    for i, r in enumerate(rows):
        t = [r['theta0_deg'][T] for T in TS]
        ax.plot([t[0], t[-1]], [i, i], color='#bbbbbb', lw=1.0, zorder=2)
        for T, v in zip(TS, t):
            ax.plot(v, i, TMARK[T][0], color=TMARK[T][1], ms=4.2, mec='white', mew=0.4, zorder=4)
    for y, x in zip(ysum, (xs_front, xs_front + x_drift)):
        t = [th(x, T) for T in TS]
        ax.plot([t[0], t[-1]], [y, y], color='#bbbbbb', lw=1.0, zorder=2)
        for T, v in zip(TS, t):
            ax.plot(v, y, TMARK[T][0], color=TMARK[T][1], ms=4.2, mec='white', mew=0.4, zorder=4)
    ax.axvline(1.0, color=ps.ACCENT, lw=0.9, ls=':', zorder=1)
    ax.text(1.06, -0.55, '1°', color=ps.ACCENT, fontsize=7.5, va='top', ha='left')
    ax.set_xscale('log')
    ax.set_xlim(0.02, 12)
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(['0.1°', '1°', '10°'])
    ax.set_xlabel(r'$\theta_0$ per projection')
    for T in TS:
        ax.plot([], [], TMARK[T][0], color=TMARK[T][1], ms=4.2, mec='white', mew=0.4, label=f'{T} MeV')
    ax.legend(loc='lower right', bbox_to_anchor=(1.02, 1.055), ncol=3, fontsize=7, handletextpad=0.1,
              columnspacing=0.6, borderaxespad=0.1)

    # shared row labels, group bands and separators
    i_drift = [i for i, r in enumerate(rows) if r['group'] == 'drift'][0]
    for k, ax in enumerate(axs):
        ax.set_ylim(*ylim)
        ax.set_yticks([])
        ax.grid(axis='y', visible=False)
        ax.axhspan(i_drift - 0.5, i_drift + 0.5, color='#e8f1f8', zorder=0)
        ax.axhline(i_drift + 0.5, color='#555555', lw=0.7, zorder=1)
        ax.axhline(n - 0.5 + 0.2, color='#555555', lw=0.4, zorder=1)
        ax.spines['left'].set_visible(k == 0)
        ax.tick_params(axis='x', labelsize=7.5)
        ax.text(0.0, 1.012, f'({"abc"[k]})', transform=ax.transAxes, fontweight='bold', ha='left', va='bottom')
    ax0 = axs[0]
    for i, r in enumerate(rows):
        lab = r['label'] + (r'$^\dagger$' if r['assumed'] else '')
        ax0.text(-0.03, i, lab, transform=ax0.get_yaxis_transform(), ha='right', va='center', fontsize=7.5,
                 color=ps.INK)
    for y, lab in zip(ysum, ('total in front of the drift gas', 'total including the drift gas')):
        ax0.text(-0.03, y, lab, transform=ax0.get_yaxis_transform(), ha='right', va='center', fontsize=7.5,
                 color=ps.INK, style='italic')
    # bracket for the readout board, inside panel (a) where the bars are short
    i0 = [i for i, r in enumerate(rows) if r['key'] == 'ins'][0]
    i1 = [i for i, r in enumerate(rows) if r['key'] == 'd5'][0]
    ax0.plot([2e3, 2e3], [i0 - 0.35, i1 + 0.35], color='#555555', lw=0.6, zorder=4)
    ax0.text(2.6e3, (i0 + i1) / 2, 'readout board', rotation=90, ha='left', va='center', fontsize=7, color='#555555')
    out = HERE / 'out' / 'material_stack'
    ps.save(fig, out)

    # ------------------------------------------------------------------ numbers
    js = dict(rows=[{**r, 'theta0_deg': {f'{T}MeV': round(v, 3) for T, v in r['theta0_deg'].items()},
                     'x_over_X0_pct': round(r['x_over_X0_pct'], 5)} for r in rows],
              totals_x_over_X0_pct={k: round(100 * v, 4) for k, v in tot.items()},
              totals_theta0_deg={k: {f'{T}MeV': round(th(v, T), 3) for T in TS} for k, v in tot.items()},
              readout_board_um=round(board * 1000, 1),
              mesh_equivalent_steel_um=round(2 * np.pi / 4 * 19.0 ** 2 / 63.5, 2),
              via_barrels=dict(drill_mm=VIA_D, plating_um_assumed=VIA_T * 1000, pitch_mm=VIA_P, filled=False,
                               barrel_length_um=round(VIA_L * 1000, 1), barrel_fill=round(VIA_FILL, 5),
                               bore_fill=round(VIA_HOLE, 5),
                               barrel_copper_um=round(VIA_FILL * VIA_L * 1000, 2),
                               bore_copper_removed_um=round(VIA_HOLE * (0.030 + 0.017 + 0.017 + 0.030) * 1000, 2),
                               net_x_over_X0_pct_plating_15_20_25um={f'{t:g}': round(100 * via_net(t / 1000), 4)
                                                                     for t in (15, 20, 25)}),
              behind_without_vias_pct=round(100 * (xs_back - via_net(VIA_T)), 4),
              notes='Highland per projection with momentum; patterned layers averaged over their pattern; '
                    'dagger = assumed; drift gas Ar/iC4H10 95/5 at 1 atm.')
    (out.with_suffix('.json')).write_text(json.dumps(js, indent=1))

    mats = dict(air='air', mylar='Mylar', gas='Ar/iC$_4$H$_{10}$ 95/5', kapton='Kapton', Cu='copper', Al='aluminum',
                steel='stainless steel', paste='resistive paste', fr4='glass-epoxy', rohacell='Rohacell')

    def tt(mm):
        return f'{mm:g}\\,mm' if mm >= 1 else f'{mm * 1000:.3g}\\,\\textmu m'
    L = ['\\begin{tabular}{llrrrrrr}', '\\hline',
         ' & & & & & \\multicolumn{3}{c}{$\\theta_0$ (\\textdegree), $e^\\pm$ of} \\\\',
         'layer & material & thickness & fill & $x/X_0$ (\\%) & 4\\,MeV & 8\\,MeV & 16\\,MeV \\\\', '\\hline']
    for r in rows:
        lab = r['label'] + ('$^\\dagger$' if r['assumed'] else '')
        fill = '' if r['fill'] == 1 else (f"{r['fill']:.2f}" if r['fill'] >= 0.1 else f"{r['fill']:.3f}")
        L.append(f"{lab} & {mats[r['material']]} & {tt(r['thickness_mm'])} & {fill} & {r['x_over_X0_pct']:.4f} & "
                 + ' & '.join(f"{r['theta0_deg'][T]:.2f}" for T in TS) + ' \\\\')
        if r['key'] == 'drift':
            L.append('\\hline')
    L.append('\\hline')
    for k, lab in (('front', 'in front of the drift gas'), ('front_noCu', '\\quad without the cathode copper'),
                   ('with_drift', 'including the drift gas'), ('behind', 'behind the drift gas')):
        L.append(f"{lab} & & & & {100 * tot[k]:.4f} & " + ' & '.join(f"{th(tot[k], T):.2f}" for T in TS) + ' \\\\')
    L += ['\\hline', '\\end{tabular}',
          '% Generated by papers/paper1_v2/figs/make_material_stack.py. Fill: fraction of the area covered by the '
          'pattern (copper coverage from the Gerbers, minus the empty bores of the open pad vias; mesh: areal mass of the '
          'weave over its 23 um thickness; via barrels: copper annulus of a 0.25 mm drill with 20 um of plating, '
          'assumed, per 0.78 mm pad cell, over the 300 um of the three dielectrics, which lose the barrel and the bore).']
    (HERE / 'out' / 'material_stack_table.tex').write_text('\n'.join(L) + '\n')
    print(json.dumps(js['totals_x_over_X0_pct']), json.dumps(js['totals_theta0_deg']), js['readout_board_um'])


if __name__ == '__main__':
    main()
