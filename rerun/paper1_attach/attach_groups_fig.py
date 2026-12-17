#!/usr/bin/env python3
"""attach_groups_fig.py -- Paper I v5 Appendix A3 'attachment_tmpl': the gas of chamber E in the beam, every gas-fit group,
under the fixed fit of attach_charge.py (bench-measured electronics template, no fitted shaper; the geometric gap 28.6 mm;
no zero-suppression correction borrowed from run71).

Input: results/s13_groups_gap28.6.json (s13_groups.py): one (water, O2) per group from all head-on views, and X and Y
fitted separately where the mount is flat.  Replaces rerun/paper1_spsfigs/attach_fig.py ('attachment', still used by the
paper1_v2 text) for v5.

(a) water, (b) O2 against the time of the run.  Filled squares: all views together.  Where both views exist, X (up
triangle) and Y (down triangle) are drawn too, joined by a thin line: their difference is the honest scale of the
systematic error, larger than the statistical one (16-20 ppm, 0.01-0.03 % water).  Open markers: the fit sits on the
edge of the Magboltz grid.  Gray band in (a): the bench water of the five chambers (rerun/paper1_gas/results/summary.json).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [os.path.join(REPO, 'papers'), os.path.join(REPO, 'rerun', 'paper1_spsfigs')]
import paper_style as ps        # noqa: E402
import attach_fig as AF         # noqa: E402  (time axis, gas labels)


def main():
    import pandas as pd
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ps.use()
    G = json.load(open(os.path.join(HERE, 'results', 's13_groups_gap28.6.json')))
    B = json.load(open(os.path.join(REPO, 'rerun', 'paper1_gas', 'results', 'summary.json')))['golden_water']
    bw = [B[d]['water'] for d in ('det2', 'det3', 'det4', 'det6', 'det7')]
    fig, axs = ps.fig_for('full', height=2.5, ncols=2)
    BAND, BEDGE = '#aab2bf', '#6a7583'
    axs[0].axhspan(min(bw), max(bw), fc=BAND, alpha=0.55, ec=BEDGE, lw=0.8, ls=':', zorder=0)
    rows = []
    for grp, r in G.items():
        gas = 'CO2' if grp.startswith('co2') else 'CF4'; c = ps.GAS[gas]
        h = AF._when(grp); x = AF._xpos(h)
        for key, val, ax in (('water', 'water', axs[0]), ('o2', 'o2', axs[1])):
            xy = r['xy']
            ax.plot(x, xy[val], 's', ms=4.5, color=c, mec=c, mfc='white' if xy['edge'] else c, zorder=4)
            if 'x' in r and 'y' in r:
                ax.plot([x - 0.35, x + 0.35], [r['x'][val], r['y'][val]], '-', color=c, lw=0.7, zorder=3)
                ax.plot(x - 0.35, r['x'][val], '^', ms=3.6, color=c, mfc='white' if r['x']['edge'] else c, zorder=4)
                ax.plot(x + 0.35, r['y'][val], 'v', ms=3.6, color=c, mfc='white' if r['y']['edge'] else c, zorder=4)
        row = dict(group=grp, gas=gas, hours_since_Sat_0000=h, clock=AF._clock(h).replace('\n', ' '),
                   water=r['xy']['water'], o2_ppm=r['xy']['o2'], n_stacks=r['xy']['n_stacks'], edge=r['xy']['edge'])
        for v in 'xy':
            if v in r:
                row.update({f'water_{v}': r[v]['water'], f'o2_ppm_{v}': r[v]['o2'], f'edge_{v}': r[v]['edge']})
        rows.append(row)
    ticks = [14, 17, 20, 46, 49, 52, 55]
    for a in axs:
        a.set_xticks([AF._xpos(t) for t in ticks]); a.set_xticklabels([AF._clock(t) for t in ticks], fontsize=7.5)
        a.set_xlabel('time of the run (2026-08-01 to 08-03)')
        a.set_xlim(AF._xpos(ticks[0]) - 1.2, AF._xpos(ticks[-1]) + 1.2)
        a.text(22.0, 0.015, '//', transform=a.get_xaxis_transform(), ha='center', va='bottom', color=ps.MUTED, fontsize=8,
               backgroundcolor='white', zorder=6)
    axs[0].set_ylabel('H$_2$O fraction (%)'); axs[0].set_ylim(0, 2.8)
    axs[0].text(0.97, 0.705 / 2.8, 'bench, chambers A-E: %.2f-%.2f %%' % (min(bw), max(bw)), transform=axs[0].transAxes,
                ha='right', va='center', fontsize=7.5, color='#2b3340')
    axs[1].axhline(0, color=ps.MUTED, lw=0.8)
    axs[1].set_ylabel('O$_2$ concentration (ppm)'); axs[1].set_ylim(-20, 620)
    hs = [Line2D([], [], marker='s', ls='', color=ps.GAS[g]) for g in ('CO2', 'CF4')]
    hs += [Line2D([], [], marker='^', ls='', color=ps.INK, ms=3.6), Line2D([], [], marker='v', ls='', color=ps.INK, ms=3.6),
           Patch(fc=BAND, alpha=0.55, ec=BEDGE, ls=':', lw=0.8)]
    labs = [AF.GASLABEL[g] for g in ('CO2', 'CF4')] + ['X view', 'Y view', 'bench, for scale']
    ps.legend_above(fig, hs, labs, ncol=5)
    ps.panel_labels(axs)
    out = os.path.join(HERE, 'figures', 'attachment_tmpl')
    ps.save(fig, out, data=pd.DataFrame(rows))
    print('wrote', out + '.pdf')


if __name__ == '__main__':
    main()
