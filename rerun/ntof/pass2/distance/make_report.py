#!/usr/bin/env python3
"""make_report.py -- report.html for the n_TOF pass-2 track tables at the two chamber distances.

Reads the tables in results/ (gate_step3.py, early_loss.py, compare.py, insitu_gaps.py, wall_joint.py, access_check.py,
spline_map_fit.py heldout) and writes report.html with figures/ next to this file.  Re-run after any of them.

    .venv/bin/python rerun/ntof/pass2/distance/make_report.py
"""
import html
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES, FIGS = HERE / 'results', HERE / 'figures'
sys.path.insert(0, str(HERE.parents[3]))
from sept26_prelim_analysis import figstyle as FS  # noqa: E402

COL = {'234.6': '#6a7583', '239.6': '#8a3f8f', 'pass 1': '#c9ced6'}


def tab(df, fmt=None, cls=''):
    fmt = fmt or {}
    h = ''.join(f'<th>{html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            s = fmt[c](v) if c in fmt else (f'{v:.3g}' if isinstance(v, float) else str(v))
            cells.append(f'<td>{html.escape(s)}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def style():
    plt.rcParams.update({'font.size': 10.5, 'axes.edgecolor': FS.LINE, 'axes.labelcolor': FS.INK, 'xtick.color': FS.MUTED,
                         'ytick.color': FS.MUTED, 'axes.grid': True, 'grid.color': FS.GRID, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False})


def fig_gaps(G):
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    arms = ['A', 'C', 'D']
    x = np.arange(3)
    b = G[G.distance == 'old'].set_index('arm').loc[arms]
    ax.errorbar(x - 0.18, b.bench, b.bench_err, fmt='s', color=FS.INK, label='last bench mounting')
    for k, (d, lab) in enumerate((('old', '234.6'), ('new', '239.6'))):
        g = G[G.distance == d].set_index('arm').loc[arms]
        ax.errorbar(x + 0.05 + 0.15 * k, g.gap, g.gap_err, fmt='o', color=COL[lab], label=f'n_TOF, chambers at {lab} mm')
    ax.set_xticks(x, [f'chamber {a}' for a in arms])
    ax.set_ylabel('drift gap [mm]')
    ax.set_ylim(23.5, 31)
    ax.legend(loc='lower left', fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / 'gaps.png', dpi=150)
    plt.close(fig)


def fig_heldout(H1, H4, H9):
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    lab = []
    for k, (h, name) in enumerate(((H1, 'pass 1'), (H4, '234.6'), (H9, '239.6'))):
        h = h[h.model == 'spline_lines'].set_index(['arm', 'view'])
        idx = [(a, v) for a in 'ACD' for v in 'xy']
        y = [h.loc[i, 'sig_clean'] * 1e3 for i in idx]
        e = [h.loc[i, 'sig_clean_err'] * 1e3 for i in idx]
        ax.errorbar(np.arange(6) + (k - 1) * 0.22, y, e, fmt='o', color=COL[name],
                    label='pass 1 (r3)' if name == 'pass 1' else f'pass 2, {name} mm')
        lab = [f'{a} {v}' for a, v in idx]
    ax.set_xticks(np.arange(6), lab)
    ax.set_ylabel('held-out angle residual σ [mrad]')
    ax.legend(fontsize=9, loc='upper left')
    fig.tight_layout()
    fig.savefig(FIGS / 'heldout.png', dpi=150)
    plt.close(fig)


def main():
    FIGS.mkdir(exist_ok=True)
    style()
    G = pd.DataFrame(json.load(open(RES / 'insitu_gaps.json'))['rows'])
    gate = pd.read_csv(RES / 'gate_step3.csv')
    early = pd.read_csv(RES / 'early_loss.csv')
    beam = pd.read_csv(RES / 'compare_beam.csv')
    same = pd.read_csv(RES / 'compare_same_tracks.csv')
    H1, H4, H9 = (pd.read_csv(RES / f) for f in ('heldout_pass1_r3.csv', 'heldout_same_d234.csv', 'heldout_same_d239.csv'))
    W = pd.DataFrame(json.load(open(RES / 'wall_joint.json'))['rows'])
    acc = {d: pd.DataFrame(json.load(open(RES / f'access_check_{d}.json'))) for d in ('d234', 'd239')}
    fig_gaps(G)
    fig_heldout(H1, pd.read_csv(RES / 'heldout_d234.csv'), pd.read_csv(RES / 'heldout_d239.csv'))

    # ---- pass 2 against pass 1
    g = gate.groupby(['cls', 'arm'])[['new', 'old']].sum().reset_index()
    g['change'] = g.new / g.old - 1
    g = g[g.arm != 'B'].pivot(index='arm', columns='cls', values='change').reset_index()
    g = g[['arm', 'late', 'untimed', 'early']].rename(columns={'arm': 'chamber', 'late': 'after 20 ms', 'untimed': 'no flash time (beam off)', 'early': 'before 20 ms'})
    late = gate[(gate.cls == 'late') & (gate.arm != 'B')]
    n_low = int((late.new < late.old).sum())
    pct = {c: (lambda v: f'{100 * v:+.1f} %') for c in g.columns if c != 'chamber'}

    e = early[early.ms.isin(['0-3', '3-6', '6-10'])].groupby(['arm', 'sample']).agg(n=('n', 'sum'), qx=('qx', 'median'), f15=('f15', 'mean'), f15s=('f15_shuffled', 'mean')).reset_index()
    e = e.rename(columns={'arm': 'chamber', 'sample': 'tracks', 'n': 'number', 'qx': 'median x charge', 'f15': 'point at the capsule', 'f15s': 'same, shuffled'})
    epct = {'point at the capsule': lambda v: f'{100 * v:.0f} %', 'same, shuffled': lambda v: f'{100 * v:.0f} %', 'median x charge': lambda v: f'{v:.0f}', 'number': lambda v: f'{v:,.0f}'}

    hp = H1[H1.model == 'spline_lines'].merge(pd.read_csv(RES / 'heldout_d234.csv'), on=['arm', 'view', 'model'], suffixes=('_1', '_2'))
    hp = pd.DataFrame({'chamber, view': hp.arm + ' ' + hp.view, 'cosmic lines, pass 1': hp.n_clean_1, 'cosmic lines, pass 2': hp.n_clean_2,
                       'σ pass 1 [mrad]': hp.sig_clean_1 * 1e3, 'σ pass 2 [mrad]': hp.sig_clean_2 * 1e3, 'error [mrad]': hp.sig_clean_err_2 * 1e3})
    f2 = {c: (lambda v: f'{v:.2f}') for c in hp.columns if 'σ' in c or 'error' in c}

    # ---- the two distances
    b = beam[beam['map'] == 'view'].pivot(index='arm', columns='distance', values=['f15', 'w68_mm', 'x_cross']).reset_index()
    b.columns = ['chamber'] + [f'{a} {d}' for a, d in b.columns[1:]]
    b = b.rename(columns={'f15 234.6': 'f15, 234.6', 'f15 239.6': 'f15, 239.6', 'w68_mm 234.6': 'w68 [mm], 234.6', 'w68_mm 239.6': 'w68 [mm], 239.6',
                          'x_cross 234.6': 'crossing [mm], 234.6', 'x_cross 239.6': 'crossing [mm], 239.6'})
    bfmt = {c: (lambda v: f'{100 * v:.1f} %') if c.startswith('f15') else (lambda v: f'{v:.2f}') for c in b.columns if c != 'chamber'}
    s = same.assign(**{'chamber, view': same.arm + ' ' + same.view})[['chamber, view', 'n', 'ratio', 'rms']]
    s = s.rename(columns={'n': 'same tracks', 'ratio': 'tan(239.6) / tan(234.6)', 'rms': 'rms of the rest'})
    sfmt = {'tan(239.6) / tan(234.6)': lambda v: f'{v:.4f}', 'rms of the rest': lambda v: f'{v * 1e3:.2f} mrad', 'same tracks': lambda v: f'{v:,}'}
    hs = H4.merge(H9, on=['arm', 'view', 'model'], suffixes=('_4', '_9'))
    hs = hs[hs.model == 'spline_lines']
    ratio = s.set_index('chamber, view')['tan(239.6) / tan(234.6)']
    hs = pd.DataFrame({'chamber, view': hs.arm + ' ' + hs.view, 'σ at 234.6 [mrad]': hs.sig_clean_4 * 1e3, 'σ at 239.6 [mrad]': hs.sig_clean_9 * 1e3,
                       'error [mrad]': np.hypot(hs.sig_clean_err_4, hs.sig_clean_err_9) * 1e3})
    hs['239.6 in 234.6 units [mrad]'] = hs['σ at 239.6 [mrad]'] / hs['chamber, view'].map(ratio)
    hs['difference [%]'] = 100 * (hs['239.6 in 234.6 units [mrad]'] / hs['σ at 234.6 [mrad]'] - 1)
    lo, hi = hs[hs['chamber, view'].str[0].isin(['A', 'C'])]['difference [%]'].agg(['min', 'max'])
    hfmt = {c: (lambda v: f'{v:.2f}') for c in hs.columns if c != 'chamber, view'}
    hfmt['difference [%]'] = lambda v: f'{v:+.1f}'

    gt = G.assign(**{'chamber': G.arm, 'chambers at [mm]': G.distance.map({'old': '234.6', 'new': '239.6'})})
    gt = gt[['chamber', 'chambers at [mm]', 'kappa_x', 'kappa_y', 'gap', 'gap_err', 'bench', 'diff', 'diff_err']]
    gt = gt.rename(columns={'kappa_x': 'κ x', 'kappa_y': 'κ y', 'gap': 'gap at n_TOF [mm]', 'gap_err': 'error', 'bench': 'last bench mounting [mm]', 'diff': 'n_TOF − bench [mm]', 'diff_err': 'error '})
    gfmt = {c: (lambda v: f'{v:.3f}') for c in ('κ x', 'κ y')}
    gfmt.update({c: (lambda v: f'{v:.2f}') for c in gt.columns if c not in ('chamber', 'chambers at [mm]', 'κ x', 'κ y')})
    dgap = (G[G.distance == 'new'].set_index('arm').gap - G[G.distance == 'old'].set_index('arm').gap).mean()

    wt = W[['arm', 'sel', 'n', 'z', 'z_err']].rename(columns={'arm': 'chamber', 'sel': 'selection', 'n': 'tracks', 'z': 'strip plane [mm]', 'z_err': 'error [mm]'})
    wfmt = {'strip plane [mm]': lambda v: f'{v:.1f}', 'error [mm]': lambda v: f'{v:.1f}'}

    a = pd.concat([v.assign(distance=k) for k, v in acc.items()])
    a = a[(a['sample'] == 'map') & a.pair.str.startswith('before')]
    a = a.assign(**{'chamber, view': a.arm + ' ' + a.view, 'distance': a.distance.map({'d234': '234.6', 'd239': '239.6'})})[['chamber, view', 'distance', 'cells', 'offset', 'rms', 'p']]
    a = a.rename(columns={'offset': 'common offset [mrad]', 'rms': 'cell rms [mrad]', 'p': 'p-value'})
    afmt = {'common offset [mrad]': lambda v: f'{1e3 * v:+.1f}', 'cell rms [mrad]': lambda v: f'{1e3 * v:.1f}', 'p-value': lambda v: f'{v:.2f}'}
    pmin = a['p-value'].min()

    css = """body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1b2430;line-height:1.5}
table{border-collapse:collapse;margin:0.6rem 0 1.2rem;font-size:0.9rem}th,td{padding:0.25rem 0.6rem;border-bottom:1px solid #e6e9ee;text-align:right}
th{color:#6a7583;font-weight:600}td:first-child,th:first-child{text-align:left}.verdict{background:#f4eef5;border-left:4px solid #8a3f8f;padding:0.8rem 1rem}
figure{margin:1rem 0}figcaption{color:#6a7583;font-size:0.9rem}code{font-size:0.85rem}h2{margin-top:2rem}"""
    out = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>n_TOF pass 2: track tables at two chamber distances</title><style>{css}</style></head><body>
<h1>n_TOF pass 2: the track tables at two chamber distances</h1>
<p>2026-12-20. Generated by <code>rerun/ntof/pass2/distance/make_report.py</code> from the tables in <code>results/</code>.</p>
<div class="verdict">
<p><b>The pass-2 track tables are built and pass every gate.</b> All 543 sub-runs were reconstructed. After 20 ms, no run has fewer good
tracks in A, C or D than in pass 1. The angle maps are as good as in pass 1, with about 12 % more cosmic lines in A and C.</p>
<p><b>The track data cannot tell the two chamber distances apart.</b> The angle scale κ is fitted on the A–C cosmic lines. These lines are
built from positions, so κ follows the assumed distance. As a result, pointing at the capsule, the angle maps and the held-out cosmic-line
widths agree at both distances to about 1 %, which is within the errors. The drift gaps lean towards 239.6 mm, but only weakly.</p>
<p><b>Recommendation: build the analysis on the 239.6 / 239.1 mm set.</b> The choice rests on the survey and the CAD, as before. The simulation
already uses this distance (ledger, 2026-12-17). Nothing in the data argues against it.</p>
</div>

<h2>1. What was built</h2>
<p>Stage 3 combines the stage-2 candidates of the four chambers into tracks. Pass 2 takes A, C and D from the pass-2 reconstruction (code
6561d588 for A and C, 9aef4870 for D) and B from pass 1. The chamber distance enters through one constant, <code>W_STRIP</code>, the
distance from the window face to the strip plane. A value of 30.1 mm puts A and C at 234.6 mm from the beam axis (the old frame).
A value of 35.1 mm puts them at 239.6 mm (survey plus CAD). The angle scale κ was refitted for each distance, and stage 3 refuses a κ fitted
at another distance.</p>
<ul><li><b>239.6 mm:</b> all 543 sub-runs, then the full map and quality chain (<code>$WORK_DATA/ntof_pass2/d239/final</code>).</li>
<li><b>234.6 mm:</b> the 250 cosmic sub-runs and four beam runs (86, 100, 145, 156), 301 sub-runs in all (<code>$WORK_DATA/ntof_pass2/d234/final</code>).
Two complete sets do not fit safely on the disk, and the cosmic lines and these four runs are all the comparison needs.</li></ul>
<p>The quality flags are the decided ones: the r28 low-charge rule and the chamber-B noisy box. The box cut removes 12 % of B's late tracks,
and only up to run 132, as intended.</p>

<h2>2. Pass 2 against pass 1</h2>
<p>The table below gives the change in the number of gated tracks, summed over all 543 sub-runs (unmapped v(t) views, the same |tan| &lt; 0.5 gate).</p>
{tab(g, pct)}
<p>After 20 ms, {n_low} of {len(late)} run and chamber pairs have fewer tracks than in pass 1. The y guard passes in all 291 beam sub-runs where it applies, and one
more sub-run has too few tracks for it. It is not applied to the 251 cosmic sub-runs.</p>
<p>Chamber A loses 38 % of its tracks before 20 ms, and chamber C 14 %. We checked what these tracks were on nine beam sub-runs (runs 100, 145
and 156). The table below compares the tracks that only pass 1 found with those both passes found, between 0 and 10 ms. The column
"point at the capsule" is the fraction that passes within 15 mm of the beam axis. The column "same, shuffled" is the same fraction after
shuffling the angles among the tracks, which is what unrelated tracks give.</p>
{tab(e, epct)}
<p>The tracks lost by pass 2 carry about a quarter of the normal charge. They point at the capsule no more often than shuffled tracks do.
They are therefore fakes from the flash recovery, which the pass-2 ringing correction removes. The tracks that only pass 2 finds after 10 ms
have normal charge and point at the capsule, so they are real.</p>
<p>The angle map is fitted on half of the cosmic lines and tested on the other half. The table below gives the width of the residual against
the A–C line (or the B–D line for D) after the map, for pass 1 and for pass 2 at 234.6 mm.</p>
{tab(hp, f2)}
<figure><img src="figures/heldout.png" width="620"><figcaption>Held-out angle residual after the spline map, for pass 1 and for pass 2 at both
distances. Each chain uses its own cosmic lines. Pass 2 is as good as pass 1 in every chamber and view. The widths at 239.6 mm are
in that set's own angle units, which are 2.1 % shallower, so they look narrower without being better (section 3).</figcaption></figure>

<h2>3. The two distances</h2>
<p>Moving a chamber outward by 5 mm changes every position on it. It also changes the true angle of every A–C cosmic line, since the line is
built from the two positions. κ is fitted on these lines, so it changes by 2.1 %. The reconstructed angles therefore become 2.1 % shallower,
and the positions and the angles still point at the same source. The table below shows this on the same beam tracks.</p>
{tab(s, sfmt)}
<p>The angles at 239.6 mm are 2.0–2.1 % shallower in every chamber. Apart from this common factor, they differ by less than 1 mrad in A and C.
D differs by more (10 mrad in x), because its map is refitted on the B–D lines and on its own pointing.</p>
<p>The pointing at the capsule is the same at both distances. The table below gives it for the four beam runs. The fraction f15 is the share of
late tracks that pass within 15 mm of the source, w68 is the half-width that contains 68 % of them, and the crossing is the band crossing in x.</p>
{tab(b, bfmt)}
<p>The held-out widths do not separate the two distances either. The table below uses exactly the same cosmic lines and the same pointing runs
for both. At 239.6 mm every width is about 1 % narrower. However, an angle residual measured in tangent units shrinks with the angle scale,
which is 2.1 % shallower there. The column "239.6 in 234.6 units" removes this factor.</p>
{tab(hs, hfmt)}
<p>After this correction the widths at 234.6 mm are narrower by {lo:.1f} to {hi:.1f} % in A and C, and by more in D, whose errors are larger. Each
difference is about one standard deviation, and all chambers use the same cosmic lines, so the differences are not independent. This is
therefore no real preference for 234.6 mm. A 1 % change in a resolution would also be far too small to locate the chambers to 5 mm.</p>

<h2>4. The drift gaps</h2>
<p><b>Superseded on 2026-12-23.</b> The n_TOF gaps in this section used a correction with the wrong sign and are too small. The corrected gaps are A 27.7, C 29.1 and D 26.7 mm, so A and C agree with the bench within about 1 mm and only D is clearly smaller. See <a href="../gaps/report.html">gaps/report.html</a>.</p>
<p>The drift gap at n_TOF follows from κ, the bundle's kw, the gap used by the v(t) table, the head-on column duration and the v(t) box fit
(<code>insitu_gaps.py</code>). Only κ depends on the distance. The table below compares the gap with the last mounting on the cosmic bench.</p>
{tab(gt, gfmt)}
<figure><img src="figures/gaps.png" width="560"><figcaption>Drift gap of chambers A, C and D on the last bench mounting (black) and at n_TOF for
the two chamber distances. All three chambers are smaller at n_TOF. The new distance moves each gap up by about {dgap:.2f} mm.</figcaption></figure>
<p>All three chambers come out smaller at n_TOF than on the bench: A and C by about 2 mm, D by about 4 mm. Moving the chambers by 5 mm changes
each gap by only {dgap:.2f} mm. Therefore no plausible distance explains the difference, and the gaps say little about the distance. They lean
towards 239.6 mm in all three chambers, by about 0.7 standard deviations each. This is weak, since the three share most of their systematics.</p>
<p>The gaps also test the assumption that each chamber kept its drift volume from the bench. The order A &lt; C is the same as on the bench.
Chamber B's 31.4 mm gap fits none of A, C or D, so there is no sign that B's drift volume moved to another position. Chamber A is mounted vertically at n_TOF.
On the bench its cathode sagged by about 1.5 mm at 150 mm from the centre, and at n_TOF about three quarters of that sag is gone along y. That
makes A's gap somewhat smaller at n_TOF, in the observed direction, by roughly 0.4–0.9 mm (an estimate). D's 4 mm is not explained.</p>

<h2>5. The SiPM wall as a ruler</h2>
<p>Capsule tracks that hit the SiPM wall behind a chamber give the distance from the wall's segment boundaries. The table below gives the
fitted strip plane of A and C, with the boundary positions left free.</p>
{tab(wt, wfmt)}
<p>The result moves by about 8 mm with the selection, and the wall's own depth adds about 3.5 mm. The wall therefore cannot decide 5 mm.</p>

<h2>6. Chamber A and C across the 27 July access</h2>
<p>We compared the cosmic-line residual after the map in 16 cells of 100 mm, before the access (run 82 and earlier) and after it (runs 83–120).
A common offset between the two periods is allowed. The p-value tests whether the cells agree after that offset.</p>
{tab(a, afmt)}
<p>The smallest p-value is {pmin:.2f}. One map therefore serves both periods, at both distances. The period before the access has only about
670 lines, so a local change below about 4 mrad would not show.</p>

<h2>What the result does not rule out</h2>
<ul>
<li>The chamber distance is not measured by the tracks. Both 234.6 and 239.6 mm are consistent with every track test here. The choice rests on
the survey (window face) and the CAD (5 mm of gas from the window to the cathode).</li>
<li>The drift gaps at n_TOF are 2–4 mm smaller than on the bench, and we do not know why. The head-on column duration depends on the gain, and
the drift window is 1.2 µs, so the duration may be cut short. We have no independent gap for the n_TOF mounting.</li>
<li>We cannot exclude that the drift volumes of A, C and D were swapped among themselves. The drift-time maps of the three chambers are too similar
to tell them apart. Only B's drift volume is excluded from the other positions.</li>
<li>D's angle scale has no κ of its own. D is calibrated through the B–D lines and its own pointing, and the B–D sample is small (about 2,800 lines).</li>
<li>The early-track check used nine beam sub-runs, not all of them.</li>
</ul>

<h2>Files</h2>
<ul><li>Scripts: <code>rerun/ntof/pass2/build_stage3.sh</code>, <code>run_chain.sh</code>, <code>gate_step3.py</code>, <code>early_loss.py</code>,
<code>access_check.py</code>, <code>distance/*.py</code>.</li>
<li>κ fits: <code>$WORK_DATA/ntof_pass2/kappa/d234</code> and <code>d239</code>.</li>
<li>Track tables (not on EOS yet): <code>$WORK_DATA/ntof_pass2/d239/final</code> (543), <code>$WORK_DATA/ntof_pass2/d234/final</code> (301).</li></ul>
</body></html>"""
    (HERE / 'report.html').write_text(out)
    print('wrote', HERE / 'report.html')


if __name__ == '__main__':
    main()
