#!/usr/bin/env python3
"""make_report.py -- report.html on the drift gaps at n_TOF against the bench, from results/*.csv.  results/library_test.csv (the Geant4 test of
two gap sets, library_test.py) is added when it exists."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[3]))
from sept26_prelim_analysis import figstyle as FS  # noqa: E402

rd = lambda n: pd.read_csv(HERE / f'results/{n}.csv')
B, L, H, BH = rd('gap_bench'), rd('gap_lines'), rd('gap_halves'), rd('gap_bench_halves')
PUB = {'A': 28.40, 'C': 29.44, 'D': 29.38}; OLD = {'A': 26.64, 'C': 27.67, 'D': 25.75}      # bench v x T (gaps_all); insitu_gaps.py at 239.6 mm
CB, CN, CO = '#1f7a8c', '#c0562b', '#9aa3ad'
BETA = 0.87                                                                                  # dln v / dln E, det3 drift scan (fa_gas_v_tilt)


def wm(g, col='gap', err='gap_err'):
    w = 1 / g[err]**2; m = (g[col] * w).sum() / w.sum(); return m, max((w.sum())**-.5, g[col].std() / np.sqrt(len(g)) if len(g) > 1 else 0)


def main():
    (HERE / 'figures').mkdir(exist_ok=True); S = {}
    for a in 'ACD':
        S[a] = dict(bench=wm(B[B.arm == a], 'dur', 'dur_err'), ntof=(L[L.arm == a].dur.mean(), np.ptp(L[L.arm == a].dur) / 2))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, a in enumerate('ACD'):
        y = 2 - i; b, n = B[B.arm == a], L[L.arm == a]
        ax.plot(PUB[a], y + .3, 'D', color=CB, mfc='w', label='bench, published' if not i else None)
        ax.errorbar(b.dur, [y + .12] * len(b), xerr=b.dur_err, fmt='o', color=CB, alpha=.75, label='bench, same method as n_TOF' if not i else None)
        ax.errorbar(n.dur, [y - .1] * len(n), xerr=n.dur_err, fmt='o', color=CN, label='n_TOF, new' if not i else None)
        ax.plot(OLD[a], y - .3, 's', color=CO, label='n_TOF, earlier (wrong correction)' if not i else None)
    ax.set_yticks([2, 1, 0], ['A', 'C', 'D']); ax.set_ylim(-.6, 2.6); ax.set_xlabel('drift gap (mm)'); ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.24), ncol=2); fig.tight_layout(); fig.savefig(HERE / 'figures/gaps.png', dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.3), sharey=True); long = {'A': 'long_run_resist_490V_drift_1000V', 'C': 'long_run', 'D': 'long_run'}
    for ax, a in zip(axs, 'ACD'):
        for t, c, lab, dx in ((BH[(BH.arm == a) & (BH.row == long[a])], CB, 'bench', -.06), (H[H.arm == a], CN, 'n_TOF', .06)):
            for v, m in (('x', 'o'), ('y', '^')):
                g = t[t.view == v]; ax.errorbar([0 + dx if s == 'x<0' else 1 + dx for s in g.side], g.gap, yerr=g.gap_err, fmt=m + '-', color=c, label=f'{lab}, {v.upper()} view')
        ax.set_xticks([0, 1], ['x < 0', 'x > 0']); ax.set_xlim(-.4, 1.4); ax.set_title(a, fontsize=11); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('drift gap (mm)'); axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(HERE / 'figures/halves.png', dpi=150); plt.close(fig)

    f = lambda t: f'{t[0]:.1f} ± {t[1]:.1f}'; d = {a: S[a]['ntof'][0] - S[a]['bench'][0] for a in S}
    rows = ''.join(f"<tr><td>{a}</td><td>{PUB[a]:.1f}</td><td>{f(S[a]['bench'])}</td><td>{f(S[a]['ntof'])}</td><td>{d[a]:+.1f}</td><td>{OLD[a]:.1f}</td></tr>" for a in 'ACD')
    hr = ''
    for v in 'xy':
        g = H[(H.arm == 'D') & (H.view == v)].set_index('side'); tr = g['T']['x>0'] / g['T']['x<0']
        hr += f"<tr><td>{v.upper()}</td><td>{g['T']['x<0']:.0f} / {g['T']['x>0']:.0f}</td><td>{g.gap['x<0']:.1f} / {g.gap['x>0']:.1f}</td><td>{g.gap['x>0'] / g.gap['x<0']:.2f}</td><td>{tr**(1 / (1 + BETA)):.2f}</td></tr>"
    W = ''.join(f'<tr><td>{r.arm}, {r.view.upper()}</td><td>{r.dur:.1f}</td><td>{r.width:.1f} ± {r.width_err:.1f}</td></tr>' for r in L.itertuples())
    lt = HERE / 'results/library_test.csv'; test = ''
    if lt.exists():
        t = pd.read_csv(lt); test = ('<h2>What the choice changes in the simulation</h2><p>We simulated 10<sup>8</sup> neutrons with each of two gap sets, the published bench gaps '
            '(A 28.4, C 29.4, D 29.4 mm) and the earlier n_TOF gaps (A 26.6, C 27.7, D 25.8 mm). The table gives the ratio of the earlier n_TOF set to the bench set.</p><table><tr><th>quantity</th><th>chamber</th><th>bench gaps</th><th>earlier n_TOF gaps</th><th>ratio</th></tr>'
            + ''.join(f'<tr><td>{r.quantity}</td><td>{r.arm}</td><td>{r.bench:.4g}</td><td>{r.insitu:.4g}</td><td>{r.ratio:.3f} ± {r.ratio_err:.3f}</td></tr>' for r in t.itertuples()) + '</table>')
    css = """body{font-family:system-ui,sans-serif;max-width:56rem;margin:2rem auto;padding:0 1rem;color:#1b2430;line-height:1.5}table{border-collapse:collapse;margin:.6rem 0 1.2rem;font-size:.9rem}
th,td{padding:.25rem .6rem;border-bottom:1px solid #e6e9ee;text-align:right}td:first-child,th:first-child{text-align:left}.verdict{background:#eef5f6;border-left:4px solid #1f7a8c;padding:.8rem 1rem}figcaption{color:#6a7583;font-size:.9rem}img{max-width:100%}"""
    (HERE / 'report.html').write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Drift gaps at n_TOF</title><style>{css}</style></head><body>
<h1>Drift gaps at n_TOF against the bench</h1><p>Generated by <code>rerun/ntof/pass2/gaps/make_report.py</code> from <code>results/</code>.</p>
<div class="verdict"><p><b>No, not all measurements point to a smaller drift gap.</b> Chamber C agrees with its bench gap. Chamber A is {-d['A']:.1f} mm smaller, which is
close to our systematic uncertainty. Chamber D is {-d['D']:.1f} mm smaller, and this difference is real in the data.</p>
<p><b>The earlier n_TOF values were too small because one correction had the wrong sign.</b> They should not be used.</p>
<p><b>Proposed gaps for the new library:</b> A 28.0, B 31.4, C 28.6 and D 26.1 mm. For B we have no n_TOF measurement, so we keep the bench value.</p></div>
<h2>The comparison</h2>
<p>We measure the gap as the drift velocity times the duration of the charge column. The velocity comes from the track angle: the speed at which the charge moves
across the strips, divided by the true slope of the track. At n_TOF the true slope comes from cosmic muons that cross two opposite chambers. On the bench it comes
from the reference telescope. We then ran the same code, with the same selection, on both data sets.</p>
<table><tr><th>chamber</th><th>bench, published (mm)</th><th>bench, same method (mm)</th><th>n_TOF, new (mm)</th><th>n_TOF − bench, same method</th><th>n_TOF, earlier (mm)</th></tr>{rows}</table>
<p>The n_TOF error is half the difference between the X and Y views. The bench error is statistical, or the scatter between runs where that is larger. Neither includes the systematic uncertainty, which we estimate at 0.5 to 1 mm.</p>
<figure><img src="figures/gaps.png" alt="Drift gap by chamber and method"><figcaption>Drift gap of A, C and D. Each filled circle is one view of one run (bench) or one view of all runs (n_TOF).</figcaption></figure>
<h2>What was wrong in the earlier n_TOF values</h2>
<p>The column duration comes from a fit of a box shape to the summed charge. The earlier analysis assumed that this fit reads 2.9 % too long. We tested it on simulated muons with
a known gap, placed on real n_TOF noise. The fit reads 2 to 4 % too short. The correction was therefore applied in the wrong direction. This accounts for most of the difference in A and C.</p>
<h2>Chamber A</h2><p>A small decrease is expected in A. On the bench the chamber was horizontal and its cathode sagged away from the mesh. At n_TOF the chamber is vertical and most of this sag is gone.
The study of the chamber distance (<code>rerun/ntof/pass2/distance/report.html</code>) estimated that this makes the gap 0.4 to 0.9 mm smaller. We measure {-d['A']:.1f} mm.</p>
<h2>Chamber D</h2>
<p>In the long bench run, D has the same gap in its two halves, 30.0 mm. At n_TOF, D is shorter in both halves, and the x &gt; 0 half is 2 to 3 mm shorter than the x &lt; 0 half. A and C also have a slope of
about 1 mm at n_TOF. In A the same slope is present on the bench.</p>
<figure><img src="figures/halves.png" alt="Drift gap in the two halves of each chamber"><figcaption>Drift gap in the two halves of each chamber along x. The bench points are the long run of each chamber. The X view of D has no bench point at x &gt; 0, because that
readout card was badly seated on the bench.</figcaption></figure>
<p>A different gas in the two halves would change the velocity and the duration in opposite directions and leave their product unchanged. The product changes, so a gas difference alone does not explain D.
A shorter gap at the same voltage also raises the field. The duration should then fall faster than the gap. We can therefore predict the ratio of the two gaps from the durations alone, without the muon lines, if the gas is uniform.
The prediction agrees with the measured ratio.</p>
<table><tr><th>D, view</th><th>duration, x&lt;0 / x&gt;0 (ns)</th><th>gap, x&lt;0 / x&gt;0 (mm)</th><th>gap ratio measured</th><th>gap ratio from duration alone</th></tr>{hr}</table>
<p><b>We have not identified the cause.</b> The cathode foil may sit closer to the mesh in D, or the field may be distorted so that part of the gas is not collected. The data cannot separate these two cases. Both give the same effective
depth, which is the depth that the simulation needs.</p>
<h2>A second method, which we do not use</h2>
<p>The gap can also be found from the width of the clusters as a function of angle, without any timing. This method gives smaller gaps in all three chambers. However, its result moves by up to 3 mm when we change the charge scale of the simulation between 0.7 and 1.4,
and the duration method moves by less than 0.5 mm in most cases (at worst 1.2 mm, in D). We therefore do not count the width as independent evidence for a smaller gap.</p>
<table><tr><th>n_TOF</th><th>duration (mm)</th><th>width (mm)</th></tr>{W}</table>{test}
<h2>What this does not settle</h2><ul>
<li>All n_TOF gaps use the distance between opposite chambers. An error of 2.4 mm on that distance moves every gap by about 1 %.</li>
<li>Chamber D has only {int(L[(L.arm == 'D') & (L.view == 'x')].n.iloc[0])} and {int(L[(L.arm == 'D') & (L.view == 'y')].n.iloc[0])} muon lines, and they depend on the positions in chamber B. The shorter duration at x &gt; 0 does not depend on these lines.</li>
<li>The bench sample of C is small, and its runs scatter by about 1 mm.</li>
<li>We have no n_TOF measurement of the gap of chamber B, because its column timing was not extracted.</li>
<li>The simulation has one flat gap per chamber. It does not carry the slope of D.</li></ul></body></html>""")
    print({a: {k: np.round(v, 2) for k, v in S[a].items()} for a in S}, {a: round(v, 2) for a, v in d.items()}); print(hr)


if __name__ == '__main__':
    main()
