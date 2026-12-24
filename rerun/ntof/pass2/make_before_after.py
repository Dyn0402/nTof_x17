#!/usr/bin/env python3
"""make_before_after.py -- before_after.html: the n_TOF downstream on pass 1 and on pass 2 (audit plan step 5 gate).

Reads distance/results/before_after.csv (before_after.py) and writes before_after.html next to this file.
    .venv/bin/python rerun/ntof/pass2/make_before_after.py
"""
import html
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T = pd.read_csv(HERE / 'distance/results/before_after.csv')

#: the explanation of every quantity that moves by more than its error (or by more than 5 % where there is no error)
WHY = {
    'capsule imaging (band crossing, per run)|C X median [mm]': 'C positions from the pass-2 reconstruction; 0.12 mm, below the 0.3 mm A–C half difference',
    'capsule pose, data side|A late x crossing [mm]': '0.05 mm; new track population (+5 % tracks)',
    'capsule pose, data side|A mid x crossing [mm]': '0.07 mm; as above',
    'capsule pose, data side|C late x crossing [mm]': '0.20 mm; C has 10 % more tracks and new positions (pass-2 reconstruction). Same direction as the per-run imaging',
    'capsule pose, data side|C mid x crossing [mm]': '0.18 mm; as above',
    'same-chamber pairs|A all ToF pairs': 'early fake tracks removed in A (A loses 38 % of its tracks before 20 ms, early_loss.py); pairs grow with the square of the fakes',
    'same-chamber pairs|A >= 12 ms vertex excess, summed over angle bins': 'no excess in either pass; the same small deficit as the ratio. The 144 → 82 pairs shown here until 12-23 were an artefact of the mixed-pair null (pair_excess/report.html)',
    'scintillator stack|A lambda': 'the 5 mm chamber move (+5 %, w30 → pass 2): λ is the slope the wall edges want, and the chamber-to-wall lever shrinks. λ moves towards 1',
    'scintillator stack|C lambda': 'as A',
    'scintillator stack|D lambda': 'as A',
    'scintillator stack|A lambda_v': 'as A',
    'scintillator stack|C lambda_v': 'as A',
    'scintillator stack|D plastic offset [mm]': 'free offset of D\'s plastic, 1.3 mm; follows the new track population',
    'tracks in time (capsule_tof)|A 4-5 ms tracks per ms': 'fewer early fakes in A (r28 removes low-charge tracks before 8 ms; pass 1 used q600)',
    'tracks in time (capsule_tof)|A 4-5 ms pointing excess': 'as above: the remaining early tracks point at the capsule more often',
    'tracks in time (capsule_tof)|C 4-5 ms pointing excess': 'as above',
    'pair-vertex image|A-D z (D) band excess': 'D has no z focus in either pass (band excess 1–2 %)',
    'pair-vertex image|C-D z (D) band excess': 'as above',
    'pair-vertex image|perpendicular z (D) band excess': 'as above',
    'capsule pose, data side|A late y crossing [mm]': '0.04 mm (1.3 error); negligible',
    'capsule pose, data side|A mid y crossing [mm]': '0.11 mm (1.5 error); negligible',
    'capsule pose, data side|C late y crossing [mm]': '0.06 mm (1.4 errors); negligible',
    'capsule pose, data side|C mid y crossing [mm]': '0.10 mm (1.1 error); negligible',
    'same-chamber pairs|A >= 12 ms ratio (all)': 'within its error (0.90 ± 0.06 → 0.85 ± 0.05)',
    'same-chamber pairs|A >= 12 ms excess_sigma (all)': 'the same ratio in units of its error; the larger sample makes the same deficit more significant',
    'same-chamber pairs|C >= 12 ms excess_sigma (all)': 'as above (ratio 1.05 → 1.09, ± 0.08)',
    'same-chamber pairs|C >= 12 ms vertex excess, summed over angle bins': 'no excess in either pass, within 1.1 errors',
    'scintillator stack|C alpha': 'a free nuisance parameter of the edge fit, 0.01',
    'scintillator stack|C plastic offset [mm]': 'free offset of C\'s plastic, 0.7 mm',
    'pair-vertex image|A-D x (A) band excess': 'more A-D pairs on target (pairs +13 %)',
    'single-track resolution (run_149 A-C lines)|A x |tan| 0-0.04 sigma [mrad]': 'pass-2 reconstruction: near-normal tracks improve on the same map, and 73 % more near-normal lines pass',
    'single-track resolution (run_149 A-C lines)|C x |tan| 0-0.04 sigma [mrad]': 'as A',
    'single-track resolution (run_149 A-C lines)|A y |tan| 0-0.04 sigma [mrad]': 'as A x',
    'single-track resolution (run_149 A-C lines)|C y |tan| 0-0.04 sigma [mrad]': 'as A x',
}


def fmt(v):
    if pd.isna(v):
        return '–'
    a = abs(v)
    return f'{v:,.0f}' if a >= 1000 else f'{v:.4g}'


def main():
    t = T.copy()
    t = t[~t.quantity.str.contains('s_err')]
    moved = (t.n_err > 1) | (t.err.isna() & (t.rel.abs() > 0.05))
    t['moved'] = moved
    t['why'] = [WHY.get(f'{s}|{q}', '') for s, q in zip(t.study, t.quantity)]
    unexplained = t[t.moved & (t.why == '') & ~t.quantity.str.contains('tracks|pairs|lines|n_', regex=True)]
    rows = []
    for study, g in t.groupby('study', sort=False):
        rows.append(f'<tr class="h"><td colspan="7">{html.escape(study)}</td></tr>')
        for _, r in g.iterrows():
            cls = ' class="m"' if r.moved else ''
            rows.append(f'<tr{cls}><td>{html.escape(r.quantity)}</td><td>{fmt(r.base)}</td><td>{fmt(r.w30)}</td><td>{fmt(r.pass2)}</td>'
                        f'<td>{fmt(r.err)}</td><td>{"–" if pd.isna(r.rel) else f"{100 * r.rel:+.1f} %"}</td><td>{html.escape(r.why)}</td></tr>')
    ntr = t[t.quantity.str.endswith('tracks') & t.study.str.startswith('capsule pose')]
    gain = (ntr.pass2 / ntr.base - 1)
    css = """body{font-family:system-ui,sans-serif;max-width:72rem;margin:2rem auto;padding:0 1rem;color:#1b2430;line-height:1.5}
table{border-collapse:collapse;font-size:0.85rem}td,th{padding:0.2rem 0.5rem;border-bottom:1px solid #e6e9ee;text-align:right;vertical-align:top}
td:first-child,td:last-child,th:first-child,th:last-child{text-align:left}td:last-child{max-width:28rem}tr.h td{font-weight:600;padding-top:0.8rem;border-bottom:2px solid #c9ced6}
tr.m td{background:#fbf3e9}.verdict{background:#f4eef5;border-left:4px solid #8a3f8f;padding:0.8rem 1rem}code{font-size:0.85rem}"""
    out = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>n_TOF downstream: pass 1 against pass 2</title><style>{css}</style></head><body>
<h1>n_TOF downstream analysis: pass 1 against pass 2</h1>
<p>2026-12-21. Generated by <code>rerun/ntof/pass2/make_before_after.py</code> from <code>distance/results/before_after.csv</code> (<code>before_after.py</code>).</p>
<div class="verdict">
<p><b>The downstream analysis now reads pass 2, with the chambers at 239.6 / 239.1 mm.</b> Every study ran (the two Geant4 digitisation steps wait for Paper I).</p>
<p><b>Almost nothing moves beyond the larger samples.</b> Pass 2 has {100 * gain.min():.0f}–{100 * gain.max():.0f} % more tracks in the capsule-pose windows, and the
pair and coincidence counts grow with them. Near-normal tracks are better resolved: on the same angle map their width falls by 14–31 % in x. The capsule position moves by 0.2 mm or less. The focus scale, the pointing excess after 8 ms and the wall
match of every chamber stay the same within about 1 %.</p>
<p><b>The chamber distance itself changes one number:</b> the scintillator-stack slope λ, by about 5 %, towards 1. Everything else is the same with the
234.6 mm geometry (column "w30").</p>
<p><b>The one open number is closed (2026-12-23).</b> Chamber A's correlated same-chamber excess (144 pairs in pass 1, 82 in pass 2) was an artefact
of its background, and so was chamber C's (196 and 210). With the background made of tracks after 12 ms only, neither chamber has an excess in either
pass. See <a href="pair_excess/report.html">pair_excess/report.html</a>.</p>
</div>
<h2>How the comparison is made</h2>
<p>All three columns come from the same code (<code>rerun/ntof/PASS1_DOWNSTREAM.sh</code>, 2026-12-21), so a code fix made after the original pass-1 run
(21 November) does not show up as a change.</p>
<ul>
<li><b>pass 1</b>: pass-1 stage 3 with the r3 spline map, the censored-window cut and the quality flags q600 (the pass-1 form of the low-charge rule)
and B box, chambers at 234.6 mm (<code>BASELINE_PASS1.sh</code>, <code>$WORK_DATA/ntof_pass1/ana_base</code>).</li>
<li><b>w30</b>: the pass-2 tables read with the 234.6 mm geometry. This run was a mistake (the distance was not set), but it shows which numbers depend on
the distance alone. The repo-written focus and resolution tables of this run were overwritten, so those rows are empty.</li>
<li><b>pass 2</b>: the pass-2 tables (built at 239.6 mm) with the r3 map refitted on pass 2 and the flags r28 and B box (<code>DOWNSTREAM.sh</code>,
<code>$WORK_DATA/ntof_pass2/ana</code>).</li>
</ul>
<p>Highlighted rows move by more than their error, or by more than 5 % where the study gives no error. The last column says why. Counts of tracks and
pairs grow with the sample and are not explained one by one.</p>
<table><thead><tr><th>quantity</th><th>pass 1</th><th>w30</th><th>pass 2</th><th>error</th><th>change</th><th>why</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>Moved and not explained</h2>
<p>{'None.' if unexplained.empty else ', '.join(html.escape(f'{s}: {q}') for s, q in zip(unexplained.study, unexplained.quantity))}</p>
<h2>What this does not rule out</h2>
<ul><li>The pose fits still use the pass-1 digitisation of the old chamber description. The same-chamber data/Geant4 ratio was redone with the new library on 2026-12-24: 0.20 ± 0.02 (A) and 0.21 ± 0.02 (C), see <a href="pair_excess/report.html">pair_excess/report.html</a>.</li>
<li>The reference capsule position (x −10.9, z −4.5 mm, <code>SOURCE_XZ_MM</code>) is kept from pass 1. Pass 2 puts it 0.0–0.2 mm away.</li>
<li>The single-track resolution comes from one cosmic run (run_149). On the same r3 map, pass 2 improves near-normal tracks (|tan| &lt; 0.04) by 14–31 % in x and keeps 73 % more of them. Steeper tracks are 2–4 % wider, about the 2.1 % change of angle units between the two distances.</li></ul>
</body></html>"""
    (HERE / 'before_after.html').write_text(out)
    print('wrote', HERE / 'before_after.html')
    print('moved, no explanation:'); print(unexplained[['study', 'quantity', 'base', 'pass2', 'rel', 'n_err']].to_string(index=False))


if __name__ == '__main__':
    main()
