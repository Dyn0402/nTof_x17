#!/usr/bin/env python3
"""make_report.py -- report.html of round 3 (27-28 December 2026). The tables are read from roles/*/*.csv; other numbers are typed from roles/<role>/FINDINGS.txt."""
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; R = H / 'roles'
CSS = '''body{font-family:system-ui,sans-serif;max-width:62rem;margin:2rem auto;padding:0 1rem;color:#1b2430;line-height:1.55}h2{margin-top:2.4rem}
table{border-collapse:collapse;margin:.6rem 0 1.4rem;font-size:.95rem}th,td{padding:.3rem .6rem;border-bottom:1px solid #e6e9ee;text-align:left;vertical-align:top}
.verdict{background:#eef5f6;border-left:4px solid #1f7a8c;padding:.6rem 1rem}img{max-width:100%}figure{margin:1.2rem 0}figcaption{color:#4a5564;font-size:.92rem}.wide{overflow-x:auto}'''
tab = lambda h, rows: '<div class="wide"><table><tr>' + ''.join(f'<th>{x}</th>' for x in h) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in r) + '</tr>' for r in rows) + '</table></div>'
def fig(f, t):
    assert (R / f).exists(), f
    return f'<figure><img src="roles/{f}" alt=""><figcaption>{t}</figcaption></figure>'

f12 = pd.read_csv(R / 'xs/final_span.csv'); f12 = f12[(f12.cross_section == 'EAR1 with TALYS shape') & (~f12.pores_or_resin)].set_index('case')
NAME = {'C': 'as drawn', 'A1': 'measured barrel, drawn liner, ends as drawn', 'A2': 'measured barrel, drawn liner, ends as thick as the barrel',
        'B1': 'measured barrel, published liner and ends', 'B2': '<b>measured barrel, published liner, ends as thick as the barrel</b>'}
rows12 = [(NAME[c], f'{r.mass_g:.1f} g', f'{r.ratio:.2f}', f'{r.r16:.2f}–{r.r84:.2f}', f'{r.r2p5:.2f}–{r.r97p5:.2f}') for c, r in ((c, f12.loc[c]) for c in NAME)]
b4 = pd.read_csv(R / 'fastdata/final4.csv').set_index('case').loc['AFTER: without sheet']
rows12.append(('<b>B4C disc of 14–15 July</b> (does not depend on the capsule)', '–', f'{b4.ratio:.2f}', f'{b4.lo68:.2f}–{b4.hi68:.2f}', f'{b4.lo95:.2f}–{b4.hi95:.2f}'))
s2 = pd.read_csv(R / 'second/nosheet_final.csv'); s2 = s2[s2.arm == 'both']
rows2 = [(n, f'{r.with_sheet:.2f} ± {r.with_err:.2f}', f'<b>{r.ratio:.2f} ± {r.err:.2f}</b>') for n, r in zip(('drawn capsule, 23 mm', 'published capsule, 25 mm'), s2.itertuples())]
rt = pd.read_csv(R / 'room/table.csv'); rt = rt[rt.sheet == 'no']; pm = lambda v, a, b: f'{v:.2f} ± {(a*a+b*b)**.5:.2f}'
T = {'none': 'no target, 9–10 July', 'B4C': 'B4C, 14–15 July', '3He': '³He, wrap of 2.0 mm'}; ED = {'no edge': 'none', 'edge, no lead': 'without lead', 'edge + lead': 'with lead'}
rowsr = [(T[r.target], ED[r.edge], pm(r.R_soft, r.st_soft, r.sc_soft), pm(r.R_hard, r.st_hard, r.sc_hard), pm(r.R_P, r.st_P, r.sc_P), pm(r.R_trig, r.st_trig, r.sc_trig)) for r in rt.itertuples()]
b2 = f12.loc['B2']; pub = s2.iloc[1]

html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>n_TOF X17 follow-up, round 3</title><style>{CSS}</style></head><body>
<h1>n_TOF X17 follow-up, round 3</h1><p><b>Absolute capsule numbers on this page (beam place, captures, ³He share, ¹²B yield, limits) are replaced by <a href="../holistic7/report.html">round 7</a> (30 December 2026).</b></p><p>27–28 December 2026. This page follows <a href="../holistic2/report.html">round 2</a>, which left three open problems: too much ¹²B, too many second tracks, and too few early captures in Geant4.</p>
<div class="verdict"><p><b>Two of the three problems are gone within the errors, and the third is a stated limit.</b></p>
<p>The ¹²B yield agrees with the prediction. Measured over predicted is <b>{b2.ratio:.2f} ({b2.r16:.2f}–{b2.r84:.2f})</b> for the ³He capsule and <b>{b4.ratio:.2f} ({b4.lo68:.2f}–{b4.hi68:.2f})</b> for the B4C disc. The old value was 1.97.
The second tracks are <b>{pub.ratio:.2f} ± {pub.err:.2f}</b> times the simulation, where the old value was about 1.3.</p>
<p>Two wrong inputs explain the old disagreement. Our simulation had a 2 mm aluminium sheet behind the SiPM walls, which was not there in July (R. Mucciola). It also had only 40 to 60 % of the carbon fibre that the photographs of the capsule suggest. The sheet is confirmed by a person. The amount of fibre is inferred.</p>
<p>Geant4 still gives about 2 times too few hard plastic pulses between 1 and 20 ms after the flash, for every target. We do not know the cause.</p></div>

<h2>1. The ¹²B yield</h2>
<p>Fast neutrons turn the carbon of the capsule into ¹²B, and we count its decay electrons after 25 ms. The prediction needs the amount of carbon. The number of decays needs the acceptance from Geant4. Both have changed.</p>
<ul><li><b>The aluminium sheet.</b> Without it, one decay gives 1.30 times more triggers. The measured number of decays falls by the same factor.</li>
<li><b>The capsule.</b> The photographs of 22 July give a barrel of 25.3 ± 0.5 mm. The drawing has 23.0 mm. The aluminium liner inside is not visible. The fibre is therefore 11 to 17 g, depending on the liner, instead of 6.8 g.</li></ul>
{tab(('capsule in the prediction', 'fibre', 'measured / predicted', '68 %', '95 %'), rows12)}
<p>We quote the published liner. It is the only documented design that fits the measured barrel, and this choice does not use the ¹²B result. The measurement and the prediction agree for 10 to 11 g of fibre. The B4C disc is a separate test, because its carbon is in the disc and in its holder. It uses the same neutron flux and the same cross section.</p>
{fig('xs/fig_budget.png', 'Measured over predicted ¹²B for five descriptions of the capsule. The thick bars are 68 % and the thin lines 95 %. Open points use the newest cross-section data, which raises all ratios by about 15 %.')}
{fig('fastdata/fig_b4c.png', 'Decays per pulse in the B4C runs, against the energy cut in the plastics. Black points use the July geometry without the sheet. The bands are the prediction and 1.97 times the prediction.')}
<p>The B4C test needed the holder of the disc. The disc has a diameter of 60.5 ± 1.5 mm and a thickness of 2.40 ± 0.15 mm. It lay on a woven carbon plate of 0.95 ± 0.20 mm, on a bar and a rod that stand on the flange of the beam pipe. Its centre was 23 mm from the pipe axis. The tracks point back to a height of −28 ± 12 mm, and the photographs give −45 ± 25 mm.</p>

<h2>2. The second tracks</h2>
<p>Some late events have a second track. It is mostly an electron that the first electron knocks out of the material.</p>
{tab(('simulated capsule', 'data / simulation, with the sheet (wrong)', 'without the sheet'), rows2)}
<p>The remaining 9 % is 1.2 standard deviations. An excess of 10 to 20 % is not excluded. Noise is not the cause, because the extra tracks have a pulse in the scintillator wall.</p>
{fig('second/fig_nosheet.png', 'Second tracks, data over simulation, with and without the aluminium sheet.')}

<h2>3. The early captures: a stated limit</h2>
<p>We put the model of the EAR2 room into Geant4 and simulated the full neutron spectrum for three targets. The table gives data over Geant4 at 1–20 ms. Soft means 1.0–1.75 MeV in one plastic and hard means 3–7 MeV. P(wall) is the share of plastic pulses above 3 MeV with a pulse in the wall in front.</p>
{tab(('target', 'neutrons beside the beam', 'soft', 'hard', 'P(wall)', 'triggers'), rowsr)}
<ul><li><b>The wall is now right.</b> P(wall) was 2.4 to 2.8 times too low in Geant4 with the sheet. We had fixed the test before the runs: a ratio between 0.85 and 1.15 for ³He and for no target. It is passed (0.87 and 0.92).</li>
<li><b>Hydrogen is right to 10–20 %.</b> Its captures happen mostly inside the counters, so the number of slow neutrons there is right.</li>
<li><b>Hard pulses are about 2 times too few</b> for all three targets. The triggers follow them.</li>
<li><b>Lead in the lower beam pipe</b> would explain a part, mostly without a target. We do not know if it was there.</li></ul>
<p>Not the only cause, each by its own test: the neutron flux, the energy scale, the photon energies of Geant4 after a capture (at most 10 %), accidental coincidences (3 %), a gain of the plastics that drifts after the flash together with pile-up (at most 7 % of the missing pulses), and any property of the ³He capsule alone. The plastics cannot tell which element or which place is missing.</p>
<p>The lack becomes smaller with time: 3.3 at 1–4 ms and 1.6 at 7–20 ms without a target, 2.8 and 1.9 with ³He (values of the referee, 4–7 % above the table). The drift of the gain explains 2 % of this fall without a target and 18 % with ³He. We do not know the rest.</p>
<p><b>Consequence:</b> an early count from this model has an uncertainty of a factor 1.3–1.5 (soft) or about 2 (hard, triggers). It must not be used to subtract early captures absolutely.</p>
{fig('room/fig_base.png', 'Left: share of plastic pulses with a wall pulse, with and without the sheet. Middle: data over Geant4 for the three targets. Right: the hard ratio against time.')}

<h2>4. Other results</h2><ul>
<li>The capsule was 19.65 ± 0.03 m above the centre of the spallation target (resonances of bromine and aluminium). Use this for the beam size. Keep 19.5 m to turn time into energy.</li>
<li>The FLUKA files of the beam hold 100,000 protons per run, not 50,000. Absolute numbers of the γ-flash study were 2 times too high.</li>
<li>The neutron flux is measured to 2–4 % up to 5 MeV. Between 5 and 200 MeV it rests on one detector.</li>
<li>Geant4 11.3.2 on the desktop breaks the 2.223 MeV line of hydrogen. Use 11.4.3 or the version of the production.</li>
<li>Geant4 samples made without <code>--al-cascade</code> give too many hard photons from aluminium (1.27 times the binding energy per capture).</li></ul>

<h2>5. What these results do not rule out</h2><ul>
<li><b>¹²B from outside the capsule.</b> Tracks give 15–17 % of the triggers and P(wall) gives 22–27 %. The two do not agree. The range is included in the ¹²B errors.</li>
<li><b>A shift of the ¹²B prediction by up to 30 %.</b> Pores or pure resin in the wrap would raise the ratio by 10 %, and the newest cross sections by 15 %. Neither is in the errors above.</li>
<li><b>The ¹²B yield above 5 MeV</b> is 3–7 % low at 5 MeV and 16–25 % low at 6 MeV. A small error of the energy scale could do this.</li>
<li><b>None of the ¹²B tests is blind.</b> The disagreement was known when the inputs were corrected. The sheet is confirmed by a person, but the liner of the capsule is not known.</li></ul>
<h2>6. Questions for people, after New Year</h2><ul>
<li>Pierfrancesco Mastinu: the outer diameter of the liner, the weight of the empty capsule, the number of fibre layers, and the smooth cover on the lower part.</li>
<li>Riccardo Mucciola: was there lead in the lower beam pipe, and which collimator? What are the white stacks and the yellow cylinder in the north-east corner?</li></ul>
<p>Details, errors and scripts: <code>roles/&lt;role&gt;/FINDINGS.txt</code>. Work files: <code>/media/ucla/work/ntof_pass2/holistic3/</code>.</p></body></html>'''
(H / 'report.html').write_text(html); print(len(html) // 1024, 'kB')
