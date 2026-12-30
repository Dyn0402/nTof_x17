#!/usr/bin/env python3
"""make_report.py -- report.html of round 7 (30 December 2026). Numbers from roles/absnum/{FINDINGS.txt,ratio.csv}; axes from role axes."""
import csv, re
from pathlib import Path
H = Path(__file__).resolve().parent
CSS = re.search(r"CSS = '''(.*?)'''", (H.parent / 'holistic4/make_report.py').read_text(), re.S)[1]
tab = lambda h, rows: '<div class="wide"><table><tr>' + ''.join(f'<th>{x}</th>' for x in h) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in r) + '</tr>' for r in rows) + '</table></div>'
R = {r['case']: r for r in csv.DictReader(open(H / 'roles/absnum/ratio.csv'))}; a, o, t = R['published (round 4 place)'], R['OLD 19.65'], R['TURNED 19.65']
f2 = lambda r, k: f'{float(r[k]):.2f}'
html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>n_TOF X17 follow-up, round 7</title><style>{CSS}</style></head><body>
<h1>n_TOF X17 follow-up, round 7</h1><p>30 December 2026. <a href="../holistic6/report.html">Round 6</a> found that we used the beam file of n_TOF with the wrong axes and at the wrong height. This page confirms the axes and gives the new absolute numbers of the capsule.</p>
<div class="verdict"><p><b>With the corrected beam, the capture tracks from the capsule agree with the simulation: data divided by Geant4 is {f2(t,'mean')} ± {f2(t,'err')}. Before, it was {f2(a,'mean')} ± {f2(a,'err')}.</b></p>
<ul><li><b>Axes.</b> Public maps confirm that the hall is turned by about 140° against the axes of the beam file.</li><li><b>¹²B.</b> The measured yield is 1.24 (0.93–1.64) times the calculated one for the ³He capsule and 1.08 for the B4C disc. Both agree with 1.</li>
<li><b>X17.</b> The conclusion does not change. About 0.013 X17 are expected in the data, so these data cannot see it.</li><li><b>Still open.</b> The early hard pulses in the plastics are 1.6 to 2.1 times the simulation. The cause is not known.</li></ul></div>
<h2>1. The axes of the beam file</h2>
<p>An <a href="axes_page/axes.html">interactive page</a> explains the question. The file gives the beam in the axes of the n_TOF geometry, in which z points along the EAR1 beam. We checked this with the places in the target where the fast neutrons are made. They follow the direction of the protons, as they should.</p>
<p>The geometry of n_TOF turns our hall by 141.84° against these axes. A CERN map in a public talk of 2013 shows the EAR1 beam at 321 ± 2° from north. The axis of our hall is at 1° in aerial photos. Together they give 140 ± 3°. This does not use the n_TOF geometry.</p>
<p>In round 6 we wrote that our own tracks prefer the old axes by about two standard deviations. Most of this came from a wrong sign for chamber C. With the right sign the preference is gone (χ² 24.1 for the turned axes and 22.7 for the old ones). Our data alone cannot decide.</p>
<h2>2. New numbers of the capsule</h2>
<p>The slow beam is now (8.5, 5.2) mm from the axis of the capsule. We ran Geant4 at a place 0.5 mm from this and scaled the result by less than 4 %. All numbers are for 7 × 10¹² protons unless stated.</p>
{tab(('quantity', 'before', 'old axes, 19.65 m', '<b>turned axes, 19.65 m</b>'), [
('neutron captures in the aluminium, 3–16 ms', '5050', '3400 ± 890', '<b>6690 ± 1020</b>'),
('capture tracks, data / Geant4', f"{f2(a,'mean')} ± {f2(a,'err')}", f"{f2(o,'mean')} ± {f2(o,'err')}", f"<b>{f2(t,'mean')} ± {f2(t,'err')}</b>"),
('share of the beam absorbed in the ³He, from 8 ms', '0.312', '0.187 ± 0.051', '<b>0.363 ± 0.056</b>'),
('³He(n,γ) in all the data, 8–76 ms', '216', '130', '<b>251</b>'), ('X17 made in all the data', '0.011', '0.007', '<b>0.013</b>'),
('expected limit, X17 per capture (all pairs)', '56', '93', '<b>48</b>'),
('¹²B, measured / calculated, ³He capsule', '0.91 (0.70–1.20)', '1.12 (0.85–1.47)', '<b>1.24 (0.93–1.64)</b>'), ('¹²B, measured / calculated, B4C disc', '1.05', '1.05', '<b>1.08 (0.8–1.45)</b>'),
('aluminium captures near the set-up, upper limit from ²⁸Al', '1.3 × Geant4', '1.9', '<b>1.2</b>'), ('early hard pulses with ³He, data / Geant4', '2.19', '2.6–2.8', '<b>2.0–2.1</b>')])}
<p>The number of X17 assumes 5.25 × 10⁻⁵ per capture. The expected limit is about a million times larger than this assumption.</p>
<p>The ³He share changes for two reasons. The new beam place increases it by a factor of 1.37. The earlier calculation also left out the scattering of neutrons in the carbon fibre, and this decreases it by a factor of 0.85.</p>
<h2>3. The capture tracks in time</h2>
{tab(('time (ms)', '3–5', '5–8', '8–10', '10–12', '12–14', '14–16'), [('before', *[f2(a,k) for k in ('r3','r5','r8','r10','r12','r14')]), ('<b>now</b>', *[f2(t,k) for k in ('r3','r5','r8','r10','r12','r14')])])}
<p>The table shows data divided by Geant4. The average agrees with 1. However, the ratio still falls with time. The probability that it is constant is {100*float(t['peq']):.0f} %. Round 6 found this fall in the dedicated pulses only.</p>
<h2>What this does not rule out</h2>
<ul><li>A turn that differs by a few degrees. An error of 3° moves the slow beam by only 0.2 mm.</li><li>An error in the 4 mm between fast and slow beam. This distance comes only from the n_TOF simulation, and we assume an error of 1 mm.</li>
<li>A real fall of the capture ratio with time.</li><li>The last two rows of the first table are scaled from earlier simulations of the hall. We did not run these again.</li></ul>
<p>The axes were checked by a separate referee. The new absolute numbers were not refereed. The stored results of the capsule position fit have not been redone with the new beam in <code>capsule_b12_fit.py</code>. The place used here comes from the joint fit of round 6 with the sign corrected.</p>
</body></html>'''
(H / 'report.html').write_text(html); print(len(html))
