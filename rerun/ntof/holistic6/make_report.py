#!/usr/bin/env python3
"""make_report.py -- report.html of round 6 (30 December 2026). Numbers are typed from roles/<role>/FINDINGS.txt; the referee's value is used where they differ."""
import re
from pathlib import Path
H = Path(__file__).resolve().parent; R = H / 'roles'
CSS = re.search(r"CSS = '''(.*?)'''", (H.parent / 'holistic4/make_report.py').read_text(), re.S)[1]
tab = lambda h, rows: '<div class="wide"><table><tr>' + ''.join(f'<th>{x}</th>' for x in h) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in r) + '</tr>' for r in rows) + '</table></div>'
def fig(f, t):
    assert (R / f).exists(), f
    return f'<figure><img src="roles/{f}" alt=""><figcaption>{t}</figcaption></figure>'
html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>n_TOF X17 follow-up, round 6</title><style>{CSS}</style></head><body>
<h1>n_TOF X17 follow-up, round 6</h1><p><b>Absolute capsule numbers on this page (beam place, captures, ³He share, ¹²B yield, limits) are replaced by <a href="../holistic7/report.html">round 7</a> (30 December 2026).</b></p><p>30 December 2026. This page follows <a href="../holistic5/report.html">round 5</a>, which left two smaller disagreements between the data and Geant4: too few pairs in neighbouring chambers, and too many early tracks from the capsule.</p>
<div class="verdict"><p><b>Neither of the two disagreements is established any more. However, we found that the beam profile was used with the wrong axes and at the wrong height. This changes all absolute numbers of the capsule, and n_TOF has to confirm the axes.</b></p>
<ul><li><b>Neighbouring chambers.</b> Within 20 mm of the capsule axis 35 pairs are seen and 41.6 ± 4.9 are expected. Far from the axis there are too many pairs with chamber D, at about two standard deviations. The cause is not known.</li>
<li><b>Early capsule tracks.</b> The ratio of data to simulation is 1.3 ± 0.3 with the corrected beam.</li>
<li><b>Early hard pulses.</b> Nothing here changes them. They stay 1.6 to 2.2 times the simulation, without a known cause.</li></ul></div>

<h2>1. Pairs in neighbouring chambers</h2>
<p>A ¹²B decay in the capsule sends out one electron. This electron sometimes knocks a second electron out of the carbon fibre. The two electrons can then leave tracks in two neighbouring chambers. We count these pairs by the distance between their common vertex and the capsule axis.</p>
{tab(('distance from the axis', 'seen', 'expected (± simulation)', 'with chamber D, seen / expected', 'without D, seen / expected'), [('<b>0–20 mm</b>', '<b>35</b>', '<b>41.6 ± 2.5</b>', '27 / 26.8', '8 / 14.8'), ('20–60 mm', '143', '125.1 ± 6.2', '88 / 79.2', '55 / 45.9'), ('60–100 mm', '78', '60.6 ± 3.1', '57 / 38.9', '21 / 21.7'), ('100–150 mm', '39', '20.9 ± 1.5', '33 / 13.1', '6 / 7.8')])}
<p>A common error of 10 % has to be added to the expected numbers.</p>
{fig('neigh/fig_neigh.png', 'Pairs in neighbouring chambers. Left: distance of the vertex from the capsule axis. Right: opening angle for pairs within 20 mm. The points are the data and the areas are the expected sources.')}
<p>Round 5 expected about 55 pairs within 20 mm. That number came from only 160 simulated pairs, so its error was too small. It also left out three losses: triggers that do not come from the capsule, pairs that fail the arrival-time cut, and soft electrons that scatter in the gas. With a new sample and these corrections, a statistical fluctuation explains the 35 pairs (probability 23 %). The totals of the two inner rows were known before the new calculation.</p>
<p><b>What remains.</b> Beyond 60 mm there are too many pairs in which chamber D sees the second electron. All four rows together have a probability of 2 to 4 %. For pairs with D alone the probability is 0.2 %, but we chose this selection after looking. The extra tracks are real, soft electrons that arrive in time. We tested accidental pairs, cosmic rays, noise, electrons from all counters and the angle error of chamber D. None of them explains the excess. These pairs cannot have a vertex close to the axis, so they do not affect the first row.</p>
<p>At 150 to 350 mm the simulation has about four times too few electrons that scatter through large angles. This was seen after the fact, and the factor is not the same for all chambers.</p>

<h2>2. The beam on the capsule</h2>
<p>The capsule was about 10 mm away from the centre of the beam. The number of neutrons that hit it therefore depends strongly on the exact distance. We know the position of the fast neutrons from the ¹²B tracks. The slow neutrons, which are captured, have their centre about 4 mm away from the fast ones. We take this shift from the beam simulation of n_TOF.</p>
<p>Two errors were made in this step. The horizontal axes of the beam file are those of the EAR1 beam line, and our hall is turned by about 142° against them. We had used them as our own axes, so the 4 mm went in the wrong direction. Also, the beam shape was taken at 19.3 m, while the capsule is at 19.65 m, where the beam is 1.13 times wider.</p>
{fig('ref6b/fig_place.png', 'The capsule seen along the beam, with the centre of the slow beam. Black: the place used in Geant4. Red: axes as used until now. Blue: axes turned into the hall. Grey: a control. The numbers are the captures compared with Geant4.')}
{tab(('correction', 'tracks from the capsule, data / Geant4, 3–16 ms'), [('none', '1.50 ± 0.33'), ('height only (old axes)', '2.4 ± 0.6'), ('axes only', '1.15 ± 0.23'), ('<b>both</b>', '<b>1.3 ± 0.3</b>')])}
<p>The turned axes follow from the geometry in the n_TOF simulation. Our own tracks prefer the old axes by about two standard deviations. For this reason we state the result under the condition that the turned axes are right. We will ask n_TOF in January.</p>
<p><b>What changes with the corrected beam:</b> the captures in the capsule increase by about 17 % compared with the sample used in rounds 4 and 5. The measured ¹²B yield becomes about 1.28 ± 0.35 times the calculated one, instead of 0.91. Both agree with 1. The absorption in the ³He and the expected number of X17 also change. They have not been recalculated yet. The shape of the distributions and all pair counts do not depend on this.</p>

<h2>3. Early tracks from the capsule</h2>
{fig('earlytrk/fig_final.png', 'Tracks from neutron capture in the capsule, data divided by Geant4, against time. The figure is made before the correction of the axes. The grey band is the common error.')}
<p>With the corrected beam, the average ratio is 1.3 ± 0.3. It is larger than 1 by 1.2 to 1.4 standard deviations. The ratio falls with time in the figure, but this fall comes from the dedicated pulses only. The parasitic pulses are flat. The probability of a constant ratio is 7 %. The errors for this test were completed after the first result was seen (0.4 % at that time for all bins at 1), so this is not a blind test.</p>
<p>Chamber A sees 1.2 times more than chamber C. The late ¹²B tracks show most of the same difference (1.12). It is therefore a property of the chambers and not of the captures.</p>

<h2>4. Changes in the simulation code</h2>
<p>The main version of MX17_Full_Geant now has the crossing electrons in all directions (<code>--crossing</code>), the published capsule, the hall and the correct material for the windows of the beam pipe. The crossing electrons agree with plain ¹²B decays within 2 %. Without the new options the code gives the same results as before. <b>The turned beam axes are not in the code yet.</b></p>

<h2>What this does not rule out</h2>
<ul><li>The old axes. In that case the capsule tracks would be 2.4 ± 0.6 times the simulation.</li><li>A lack of pairs smaller than about 40 % within 20 mm of the axis.</li>
<li>A source of soft electrons near chamber D that is missing in the simulation.</li></ul>
<p>Both studies were checked by separate referees (ref6a for the pairs, ref6b for the tracks). ref6b found the error in the axes, and nobody else has refereed this finding. We read the notes on the n_TOF geometry again, and they support it. There is no Geant4 run at the corrected beam position yet. The number comes from a ray calculation scaled to one Geant4 point.</p>
</body></html>'''
(H / 'report.html').write_text(html); print(len(html))
