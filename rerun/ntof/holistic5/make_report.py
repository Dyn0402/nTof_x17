#!/usr/bin/env python3
"""make_report.py -- report.html of round 5 (29 December 2026). Numbers are typed from roles/<role>/FINDINGS.txt; the referee's value is used where they differ."""
import re
from pathlib import Path
H = Path(__file__).resolve().parent; R = H / 'roles'
CSS = re.search(r"CSS = '''(.*?)'''", (H.parent / 'holistic4/make_report.py').read_text(), re.S)[1]
tab = lambda h, rows: '<div class="wide"><table><tr>' + ''.join(f'<th>{x}</th>' for x in h) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in r) + '</tr>' for r in rows) + '</table></div>'
def fig(f, t):
    assert (R / f).exists(), f
    return f'<figure><img src="roles/{f}" alt=""><figcaption>{t}</figcaption></figure>'
html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>n_TOF X17 follow-up, round 5</title><style>{CSS}</style></head><body>
<h1>n_TOF X17 follow-up, round 5</h1><p><b>Absolute capsule numbers on this page (beam place, captures, ³He share, ¹²B yield, limits) are replaced by <a href="../holistic7/report.html">round 7</a> (30 December 2026).</b></p><p>29 December 2026. This page follows <a href="../holistic4/report.html">round 4</a>, which left two disagreements between the data and Geant4: too few pairs in chambers A and C, and too many hard pulses at early times.</p>
<div class="verdict"><p><b>The disagreement in the pairs is resolved. It came mostly from an error in our simulation. The early hard pulses are still not explained, but we now know that aluminium is not the cause.</b></p>
<ul><li><b>Pairs in A and C.</b> 28 pairs are seen in the angles of the X17 and 35.9 ± 3.7 are expected. Round 4 expected 43.</li>
<li><b>Early hard pulses.</b> The missing photons follow neutrons that are captured near the set-up soon after they arrive. They come mainly from elements other than aluminium, hydrogen, nitrogen and carbon. No documented part of the set-up is large enough.</li></ul></div>

<h2>1. Pairs in chambers A and C</h2>
<p>Most of the expected A–C pairs are single electrons that cross the whole set-up and leave a track in both chambers. The old simulation started every electron in the direction of the capsule. Real electrons start in all directions, and many of them reach both chambers only because they scatter on the way. These electrons were missing. They make 69 % of the crossing tracks at 20 to 200 mm from the capsule axis.</p>
{fig('cross/fig_cross.png', 'Crossing electrons after 26 ms. The dashed line is the old simulation and the solid line is the new one. From left to right: the change of direction between the two chambers, the energy in the plastic on the entry side, the energy in the plastic on the exit side, and the height at the entry wall.')}
<p>The new simulation describes these quantities. We did not adjust the scattering. The electrons are now born evenly in height, because the crossing tracks require it. This choice moves the expected number by about 3 pairs. It also holds for tracks far from the capsule, which are not used in the pair counts.</p>
{tab(('A–C pairs, 129–164.5°, vertex within 20 mm', 'seen', 'expected, round 4', 'expected now'), [('8–26 ms', '7', '22.8 ± 2.1', '18.3 ± 2.4'), ('26–76 ms', '21', '20.7 ± 1.5', '16.6 ± 2.0'), ('<b>all times</b>', '<b>28</b>', '43.5 ± 2.6', '<b>34.9 ± 3.6 (referee 35.9 ± 3.7)</b>')])}
{fig('cross/fig_classes.png', 'Pairs seen over expected for all classes. Full circles are 8–26 ms and open squares are 26–76 ms. The numbers below are the pairs seen and expected.')}
<p>The early slice is still low. Its probability alone is 0.5 %. We looked at 12 classes and 6 sums over time, and with this taken into account the probability is 11 to 14 %. The referee had fixed the rule for an anomaly at 1 % before looking. Therefore this slice is not an anomaly. A tension of about two standard deviations remains in how the pairs are shared between the classes.</p>
<p>The pairs in neighbouring chambers do not improve: 35 are seen and about 55 are expected, with an error of about 13. Within 20 mm of the axis the shortage has no known cause.</p>
<p><b>X17 acceptance.</b> The extra angle error of 43 mrad, which round 4 added to the X17 electrons, is withdrawn. The acceptance is 1.0 ± 0.1 per 1000 decays in A–C and 3.8 to 4.1 for all pairs. The conclusion stays the same: these data cannot test the X17.</p>

<h2>2. A direct count of the aluminium captures</h2>
<p>Aluminium that captures a neutron becomes ²⁸Al, which decays with a half-life of 2.24 minutes. We see these decays in the plastics. They count the captures without using the simulated capture photons.</p>
{fig('chain/fig_chain.png', 'Left: energy spectrum of the ²⁸Al decays in the ³He runs, for the data, for Geant4 and for Geant4 times 2.4. Right: our own calculation of the pulses per capture divided by Geant4, for six aluminium parts.')}
<p>The data give 0.55 ± 0.05 of the simulated number, with a further error of 15 % from the efficiency. The free half-life is 2.0 to 2.2 minutes. This count contains captures at all times and also those in the hall. When we separate them, the captures near the set-up at 1 to 20 ms are at most 1.3 times the simulated ones (97.5 %). Aluminium would need a factor of about 3 to explain the hard pulses, and this is excluded. The count exists only for the ³He runs.</p>

<h2>3. The early hard pulses</h2>
<p>The exit window of the beam pipe had three times too much hydrogen in our model. With the documented Kapton window, less is scattered in the simulation and the ratios increase.</p>
{tab(('data / Geant4, 3–7 MeV, 1–20 ms, lead in the lower pipe', 'no target', 'B4C', '³He'), [('round 4', '1.43', '1.80', '2.11'), ('corrected window and pipe', '1.58', '2.08', '2.19')])}
<p>We tested these explanations:</p>
<ul><li><b>Missing neutrons.</b> Refuted. More neutrons near the set-up do not describe the low and the hard pulses together.</li>
<li><b>A mistake in our calculation.</b> Not found. A separate calculation from capture to pulse agrees with Geant4 to about 20 %.</li>
<li><b>PVC cables.</b> They are not the main cause. All chlorine near the detectors gives about 11 to 18 % of the missing pulses, and at most 25 to 41 %. The large cable bundles hold no PVC as far as we could find. The largest part would come from black tape, if it is PVC.</li>
<li><b>Aluminium, nitrogen, carbon, argon, gain changes and pile-up.</b> Each is excluded or too small.</li>
<li><b>Steel or copper.</b> About 25 kg of steel or 19 kg of copper close to the chambers would be needed. The documents do not show such parts.</li></ul>
{fig('direct/fig_direct.png', 'Fit of low and hard pulses together. Left: factor on the neutrons near the set-up. Right: common factor on the photons of all captures except hydrogen. The factor on the right is similar for the three targets, but it cannot hold for aluminium. The other elements would then need a factor of 5 to 7.')}
<p>Two further errors of the simulation were found. Geant4 has too many captures of neutrons that travel in the hall for more than 1 ms: a factor of about 0.6 describes the low-energy pulses of all three targets. The B4C disc was probably about 4 mm further from the beam axis than in our model, which explains most of its extra neutrons.</p>
<p><b>The statement we propose:</b> the number of aluminium captures near the detector at 1–20 ms is at most 1.3 times the simulated one. The missing hard photons therefore come mainly from other elements, and their source is not known.</p>

<h2>4. The lead in the lower beam pipe</h2>
<p>Our data cannot tell if there was lead in the lower pipe. The lead absorbs its own photons. Its other effect is to add early neutrons, and the simulation is not good enough there: with Geant4 as it is, the hard pulses prefer lead by 37 to 1, and after a correction with the ³He runs they prefer no lead by 20 to 1. The set-up did not change between 26 July and 5 August. With ³He the lead changes only 3 % of the missing pulses.</p>

<h2>What this does not rule out</h2>
<ul><li>An undocumented part with iron, copper or chlorine near the detectors.</li><li>Lead in the lower pipe, which matters for the runs without a target.</li>
<li>A real effect in the pairs that is smaller than our errors.</li><li>The early crossing electrons that come from capture photons have an assumed energy spectrum.</li></ul>
<p>Separate referees checked the pairs (ref5c), the aluminium count and the common factor (ref5b) and the time behaviour (ref5a). The cable inventory and the lead study were not refereed. The pair counts were known before the new simulation was made, so this result is not blind.</p>
</body></html>'''
(H / 'report.html').write_text(html); print(len(html))
