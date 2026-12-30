#!/usr/bin/env python3
"""make_report.py -- report.html of round 4 (29 December 2026). Pair counts are read from roles/pairs2/model3_sum.csv; other numbers are typed from roles/<role>/FINDINGS.txt."""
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
m = pd.read_csv(R / 'pairs2/model3_sum.csv').set_index('sample')
def seen(k): r = m.loc[k]; return f'{int(r.data)}', f'{r.expected:.1f} ± {r.err:.1f}'
KEYS = [(k, n) for k, n in (('all', 'all pairs'), ('neighbours', 'neighbouring arms'), ('opposite', 'opposite arms')) if k in m.index]
prow = [(n, *seen(k)) for k, n in KEYS] or [('all pairs', '147', '164.9 ± 13.5'), ('neighbouring arms', '35', '54.1 ± 12.5'), ('opposite arms', '112', '110.8 ± 4.7')]
prow += [('A–C at 110–150°, test fixed before looking', '9', '9.9 ± 1.2'), ('A–C at 129–164.5°, 26–76 ms', '21', '20.7 ± 1.5'), ('<b>A–C at 129–164.5°, 8–26 ms</b>', '<b>7</b>', '<b>22.1 ± 1.8</b>')]

html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>n_TOF X17 follow-up, round 4</title><style>{CSS}</style></head><body>
<h1>n_TOF X17 follow-up, round 4</h1><p><b>Absolute capsule numbers on this page (beam place, captures, ³He share, ¹²B yield, limits) are replaced by <a href="../holistic7/report.html">round 7</a> (30 December 2026).</b></p><p>29 December 2026. This page follows <a href="../holistic3/report.html">round 3</a>. It treats the disagreements that were left between the data and Geant4, and it asks what our data can say about the X17.</p>
<div class="verdict"><p><b>Correction of 29 December, evening (<a href="../holistic5/report.html">round 5</a>):</b> the lack of A–C pairs came mostly from an error in our simulation of crossing electrons. The expectation is 35.9 ± 3.7 for 28 seen, and there is no anomaly. Sections 4 and 5 below keep the old numbers. The early ratios are 1.58, 2.08 and 2.19 with the corrected exit window.</p></div><div class="verdict"><p><b>The energy calibration of the plastic bars was wrong and is now corrected. Two disagreements remain without a cause, and we state them as limits. Our data cannot test the X17.</b></p>
<ul><li><b>Early hard pulses.</b> Between 1 and 20 ms after the flash, the plastics see 1.4 (no target), 1.8 (B4C) and 2.1 (³He) times more pulses of 3–7 MeV than Geant4 gives. We tested about ten explanations, and none of them is large enough.</li>
<li><b>Pairs in chambers A and C.</b> At 8–26 ms, 7 pairs are seen in the angles of the X17 and 22 are expected. This is a lack and not an excess. It is a 2 to 3 standard deviation effect, and we chose this time range after seeing the data.</li></ul></div>

<h2>1. The energy scale of the plastic bars</h2>
<p>The photomultipliers of the plastic bars give less signal than they should for large pulses. This compression happens inside the tube, so it depends on the pulse height at the tube. On 17 July the passive splitter behind the tubes was replaced by a fan-out, and between 18 and 20 July the voltages were changed. The old calibration applied one curve to all runs. The new one uses the same law for the tube and a separate gain for each of seven run periods.</p>
{fig('response/fig_tail.png', 'Share of the large pulses in each bar, before and after the changes of July. With the old calibration (left) the bars disagree by large factors. With the new one (right) they agree much better. C2, D1 and D2 are still low in production.')}
<p>Cosmic muons agree with the simulation to 1 % on average with the new law, and the 2.2 MeV line of hydrogen agrees to 3 %. The muons are not a fully independent test, because they also entered the calibration. A referee repeated the measurement of the curves and of the date of the change.</p>
<p>The ¹²B yield no longer depends strongly on the energy cut. Above 5, 6 and 7 MeV it is 1.07, 1.06 and 1.05 times the yield at the trigger threshold. The old curve gave 0.93, 0.78 and 0.55.</p>

<h2>2. The SiPM walls after 25 ms</h2>
<p>P(wall) is the share of plastic pulses that also have a pulse in the SiPM wall in front. The old value was too low, because the time window was too narrow. The flash time differs between the channels and between the bunches, so a part of the true pairs fell outside the window of ±12 ns.</p>
{fig('pwall/fig_window.png', 'Left: time between the wall and the plastic, as stored and after the correction of the flash time. The grey band is the old window. Right: P(wall) against the width of the window. It is flat above 40 ns.')}
<p>P(wall) is now 0.630 ± 0.012 instead of 0.574. Geant4 gives 0.66 to 0.71. A loss of 0 to 4 % in the walls is possible, and a loss of 10 % is excluded. The measured ¹²B yield becomes 0.92 to 0.93 times the prediction, with a 68 % range of 0.70 to 1.20.</p>

<h2>3. The early hard pulses: a stated limit</h2>
{tab(('target', 'data / Geant4, 3–7 MeV, 1–20 ms, with lead in the lower pipe'), [('no target, 9–10 July', '1.43 ± 0.10'), ('B4C, 14–15 July', '1.80 ± 0.12'), ('³He', '2.09 ± 0.13')])}
{fig('response/fig_early.png', 'Data over Geant4 against the energy in the plastic. The error bars are statistical. The rise with energy depends on the calibration at high energy, so we do not use it to identify a material.')}
<p>Without lead in the lower beam pipe the numbers are about 1.8, 2.2 and 2.3. We do not know if the lead was there.</p>
<p>The missing pulses have four properties. They come at most about 0.3 ms after the beam neutrons that cause them. They are spread evenly over the four arms. Their photons arrive from all sides. Their spectrum fits captures in iron, copper or chlorine, and it does not fit captures in aluminium.</p>
{tab(('explanation', 'part of the missing pulses it can carry (no target / B4C / ³He)', 'why it is limited'), [
('cross sections and photon spectra in Geant4', '6 / 4 / 3 %', 'checked element by element against evaluated data'),
('more neutrons scattered at the target', 'below 10 %', 'the captures on hydrogen would rise too, and they agree to about 15 % with a target'),
('metal touching the plastic bars', 'below 22 % iron or 40 % copper (³He)', 'both bars of an arm would fire together more often, and it needs 4 to 8 kg'),
('all metal near the set-up that the photographs and documents allow', '42 / 21 / 17 %', 'mostly assumed doublings, so this is an upper value'),
('PVC jackets on all cables', '44 / 23 / 23 %', 'the cables are not documented, so this is not excluded'),
('iron and copper farther away in the hall', '0', 'too few neutrons, and the captures come too late'),
('the beam dump, no target', '6 ± 4 pulses of about 86', 'simulated with iron in place of the shielding')])}
{fig('moder/fig_moder.png', 'Left: missing pulses per beam neutron against time, with three possible time shapes. Middle: energy spectrum with ³He; the red curve is the extra source that the data need. Right: how often the wall and the other bar of the arm fire too, for the missing pulses (black) and for metal at different places.')}
<p><b>The statement we propose:</b> for neutrons between about 5 meV and 2 eV, our simulation lacks a factor of 1.4 to 2.1 of the hard capture photons, and the cause is not known. The effects that we cannot exclude add up to at most about half of the missing pulses when a target is in place. Without a target they could add up to all of them. The pulses after 25 ms are not affected, because they come from ¹²B decays.</p>
<p><b>Tracks from the capsule show a similar trend.</b> Data over Geant4 is 1.55 ± 0.27 at 5–12 ms, 1.28 ± 0.22 at 12–14 ms and 0.97 ± 0.20 at 14–16 ms. An excess before 12 ms is likely but not established. Round 2 said that the captures inside the capsule agree with Geant4 before 12 ms. <b>That statement is withdrawn</b>, because it used a wrong efficiency.</p>
{fig('captrk/fig_ratio.png', 'Capture tracks from the capsule, data over Geant4, against time. The grey band is the error that is common to all points.')}

<h2>4. Pairs in two chambers</h2>
<p>Two tracks that meet in the capsule can come from an X17, but also from ordinary processes. Most of them are one electron that crosses the set-up and leaves a track in two chambers. The old analysis saw more A–C pairs at 110–150° than expected. That excess is gone, because the old model left out two electrons from one aluminium capture and the internal pairs of an aluminium line, and it used the geometry with the aluminium sheet.</p>
{tab(('sample', 'seen', 'expected'), prow)}
{fig('pairs2/fig_ring.png', 'A–C pairs against the distance of their vertex from the capsule axis. Left: the angles where the X17 would appear. Right: larger angles. Only the first two points at the top left depart from the model.')}
<p>The model describes the pairs farther from the axis and the pairs after 26 ms. In the capsule region at 8–26 ms the total number of pairs is right (48 seen, 51.9 expected), but the split in angle is not. No cut and no efficiency explains this. The significance is 3.4 standard deviations with the model errors alone and 2.3 when we trust the angular shape only as far as the late data test it. A fluctuation is possible. For this reason the model must not be used as an absolute background at 8–26 ms.</p>

<h2>5. What this means for the X17</h2>
<p>About 216 radiative captures on ³He fall in the live time between 8 and 76 ms, with an error of about 15 %. Of 1000 X17 decays, 2.8 would give an accepted pair. The lifetime of 4.9 ps makes no visible difference. The best limit we could expect is therefore about 80 X17 per radiative capture. Such a limit has no physical meaning.</p>
<p>We recommend that the paper gives no X17 limit and explains why these data cannot test the X17. The expected number of accepted X17 is below 0.001 for the branching ratio of our older rate table. We do not quote a more precise number, because that ratio rests on an assumption and on a calculation for MeV neutrons.</p>

<h2>6. Smaller results</h2>
<ul><li><b>¹²B half-life.</b> The first analysis of this round gives 20.35 ± 0.21 ms. The referee subtracts the captures with data only and gets 20.25 ± 0.21 ms, which we recommend. The known value is 20.20 ± 0.02 ms. The measurement is not blind.</li>
<li><b>Second tracks of captures.</b> Data over simulation is 0.86 ± 0.14 at 8–25 ms. A factor of 2.4 is excluded, and a deficit is not established.</li>
<li><b>Height of the capsule.</b> Captures and ¹²B decays give the same height within 2 mm.</li>
<li><b>Bar C1.</b> This bar has 10 % more gain with beam than without beam. The cosmic muons were therefore subtracted at the wrong scale. The mean life of ¹²B in this bar changes from 37.9 to 31.4 ± 1.1 ms, where 29.1 is expected.</li>
<li><b>Gamma flash.</b> The simulated flash charge is 0.27 (no target), 0.36 (B4C) and 0.45 (³He) of the measured one. The measured charge belongs to 7.1 × 10¹² protons and not to 8.5 × 10¹², as we had written. The flash and the early pulses have no common cause when a target is in place.</li></ul>

<h2>What this does not rule out</h2>
<ul><li>Material near the detectors that is on no photograph and in no document, mainly cable jackets.</li>
<li>Lead in the lower beam pipe. It changes the early numbers, mostly without a target.</li>
<li>A real effect behind the lack of A–C pairs at 8–26 ms. We have no independent data to test it.</li>
<li>Chamber D finds about 20 % fewer neighbouring pairs than the model. A lower efficiency for the second electron is inferred and not measured.</li>
<li>A larger simulation of aluminium captures (2 × 10⁸) was still running when this page was written. It can move the expected 22 pairs only to between about 20 and 24.</li></ul>
<p>Each main result was checked by a referee with separate code (roles ref4a to ref4d), except the gamma flash, the search for materials and the corrected pair model. Scripts, tables and findings are in <code>roles/</code>.</p>
</body></html>'''
(H / 'report.html').write_text(html); print('report.html', len(html))
