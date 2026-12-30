#!/usr/bin/env python3
"""make_report.py -- report.html of round 2 (2026-12-26). Numbers are typed from roles/<role>/FINDINGS.txt, named in the last column of each table."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
CSS = '''body{font-family:system-ui,sans-serif;max-width:62rem;margin:2rem auto;padding:0 1rem;color:#1b2430;line-height:1.55}h2{margin-top:2.4rem}
table{border-collapse:collapse;margin:.6rem 0 1.4rem;font-size:.95rem}th,td{padding:.3rem .6rem;border-bottom:1px solid #e6e9ee;text-align:left;vertical-align:top}
.verdict{background:#eef5f6;border-left:4px solid #1f7a8c;padding:.6rem 1rem}img{max-width:100%}figure{margin:1.2rem 0}figcaption{color:#4a5564;font-size:.92rem}
.ok{color:#1f7a4c;font-weight:600}.no{color:#b3402a;font-weight:600}.mid{color:#9a6a00;font-weight:600}'''
S = {'ok': '<span class="ok">agrees</span>', 'no': '<span class="no">does not agree</span>', 'mid': '<span class="mid">open</span>'}


def table(head, rows):
    return '<table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{S.get(c, c)}</td>' for c in r) + '</tr>' for r in rows) + '</tbody></table>'


def fig(f, text):
    assert (HERE / 'roles' / f).exists(), f
    return f'<figure><img src="roles/{f}" alt=""><figcaption>{text}</figcaption></figure>'


MAIN = [
    ('¹²B half-life (not a blind analysis)', '20.45 ± 0.21 ms', '20.20 ± 0.02 ms (evaluated)', 'ok', 'lifetime, ref_life'),
    ('²⁸Al half-life', '2.32 ± 0.33 min', '2.245 min', 'ok', 'lifetime'),
    ('⁸Li half-life', '0.86 ± 0.5 s', '0.839 s', 'ok', 'lifetime'),
    ('Activity of about 10 s, likely ¹⁶N', '7.4 ± 2.0 s', '7.13 s', 'ok', 'lifetime'),
    ('Beam axis from the capsule axis, towards D and A', '10.9 ± 1.7 and 7.0 ± 1.5 mm', 'tracks and arm rates agree', 'ok', 'ref_yield, geant'),
    ('Pairs in two chambers from the capsule axis', '146', '157.7 ± 13.1 (p = 0.45)', 'ok', 'redo'),
    ('The same at 109–150°', '9', '5.6; away from the capsule the model also gives too few (19 seen, 10.1 expected)', 'mid', 'redo'),
    ('¹²B decays in the capsule per nominal pulse', '970 ± 100', '494 (400–610)', 'no', 'ref_yield, protons'),
    ('Second tracks in chamber A after 25 ms, data / simulation', '1.24 ± 0.08', '1', 'no', 'geant, csecond'),
    ('Second tracks in chamber C after 25 ms, data / simulation', '1.32 ± 0.07', '1', 'no', 'geant, csecond'),
    ('Point-like tracks (absorbed X-rays), data / simulation, A', '0.40 ± 0.09', '1', 'no', 'geant'),
    ('Late triggers from outside the capsule', '16.1 ± 1.3 %', 'mostly ¹²B in the counters and near the chambers', 'mid', 'ref_yield, far'),
    ('Tracks more than 160 mm from the capsule', '1.3–1.9 %', '0.10 % (scattering in Geant4)', 'no', 'ref_yield'),
]
CH = [
    ('A', 'good', 'before 12 ms, correct for blocked channels. At 5–6 ms only 21 % of the tracks after a dedicated pulse lie on working channels, and 96 % after a parasitic pulse (run 145 only)'),
    ('B', 'for finding tracks and pairs', '62 of 272 h are usable, because the cathode was only charged by sparks. The angle scale is verified to about 10 %. Read <code>b_tanx</code> and <code>b_tany</code>'),
    ('C', 'good', 'as A, with a smaller effect (68 against 98 % at 5–6 ms)'),
    ('D', 'from 20 ms (single tracks), from 22 ms (rates)', 'The new pass of 18–30 ms is merged. At 20–21 ms in dedicated pulses, 7 % of the gated tracks have no wall signal (66 % before). Rates before 30 ms need the measured efficiency of D. Tracks before 20 ms are mostly not in the waveforms'),
]
OPEN = [
    ('¹²B: 1.97 times the prediction (68 %: 1.56–2.48)', 'The prediction uses the neutron flux corrected to 2026 (0.98 for fast neutrons, 0.96 for thermal ones). The proton number does not explain the excess. A heavier wrap, a larger cross section or a larger fast flux give the same result. The mass of the wrap is the largest error (12 %). A data sheet or a weight of the capsule would help most.'),
    ('Second tracks: 1.24 and 1.32 times the simulation', 'A wrap 1.6 times heavier gives 7 % more pairs where the data ask for 30 %. One common factor describes the shape as well as extra electrons from the air. The data therefore do not single out a material.'),
    ('Fewer X-ray points than simulated', 'The simulation with K X-rays makes 2.5 times too many point-like tracks in A. The second-track ratios scale this part to the data; without that they are about 1.18 and 1.27.'),
    ('Slow activity after the beam (half-life 107–186 min)', '⁴¹Ar is refuted (150 times too little). ⁵⁶Mn from about 1 % of manganese in the aluminium is a candidate, but its spectrum fits badly.'),
    ('Chamber D at 21–26 ms', '4 to 13 % fewer tracks than the working channels predict, in both pulse types. The measured efficiency contains this loss.'),
    ('B–D lines at one velocity setting', 'slope 0.90 ± 0.02. The data cannot decide the cause.'),
]
DEC = [
    'Answered: the ¹²B half-life is published as 20.45 ± 0.21 ms, "not blind". The ¹²B yield is not published as "cause open"; we investigate further.',
    'Answered: the chamber distance is 239.6 / 239.1 mm with an error of 0.7 mm, and the neutron flux is corrected (roles distance and protons).',
    'For Pierfrancesco after New Year: is there a data sheet or a weight for the carbon wrap of the capsule? The drawing says 0.9 mm.',
    'For Pierfrancesco after New Year: which aluminium alloys are the plates, posts, frames and the capsule? Less than 0.3 % manganese everywhere would exclude ⁵⁶Mn.',
]
html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>n_TOF X17 follow-up, round 2</title><style>{CSS}</style></head><body>
<h1>n_TOF X17 follow-up, round 2</h1><p><b>Absolute capsule numbers on this page (beam place, captures, ³He share, ¹²B yield, limits) are replaced by <a href="../holistic7/report.html">round 7</a> (30 December 2026).</b></p><p>27 December 2026. This page answers the open items of the wide check (<a href="../holistic/report.html">first round</a>). Referees repeated the main results with their own code.</p>
<div class="verdict"><p>After 25 ms the triggers are ¹²B decays and cosmic muons, and the decay time, the energy and the pairs between two chambers agree with this. Two numbers do not agree with the simulation:
the capsule makes about 2.0 times more ¹²B than predicted, and chambers A and C both see about 1.3 times more second tracks. We do not know the cause of either.
There is no sign of X17 and none was expected, because the data hold about 4·10⁻⁴ such events.</p></div>
<h2>Main results</h2>{table(('Quantity', 'Measured', 'Expected', 'Verdict', 'Source'), MAIN)}
{fig('lifetime/fig_b12_decay.png', 'Late triggers against the time since the flash, with the fit. The mean life in time alone is 29.70 ± 0.28 ms, and in energy and time 29.35 ± 0.35 ms.')}
{fig('geant/fig_second_tracks_final.png', 'Second tracks in the data against the ¹²B simulation. Both chambers lie above it at distances of 25 to 180 mm.')}
{fig('redo/fig_two_chambers.png', 'Pairs with one track in each of two chambers, for all six combinations, against the expected background.')}
{fig('syst/fig_pulls.png', 'All results that have a second measurement. Of the 38 independent ones, five differ by more than two standard deviations. The others have an rms of 0.92. Values are those before the last second-track numbers.')}
<h2>Which chamber can be used when</h2>{table(('Chamber', 'Status', 'Conditions'), CH)}
<p>The track tables <code>stage3_r5</code> are the default since 27 December. The results of this report were made with <code>stage3_r4</code>, which differs only in chamber D at 18–30 ms.</p>
{fig('dwave/fig_recovery_map.png', 'Chamber D: when each channel starts to work again after the flash.')}
<h2>Times before 12 ms</h2>
<p>After the flash, many readout channels are blocked for some milliseconds. The recovery time belongs to the channel, and it repeats from run to run. It becomes longer with more protons and with a higher voltage: in dedicated pulses, a typical x strip of chamber A needs 5.4 ms at 540 V and 14.9 ms at 560 V.</p>
{table(('Chamber and pulse type', '50 % of tracks on working channels', '95 %', 'Single tracks from', 'Corrected rates from'), [
 ('A, parasitic', '2.4 ms', '4.8 ms', '3 ms', '4 ms'), ('C, parasitic', '1.3 ms', '3.3 ms', '2 ms', '4 ms'),
 ('A, dedicated', '6.3 ms', '10.2 ms', '7 ms', '7 ms'), ('C, dedicated', '4.8 ms', '8.3 ms', '6 ms', '6 ms')])}
{fig('eblock/fig_acceptance.png', 'Share of tracks on working channels against time, for the average of the campaign.')}
{fig('eeff/fig_efficiency.png', 'Measured tracking efficiency relative to late tracks (made with the first channel table; the final one changes it by at most 0.011). Electrons that cross both chambers give the points.')}
{fig('ephys/fig_rate.png', 'Tracks per proton in dedicated pulses divided by those in parasitic pulses. After the corrections the ratio must be 1. It is within about 6 % from 8 ms.')}
<ul><li>At 3–12 ms, 77 % (A) and 65 % (C) of the capsule tracks are ¹²B electrons. The captures in the capsule agree with the simulation: 0.93 ± 0.21 (A) and 0.91 ± 0.19 (C). Therefore the early captures that the simulation misses happen outside the capsule. <b>Withdrawn on 29 December:</b> this comparison used a wrong efficiency. Data over Geant4 is 1.55 ± 0.27 at 5–12 ms (<a href="../holistic4/report.html">round 4</a>).</li>
<li>There is no excess of pairs. In A–C we see 20 and expect 23.1 ± 2.9.</li>
<li>94 % of the ³He captures happen before 12 ms. With them we expect only 0.015 internal pairs in one chamber. The reach for pairs does not change.</li>
<li>Below about 6 ms in dedicated pulses, A and C contain false tracks perpendicular to the chamber.</li>
<li>The new common-mode method does not find more real tracks in A. In C it finds 21 ± 9 % more at 4–8 ms in dedicated pulses, in one of twelve slices. A new pass is not worth it.</li></ul>
<h2>Errors found and corrected</h2><ul>
<li>Same-chamber pairs: the selection had lost four quality cuts. At all times together, A had 42,751 pairs and has 19,295 now, and C had 80,716 and has 17,580 now. After 12 ms the vertex pairs do not change, and after 25 ms the correlated fraction does not change.</li>
<li>Coincidence flag of arm A: 17 % of the late triggers were missed. The rebuilt flag finds all of them.</li>
<li>Rates of chamber B were 4.4 times too low for a few hours of 26 December, because all pulses were counted.</li>
<li>The predicted ¹²B number of the first round (860 per pulse) was too high, since it assumed a centred beam and no attenuation.</li>
<li>"Chamber A agrees with the simulation and C does not" was accidental. Two corrections were missing.</li>
<li>Expected two-chamber pairs: the first value, 147.1 ± 4.1, treated the common 25 % error of the ¹²B simulation as independent in each bin. At the measured beam place we expect 157.7 ± 13.1.</li></ul>
<h2>Open</h2>{table(('Question', 'What we know'), OPEN)}
<h2>Questions and answers</h2><ol>{''.join(f'<li>{d}</li>' for d in DEC)}</ol>
<h2>What this does not rule out</h2><p>The room, the holders and the B₄C disc are not in the simulation yet. The early captures, 270 per pulse against 27 simulated, were not studied in this round.
Tracks alone cannot separate the width of the beam from its position: a beam 1.2 times wider would move the offset to about (15, 10) mm.
The two-chamber model was changed twice after the first look, so its agreement is a consistency check and not a search result.</p></body></html>'''
(HERE / 'report.html').write_text(html); print(len(html))
