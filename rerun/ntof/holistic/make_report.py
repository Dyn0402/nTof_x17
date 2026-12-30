#!/usr/bin/env python3
"""make_report.py -- report.html of the wide check of the n_TOF data. Numbers come from tables/ where a table exists; the others are typed here from roles/<role>/FINDINGS.txt (named in the last
column of each table). The three follow-ups (second tracks, A-C pairs, missing source) are read from open.json."""
from pathlib import Path
import json
import pandas as pd
HERE = Path(__file__).resolve().parent
O = json.loads((HERE / 'open.json').read_text())
CSS = '''body{font-family:system-ui,sans-serif;max-width:62rem;margin:2rem auto;padding:0 1rem;color:#1b2430;line-height:1.55}h2{margin-top:2.4rem}table{border-collapse:collapse;margin:.6rem 0 1.4rem;font-size:.9rem;display:block;overflow-x:auto}
th,td{padding:.3rem .6rem;border-bottom:1px solid #e6e9ee;text-align:left;vertical-align:top}.verdict{background:#eef5f6;border-left:4px solid #1f7a8c;padding:.6rem 1rem}img{max-width:100%}figure{margin:1.2rem 0}figcaption{font-size:.92rem;color:#44505c}
.ok{color:#1f7a4c;font-weight:600}.no{color:#b3402a;font-weight:600}.mid{color:#9a6a00;font-weight:600}'''
S = {'ok': '<span class="ok">agrees</span>', 'no': '<span class="no">does not agree</span>', 'mid': '<span class="mid">partly</span>'}


def table(head, rows):
    return '<table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows) + '</tbody></table>'


def fig(f, text):
    assert (HERE / 'figures' / f).exists(), f
    return f'<figure><img src="figures/{f}" alt="{f[:-4]}"><figcaption>{text}</figcaption></figure>'


E = pd.read_csv(HERE / 'tables/edges_final.csv').query('kind == "plastic"').set_index('ch')
edge = lambda c: f'{E.loc[c, "T_mV"]:.0f} mV = {E.loc[c, "edge_MeV"]:.2f} ± {E.loc[c, "edge_MeV_err"]:.2f} MeV'
STORY = [
    ('Triggers recorded per beam pulse (bunch)', '88.4', '87.3, from the scintillator pulses and a model of the DAQ dead time', 'ok', 'trigger'),
    ('Lifetime of the late triggers', '29.7 ± 0.2 ± 0.5 ms', '29.14 ms (¹²B)', 'ok', 'yields'),
    ('¹²B triggers per nominal pulse, from the capsule', '79 ± 5', '76 ± 35 % (cross section and flux)', 'ok', 'yields'),
    ('¹²B with the B₄C target, relative to the capsule', '0.31 ± 0.03', '0.33, from the mass of carbon', 'ok', 'yields'),
    ('Energy spectrum of the late triggers', 'all 8 plastic bars', '¹²B simulation, χ² per degree of freedom 0.5 to 1.1', 'ok', 'calo'),
    ('Rate per proton, intense against weak pulses', '0.985 to 1.005', '1', 'ok', 'yields'),
    ('²⁸Al activity in the wall counts', '7.2 ± 0.4 Hz per pulse', '9.6 Hz ± 20 % (Geant4)', 'mid', 'simroom'),
    ('Gas charge against the electron energy', 'rises by 3–4 % from 4 to 9.5 MeV', 'the Heed simulation, within about 1 %', 'ok', 'dedx'),
    ('Triggers above 13.4 MeV, 1.5–20 ms', '0.0025 ± 0.0022 per pulse', 'only cosmic muons', 'ok', 'calo'),
    ('Late second tracks in one chamber, without X-rays', '1.01 ± 0.08 (A), 1.37 ± 0.12 (C)', '1 (¹²B simulation)', 'mid', 'digi, close'),
    ('Late tracks that do not point at the capsule', '5.4 to 6.4 %', '0.7 to 0.9 % for ¹²B in the capsule', 'mid', 'tracks'),
    ('Signals from hydrogen captures in the plastics, 1–20 ms', '3.3 times Geant4', '1', 'no', 'early'),
    ('Capture triggers per nominal pulse', 'about 270', '28 ± 2 (Geant4 with the hall)', 'no', 'yields'),
]


def main():
    o = O
    h = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A wide check of the n_TOF data</title><style>{CSS}</style></head><body>
<h1>A wide check of the n_TOF data: what we understand and what we do not</h1><p><b>Absolute numbers of the capsule and every comparison with Geant4 on this page are superseded: see <a href="../holistic7/report.html">round 7</a> (30 December 2026).</b></p><p>2026-12-25 and 26. Production runs 79 to 162, pass 2.</p>
<div class="verdict"><p><b>After 25 ms we understand what we measure.</b> The triggers are electrons from ¹²B decay and cosmic muons. Their rate, lifetime, energy spectrum and dependence on the target agree with what we expect.</p>
<p><b>Before 20 ms we do not understand the rate.</b> We record about ten times more neutron-capture triggers than Geant4 predicts. {o['source_verdict']}</p>
<p><b>The X17 is out of reach with this data set.</b> While the DAQ was live, the ³He made about 4 internal pairs (e⁺e⁻ from ordinary decays) and about 0.05 X17. After the acceptance of the detector, about 0.05 internal pairs and 0.0004 X17 remain. We see no signal, and we expect none.</p>
<p><b>The extra second tracks.</b> {o['second_verdict']}</p></div>
<h2>1. Data against expectation</h2>
<p>A nominal pulse is 7 × 10¹² protons. The last column names the folder in <code>roles/</code> with the full account.</p>
{table(['quantity', 'data', 'expectation', '', 'role'], [(a, b, c, S[s], r) for a, b, c, s, r in STORY])}
{fig('yields_time_spectrum.png', 'Trigger rate against the time after the flash, with the parts that we fit: ¹²B, captures and cosmic muons. These triggers are made from the scintillator pulses, so they have no DAQ dead time. The ¹²B and the cosmic part agree with the expectation. The capture part is about ten times larger than Geant4.')}
{fig('yields_configurations.png', 'The same triggers with other targets. Without a target, the captures fall to 0.13 and the ¹²B to 0.15 of the production value. The source of the early triggers therefore needs the capsule.')}
{fig('calo_b12_spectrum.png', 'Energy in the eight plastic bars after 40 ms, against the ¹²B simulation. The spectra agree over three decades. ¹²B therefore calibrates the plastics in the beam to about 5 %.')}
{fig('trigger_prediction.png', 'Triggers predicted from the scintillator pulses against the triggers that DREAM recorded, for 5632 bunches. The prediction uses only the flash time and the dead time of the DAQ.')}
<h2>2. What does not agree yet</h2>
<h3>The early captures</h3><p>{o['source']}</p>
{fig('simroom_configs.png', 'Capture triggers per pulse for three targets. Black: data. Blue: Geant4 with the hall. Orange: with an unknown absorber near the counters, scaled to agree for ³He. The B₄C disc probably covered only a part of the beam, so its prediction is not reliable.')}
{fig('early_singles.png', 'All signals in the plastic bars at 1–20 ms, against Geant4. The step just below 2 MeV comes from captures on hydrogen. Right: the ratio against time. The first points are too high because this simulation stops at 2 eV.')}
{fig('simroom_al28.png', 'Signals from the decay of ²⁸Al, which slow neutrons make in the aluminium. The data are at or below the prediction.')}
{fig('early_ratio_energy.png', 'Early rates relative to ³He, against the neutron energy, with simple curves. None of the curves describes the data alone.')}
{fig('trigger_source.png', 'Three properties of the early triggers without a track (squares), against simulated sources (circles). Left: the time between wall and plastic, which tells if the particle goes outward. Middle: the share where wall group and plastic bar do not lie on one line. Right: the share with a large wall signal.')}
{fig('trigger_trackfraction.png', 'Share of the triggers with a track, against time. A mixture of ¹²B and captures in the material around the arms predicts it within 0.03 from 9 to 30 ms, without a fitted parameter. Only the rate of these captures is not explained.')}
<h3>Second tracks in one chamber</h3><p>{o['second']}</p>
{fig('digi_second_tracks.png', 'Distance between the two tracks of late events, for the data and for the ¹²B simulation. The unrelated tracks (dashed) are subtracted from the data. Right: the ratio of the totals, before and now.')}
{fig('close_display_sheet.png', 'Events with two tracks. Each event has an x and a y view, and the darkness is the charge. The first row shows an electron with an X-ray, which is a short column of charge without a slope. The lines are the fitted tracks.')}
{fig('close_blob_spectrum.png', 'Energy of the point-like second tracks. The energy scale comes from single tracks and was not adjusted before the fit.')}
{fig('close_separation_classes.png', 'The distance between the two tracks again, with all pairs (open) and without the point-like ones (full). In A the data then follow the simulation. In C they stay above it.')}
<h3>Pairs between chambers A and C</h3><p>{o['ac']}</p>
{fig('acscat_opening_angle.png', 'Opening angle between the tracks in A and C, for three time windows. Grey: unrelated tracks. Blue: single electrons that cross both chambers. The shaded range is 109–150°.')}
<h3>Late tracks that miss the capsule</h3><p>About 15 % of the late ¹²B does not come from the capsule. Two independent measurements give this number: the runs without a target (15 ± 2 %) and the events that cross two arms (14 ± 2 %). The likely source is ¹²B made in our own scintillators, because the plastic also contains carbon. We have not settled whether it is born mostly in the walls or in the plastic bars.</p>
{fig('trigger_multiarm.png', 'Left: triggers in two arms. Right: time difference between walls A and C. There are two peaks, one for each direction, so these are single particles that cross the detector. Two particles from the capsule would arrive at the same time (dotted line). Their share is below 7 % (95 % confidence).')}
<h2>3. Problems found in the data</h2>
{table(['problem', 'size', 'status'], [
 ('The scintillator export that several analyses read was incomplete', '9 % of the triggers missing in 25 sampled sub-runs', '<b>Fixed.</b> The complete export is now read by default (<code>paths.slim_dir</code>). Older results are not re-run.'),
 ('Plastic bars of arm C were mirrored in the Geant4 comparison', 'bars 1 and 2 exchanged', '<b>Fixed</b> in <code>wall_plastic.py</code>. Its old outputs must be made again.'),
 ('Top and bottom of SiPM wall D are exchanged in the documentation', 'arm D', '<b>Fixed</b> in the README.'),
 ('The coincidence flag of arm A misses real triggers', '17 % of the late A tracks', 'Arm A is 13–23 ns early and the window is ± 25 ns. New times exist. The flag itself is not changed.'),
 ('Triggers without any Micromegas hit are lost before stage 1', f'291,328; 3.7–4.1 % after 30 ms', 'Add them to every denominator after 20 ms (<code>zero.parquet</code>).'),
 ('Trigger thresholds were too low and equal for all arms', f'A1 {edge("A1")}; B1 {edge("B1")}', 'Use <code>tables/edges_final.csv</code>.'),
 ('Chamber D makes false tracks before 26 ms', 'groups of channels oscillate with a period of about 300 ns', 'Not used before 26 ms until it is repaired.'),
 ('Chamber B: the drift field is only refreshed every ~20 minutes', 'track fraction falls from 0.29 to 0.08 in each cycle', 'Known now as a function of time. B can be used shortly after a recharge.'),
 ('One bad acquisition of chamber A', '<code>260810_04H59_010</code> (run 162), track fraction 0.20 instead of 0.71', 'To decide: remove it.'),
 ('Wall D group 4 lost a contact', 'threshold up by about 30 % in runs 135 and 141', 'Exclude or correct in these runs.'),
 ('Scintillator gain drops after the flash', '5–7 % on the walls and 13 % on plastic B1 at 1.2–3 ms', 'Gone after 8 ms.')])}
{fig('tracks_B_since_spark.png', 'Chamber B against the time since the last recharge of its drift electrode. Left: the share of B triggers with a track. Right: the time over which the charge arrives. Both fall as the electrode loses its charge, and they come back at the next recharge.')}
{fig('scint_turnon.png', 'Trigger thresholds of the plastics and the walls. The dotted lines are the values used so far.')}
{fig('tracks_D_junk.png', 'Tracks of chamber D without a wall signal, 14–24 ms. They sit on fixed groups of channels, so they are not particles.')}
<h2>4. What can be improved</h2>
<ul><li><b>Arrival time of a track.</b> The start of the charge column gives a resolution of 38 ns (A) and 59 ns (C). Now it is 116 and 169 ns. This separates random second tracks from real ones.</li>
<li><b>Gas gain.</b> A map and a correction for pressure, temperature and the flash bring the width of the charge distribution to 0.36 (A) and 0.375 (C). Pure ionisation gives 0.33 to 0.35.</li>
<li><b>One or two particles from the charge.</b> With this correction, the charge finds 72 % (A) and 83 % (C) of simulated overlapping pairs at 10 % mistag. We had 40 %. Real pairs are so rare that only 3 % of the events selected in this way would be pairs. It is therefore good for averages and not for selecting events.</li>
<li><b>Curvature in the gas.</b> This does not work for our electrons. At 5 MeV the track bends by 0.1 mm, and we measure the bend to 0.25–0.4 mm. The energy becomes visible only below about 1 MeV, and these electrons do not trigger.</li>
<li><b>X-ray points.</b> They can be flagged from the shape of their charge in time. They must not count as tracks. Their known energies can also calibrate the gas gain in the late data itself.</li>
<li><b>Liquid scintillators.</b> They see 0–4 % of the late electrons, where the simulation has 20–25 % entering them. We cannot use them.</li></ul>
{fig('match_time_estimator.png', 'Arrival time of tracks that are known to be in time, with the present method and with the start of the charge column.')}
{fig('dedx_bend.png', 'True bend of an electron track in the gas (line) and the error of the measured bend (points).')}
<h2>5. What this does not rule out</h2><ul>
<li>The absolute ¹²B rate is predicted to only 35 %, so its agreement is not a precise test.</li>
<li>The expected number of X17 uses published ratios for thermal neutrons. A new process with a much larger rate is limited only by our data, and we have not turned this into a limit.</li>
<li>{o['not_ruled_out']}</li>
<li>In C, 1.4 times more second tracks than expected could still be a real effect or a wrong normalisation.</li>
<li>We found no new kind of track in A and C. Rare short tracks from heavy ions could still be hidden.</li>
<li>The yields per proton rise by 4 to 7 % over the campaign. A gain change explains 1 to 2 %. We do not know the rest.</li></ul>
<h2>6. What we do next</h2><p>Dylan decided these points on 2026-12-26. The plan is in <code>PLAN_NEXT.md</code>.</p><ol>{''.join(f'<li>{x}</li>' for x in o['decisions'])}</ol>
</body></html>'''
    (HERE / 'report.html').write_text(h)


if __name__ == '__main__':
    main()
