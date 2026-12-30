#!/usr/bin/env python3
"""Build the HTML report of the gamma-flash study.

Writes <out>/report.html and copies the figures it shows to <out>/figures/, so the report works from disk, from the
DAQ page's Analysis tab (relative links) or copied elsewhere. Numbers come from the tables of the sub-studies;
re-run after any of them changes.

    .venv/bin/python ntof_gamma_flash/synthesis/time_profile.py
    .venv/bin/python ntof_gamma_flash/synthesis/budget.py
    .venv/bin/python ntof_gamma_flash/make_report.py [--out DIR]

Default output: $WORK_DATA/nTof_x17/gamma_flash/report/ (falls back to ntof_gamma_flash/report_out/).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import html
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash'
FIGSRC = WORK / 'out'


def J(rel):
    return json.load(open(HERE / rel))


def sci(x, nd=1):
    """3.5e7 -> '3.5 × 10⁷'."""
    if x == 0:
        return '0'
    e = int(f'{x:e}'.split('e')[1])
    m = x / 10 ** e
    sup = str(e).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
    return f'{m:.{nd}f} × 10{sup}'


def load_numbers():
    n = {}
    b = J('synthesis/results/budget.json')
    n['G_A'] = b['measured']['A']['G']; n['G_C'] = b['measured']['C']['G']
    n['Ne_A'] = b['measured']['A']['primary_e']; n['Ne_C'] = b['measured']['C']['primary_e']
    n['Ne_A_notarget'], n['Ne_A_notarget_lo'], n['Ne_A_notarget_hi'] = b['measured']['A_no_target']
    p = b['predicted']
    n['cap'] = p['capsule_inbeam_neutrons']; n['air'] = p['air_inbeam_neutrons_no_hall']
    n['hall_s'] = p['hall_field_scaled']; n['hall_a'] = p['hall_field_abs']
    n['hall'] = b['hall']
    n['phot'] = b['inbeam_photons_capsule']['electrons_upper']
    n['direct'] = b['direct']
    t = J('synthesis/results/time_profile.json')
    n['tp'] = t
    rows = list(csv.DictReader(open(HERE / 'charge_configs/results/comparison_ratios_combined.csv')))
    n['ratios'] = {}
    for r in rows:
        key = (r['comparison'], r['cfg'])
        n['ratios'][key] = (float(r['ratio']), float(r['ratio_lo']), float(r['ratio_hi']))
    n['sag'] = J('gain_recovery/results/sag_fit.json')
    n['fl'] = J('strip_waveform/results/fluct_summary.json')
    n['tim'] = J('strip_waveform/results/timing_224709.json')
    n['shape'] = J('strip_waveform/results/shape_fit_rho4_self_gamma.json')
    ps = HERE / 'g4/results/hall_ps_summary.json'
    n['hall_ps'] = json.load(open(ps)) if ps.exists() else None
    return n


def ratio(n, comp, cfg_start):
    for (c, cfg), v in n['ratios'].items():
        if c == comp and cfg.startswith(cfg_start):
            return v
    raise KeyError((comp, cfg_start))


CSS = """
:root{--ink:#1c2430;--mute:#5d6b7a;--line:#d9dee5;--bg:#ffffff;--soft:#f5f7fa;--acc:#2a78d6;--warn:#b4541a}
@media (prefers-color-scheme:dark){:root{--ink:#e6e9ee;--mute:#9aa7b5;--line:#39424d;--bg:#15191f;--soft:#1d232b;--acc:#3987e5;--warn:#e0915a}
 img{background:#fff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:1.7rem;line-height:1.25;margin:0 0 6px}h2{font-size:1.3rem;margin:44px 0 10px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:1.05rem;margin:26px 0 6px}p{margin:10px 0}.sub{color:var(--mute);margin:0 0 18px}
.verdict{background:var(--soft);border-left:4px solid var(--acc);padding:14px 18px;margin:18px 0;border-radius:4px}
.verdict p{margin:8px 0}.open{border-left-color:var(--warn)}
table{border-collapse:collapse;margin:14px 0;font-size:.94rem;display:block;overflow-x:auto;max-width:100%}
th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}th{color:var(--mute);font-weight:600}
td.n{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
figure{margin:20px 0}figure img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:4px}
figcaption{color:var(--mute);font-size:.92rem;margin-top:6px}
code{background:var(--soft);padding:1px 5px;border-radius:3px;font-size:.9em}
ul{padding-left:22px}li{margin:5px 0}.toc a{color:var(--acc);text-decoration:none}.toc li{margin:2px 0}
"""


class Doc:
    def __init__(self, out: Path):
        self.out = out
        self.parts = []
        self.figs = []
        self.nfig = 0
        self.toc = []

    def add(self, s):
        self.parts.append(s)

    def h2(self, ident, title):
        self.toc.append((ident, title))
        self.add(f'<h2 id="{ident}">{html.escape(title)}</h2>')

    def p(self, *paras):
        for s in paras:
            self.add(f'<p>{s}</p>')

    def ul(self, items):
        self.add('<ul>' + ''.join(f'<li>{i}</li>' for i in items) + '</ul>')

    def table(self, head, rows, num_cols=()):
        h = ''.join(f'<th>{c}</th>' for c in head)
        body = ''
        for r in rows:
            body += '<tr>' + ''.join(f'<td class="n">{c}</td>' if i in num_cols else f'<td>{c}</td>'
                                     for i, c in enumerate(r)) + '</tr>'
        self.add(f'<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>')

    def fig(self, src_rel, caption):
        """Copy a figure from $WORK_DATA/.../out/ and reference it with a relative link. Returns the figure number."""
        src = FIGSRC / src_rel
        self.nfig += 1
        name = src_rel.replace('/', '__')
        if src.exists():
            (self.out / 'figures').mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, self.out / 'figures' / name)
            self.add(f'<figure><a href="figures/{name}"><img src="figures/{name}" alt=""></a>'
                     f'<figcaption><b>Figure {self.nfig}.</b> {caption}</figcaption></figure>')
        else:
            self.add(f'<p><i>Figure {self.nfig} is missing ({html.escape(src_rel)}).</i></p>')
        return self.nfig

    def render(self, title, sub):
        toc = '<ul class="toc">' + ''.join(f'<li><a href="#{i}">{html.escape(t)}</a></li>' for i, t in self.toc) + '</ul>'
        body = '\n'.join(self.parts).replace('<!--TOC-->', toc)
        return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
                f'<style>{CSS}</style></head><body><main><h1>{html.escape(title)}</h1><p class="sub">{sub}</p>'
                f'{body}</main></body></html>')


def build(out: Path):
    n = load_numbers()
    d = Doc(out)
    r_target = ratio(n, 'a_target_vs_none_95_5', '3He')
    r_pb = ratio(n, 'b_pb_filter', 'Pb in')
    r_b4c = ratio(n, 'c_b4c_vs_3he', 'B4C')
    r_lead = ratio(n, 'd_lead_removal', 'lead removed')
    tp = n['tp']
    meas_t = tp['measured_rho4_self_gamma']
    dr = n['direct']; sc = dr['scale']
    cap_a, cap_s = dr['capsule']['A_abs'], dr['capsule']['A_abs'] * sc     # predicted, capsule in the beam
    non_a, non_s = dr['none']['A_abs'], dr['none']['A_abs'] * sc           # predicted, no target
    add_s = cap_s - non_s                                                   # what the capsule adds, scaled
    sagA = n['sag']['A']
    fl = n['fl']
    mip = 260.0
    hp = n['hall_ps']

    # ------------------------------------------------------------------ answer
    d.add('<div class="verdict">')
    d.p('<b>The answer.</b> The charge of the flash is deposited by charged particles, as suspected. The charged '
        'particles do not come from the spallation target. They are protons and heavier fragments that <b>fast '
        'neutrons of about 10 MeV to a few hundred MeV</b> knock out of material close to the chambers: the capsule '
        'in the beam, the walls of the last collimator and the floor plug below the setup, the air, and the boards '
        'and frames of the chambers themselves. The photons of the γ-flash deposit less than 2 % of the charge. The name '
        '"γ-flash" describes when the burst happens. It does not describe what makes the charge in our chambers.',
        f'In numbers: one dedicated pulse deposits about <b>{sci(n["Ne_A"])} primary electrons</b> in the gas of '
        f'chamber A (about 0.8 GeV, the ionisation of about {n["Ne_A"] / mip / 1e5:.1f} × 10⁵ muons crossing the '
        f'gap). The gas gain of {n["G_A"] / 1e4:.1f} × 10⁴ turns this into about 130 nC of avalanche charge in about '
        'one microsecond. Each readout channel receives about 110 pC, which is 180 times the range of the DREAM '
        'input stage. The input stage can only remove charge at tens of nA, so the channel is blind for '
        'milliseconds. The charge that sits on the resistive anode lowers the gain by a few percent for tens of '
        'milliseconds.',
        'How well this is established: three independent observations point to fast neutrons (the arrival time, '
        'the size of the individual deposits, and the effect of 20 mm of lead in the beam). A simulation that starts '
        "from n_TOF's own FLUKA files and follows the particles through the last collimator, the hall and our setup "
        f'predicts {sci(cap_s)} to {sci(cap_a)} primary electrons with the capsule in the beam, against '
        f'{sci(n["Ne_A"])} measured, and {sci(non_s)} to {sci(non_a)} with no target, against '
        f'{sci(n["Ne_A_notarget"])} measured. The two numbers of each prediction are two normalisations of the '
        'neutron flux. The simulation gives about half of the measured charge with the capsule. It reproduces what '
        'the capsule adds. It is short by a factor of about 3 for the part that needs no target, and it predicts a fall of the charge with height that the data do not '
        'show. These two points are open.')
    d.add('</div>')

    d.p('<b>Corrected on 28 December 2026.</b> One run of the FLUKA simulation has 100,000 protons, not 50,000. The numbers '
        'with the FLUKA normalisation were 2 times too high until then.')
    d.add('<!--TOC-->')

    # ------------------------------------------------------------------ headline numbers
    d.h2('numbers', 'Headline numbers')
    d.p('All numbers are for one dedicated proton pulse (8.5 × 10¹² protons) at the production settings (chamber A: '
        'drift 700 V, resist 540 V, Ar/iC₄H₁₀ 90/10), unless stated. A parasitic pulse has half the protons and gives '
        'half the charge.')
    d.table(['quantity', 'value', 'from'], [
        ['HV supply charge per pulse, chamber A / C', '170 nC / 121 nC', 'HV supply current (run_158, 7.1 × 10¹² protons per pulse, scaled to 8.5 × 10¹²)'],
        ['Avalanche charge per pulse, chamber A / C', '129 nC / 90 nC', 'supply charge divided by 1.32 / 1.34 (± 0.15), see part 1'],
        ['Gas gain, A at 540 V / C at 525 V',
         f'{n["G_A"] / 1e4:.1f} × 10⁴ / {n["G_C"] / 1e4:.1f} × 10⁴ (+35 % / −25 %)', 'cosmic muons, run_149'],
        ['Primary electrons per pulse, A / C', f'{sci(n["Ne_A"])} / {sci(n["Ne_C"])}', 'charge divided by gain'],
        ['Same, with no target in the beam (A)',
         f'{sci(n["Ne_A_notarget"])} ({sci(n["Ne_A_notarget_lo"])} to {sci(n["Ne_A_notarget_hi"])})',
         f'target-in / target-out ratio {r_target[0]:.2f}'],
        ['Charge deposited in the first 40 ns (photons and the fastest neutrons)', 'below 2 % (simulation: 15 %)', '1 GS/s strip pulse, no cable enters'],
        ['Fraction at 50–400 ns (neutrons of 200 to 10 MeV)', f'{meas_t["50_400"] * 100:.0f} %', '1 GS/s strip pulse'],
        ['Delay from the first charge to half of the early pulse height', '110 ± 3 ns (simulation: 85 ns)', 'strip pulse, no cable enters'],
        ['Size of one deposit on a strip', 'about 2 × 10³ to 9 × 10³ electrons',
         'pulse-to-pulse fluctuations'],
        ['Number of deposits on one strip', f'{fl["N_eff_ded_low"][0]:.0f} ± {fl["N_eff_ded_low"][1]:.0f} '
         f'(dedicated), {fl["N_eff_par_low"][0]:.0f} ± {fl["N_eff_par_low"][1]:.0f} (parasitic)',
         'pulse-to-pulse fluctuations'],
        ['Charge profile across chamber A', 'flat: 9 % rms along x, 6 % along y', 'DREAM at low gain, run_6'],
        ['20 mm Pb in the beam', f'× {r_pb[0]:.2f} ({r_pb[1]:.2f}–{r_pb[2]:.2f})', 'supply current, runs 44–49'],
        ['Lead shielding removed on 4 August', f'× {r_lead[0]:.3f} ({r_lead[1]:.2f}–{r_lead[2]:.2f})',
         'supply current, runs 130–139'],
        ['Charge per readout channel', 'about 120 pC, against a range of 0.6 pC', 'charge × 0.85 × ½ / 512'],
        ['Blind time of the DREAM channels (A)', '4 ms after a parasitic pulse, 10 ms after a dedicated pulse',
         'track charge against time'],
        ['Gain after a dedicated pulse relative to a parasitic pulse, at 12 ms', 'A 0.946 ± 0.006, C 0.973 ± 0.006',
         'track charge'],
    ])

    # ------------------------------------------------------------------ what was done
    d.h2('method', 'What was compared')
    d.p('The detectors are gone, so every statement comes from data we already have, from simulation and from the '
        'literature. The study has nine parts. Each part has its own directory in '
        '<code>ntof_gamma_flash/</code> with a <code>FINDINGS.md</code> that gives its numbers, its assumptions '
        'and what it does not establish.')
    d.table(['part', 'data or tool', 'what it gives'], [
        ['<code>abs_gain</code>', 'cosmic muons in run_149 (raw readout, no zero suppression) and Heed',
         'the absolute gas gain, which converts avalanche charge into primary electrons'],
        ['<code>strip_waveform</code>', 'one strip of chamber A on the n_TOF digitiser at 1 GS/s, with no '
         'preamplifier (run 224709, 25 voltage settings; July runs 224302, 224325, 224327)',
         'when the charge is deposited, and how large the individual deposits are'],
        ['<code>dream_lowgain</code>', 'DREAM triggered on the flash while the resist voltage was lowered from 535 '
         'to 225 V (run_6, no target), and the 0 V runs',
         'the flash without saturation: charge against voltage, profile across the strips, pickup'],
        ['<code>charge_configs</code>', 'HV supply current of all 160 runs',
         'how the charge changes with the target, with 20 mm Pb in the beam, and with the lead shielding'],
        ['<code>gain_recovery</code>', '46.7 M tracks of n_TOF pass 1 with the intensity of their pulse',
         'the gain and the readout against the time since the flash'],
        ['<code>source_terms</code>', "n_TOF's FLUKA simulation of the target (5.6 × 10⁷ protons)",
         'what is in the beam at 19.5 m: species, energy, arrival time'],
        ['<code>g4</code>', 'Geant4 model of our setup (<code>MX17_Full_Geant</code>, branch '
         '<code>gamma-flash</code>)', 'primary electrons in a chamber per photon, neutron or charged particle'],
        ['<code>hall_g4</code>', "Geant4 model of the last collimator, the floor and the hall, from n_TOF's FLUKA "
         'geometry', 'the prompt field outside the beam at the chambers, and where it is made'],
        ['<code>synthesis</code>', 'the tables of the parts above', 'the charge budget and the timing comparison'],
    ])

    # ------------------------------------------------------------------ 1 how much
    d.h2('charge', '1. How much charge the flash deposits')
    d.p('The HV supply delivers 170 nC to chamber A and 121 nC to chamber C per dedicated pulse. At the working voltages this '
        'current grows faster than the gas gain and is about 1.3 ± 0.15 times the avalanche charge, which is therefore 129 nC '
        'and 90 nC. (Corrected on 30 December 2026: until then we used 142 nC and 99 nC, which belong to pulses of '
        '7.1 × 10¹² protons, and no factor for the current.) To know what happens in the gas we need the number of primary '
        'electrons, which is this charge divided by the gas gain. The repository had no absolute gain, so we measured '
        'it.',
        'Run_149 is a cosmic run at the production voltages that was read out without zero suppression. For each '
        'clean muon track we sum the area of the raw waveforms of all strips near the track, in both views. We '
        'convert the area to charge with the nominal DREAM calibration (600 fC range, 180 ns peaking). We divide by '
        'the number of primary electrons that a cosmic muon makes in the gap, which Heed gives as about 260.')
    f1 = d.fig('abs_gain/charge_vs_heed.png',
               'Charge of single cosmic muons on the readout (blue) for chambers A, C and D, compared with the Heed '
               'prediction of the primary ionisation multiplied by one gain factor (orange). The shapes agree, so one '
               'number describes the gain.')
    d.p(f'Figure {f1} shows the result. The gain is {n["G_A"] / 1e4:.1f} × 10⁴ in chamber A at 540 V and '
        f'{n["G_C"] / 1e4:.1f} × 10⁴ in chamber C at 525 V. The uncertainty is about +35 % / −25 %. The largest '
        'parts are the DREAM charge scale, which was never calibrated with a pulser (±15 %), and the fraction of the '
        'avalanche charge that the pads collect (taken as 85 %). This gain is 2.5 to 8 times higher than the value '
        'we had assumed until now.',
        f'The flash therefore deposits {sci(n["Ne_A"])} primary electrons in chamber A per dedicated pulse, and '
        f'{sci(n["Ne_C"])} in chamber C. In chamber A this is about 0.8 GeV deposited in 7 g of gas. A muon that '
        f'crosses the gap leaves about 260 electrons, so the flash equals about {n["Ne_A"] / mip / 1e5:.1f} × 10⁵ '
        'muons crossing the chamber at once.')
    f2 = d.fig('dream_lowgain/gain_curve_A.png',
               'Chamber A read by DREAM on the flash while the resist voltage is lowered (run_6, no target in the '
               'beam). Left: mean charge per channel. The channels saturate above about 450 V. Right: the charge '
               'after the pickup is subtracted, on a logarithmic scale. It falls as one exponential with an '
               'e-folding of 34 V until it reaches the pickup level at about 285 V.')
    d.p(f'A second route gives the same number. In run_6 the resist voltage was lowered in steps of 10 V until the '
        f'DREAM channels no longer saturate. Figure {f2} shows the charge per channel of chamber A against the '
        'voltage. The charge falls as a single exponential and reaches the pickup level near 285 V, so a plateau at '
        'gain 1 is not visible. With the shape of the Garfield gain curve, the extrapolation to gain 1 gives '
        '1.6–2.2 × 10⁷ primary electrons per chamber. Run_6 had no target in the beam. The supply-current number '
        f'divided by the measured effect of the target is {sci(n["Ne_A_notarget"])}. The two routes agree.',
        'We also checked that dividing by the gain is allowed. The flash charge rises with the resist voltage by a '
        'factor e every 20 V (run_57). The muon charge rises by a factor e every 22 V (bench). The flash charge '
        'therefore follows the gain.')

    # ------------------------------------------------------------------ 2 when
    d.h2('timing', '2. When the charge is deposited')
    d.p('A photon from the target reaches the setup 65 ns after the protons hit. A neutron needs longer: 35 ns more '
        'at 300 MeV, 86 ns at 100 MeV, 260 ns at 20 MeV, 380 ns at 10 MeV and 1.35 µs at 1 MeV. The time at which '
        'the charge is deposited therefore tells photons from neutrons, and it gives the neutron energy.',
        'For run 224709 one strip of chamber A was connected directly to the n_TOF digitiser (1 GS/s, 50 Ω, no '
        'preamplifier), so the strip current is recorded without saturation. Electrons made at the cathode need '
        'about 0.8 µs to drift to the mesh. The pulse is therefore the deposition-time profile smeared by a box of '
        '0.8 µs, and its leading edge follows the deposition directly.')
    f3 = d.fig('strip_waveform/timing_leading_edge.png',
               'Left: leading edge of the mean strip pulse at five resist voltages, together with the γ-flash seen '
               'by a liquid scintillator, a plastic scintillator and a wall, on the same clock (time relative to the '
               'proton pick-up). Right: start time of the strip pulse for single bunches; the vertical lines are the '
               'scintillator edges.')
    d.p(f'Figure {f3} shows the leading edge. The first charge on the strip appears 11 to 18 ns after the edge of the '
        'γ-flash in the liquid scintillators and the walls. We have no cable map, so this comparison is good to '
        'about ±50 ns. It shows that the pulse starts with the photons and not hundreds of ns later.',
        'The second observation needs no cable. The first charge is small. The pulse then reaches half of its '
        'early height <b>110 ± 3 ns after the first charge</b>, and this delay is the same at drift voltages of '
        '500, 600 and 700 V, so the delay is not a drift time. The pulse is the running sum of the deposited '
        'charge, so this is the time at which half of the early charge has been deposited. Over 19.5 m, a delay of '
        '110 ns corresponds to neutrons of about 70 MeV. The full simulation described in section 6 gives '
        f'{tp["direct_capsule"]["t_half_of_first_400ns"]:.0f} ns for the same quantity.')
    f4 = d.fig('synthesis/time_profile_vs_inbeam_neutrons.png',
               'Fraction of the charge deposited per unit time. Black: measured on the strip (thin lines: other '
               'variants of the fit). Dashed: the full simulation (field of the hall and particles in the beam, all '
               'species), with the capsule (red) and with no target (blue). Faint solid lines: neutrons in the beam '
               'only, from the evaluated EAR2 flux. The top axis gives the neutron energy that has each delay. '
               'Left: linear, first microsecond. Right: logarithmic.')
    c = tp['direct_capsule']['fractions']
    d.p(f'A fit of all 50 mean pulses gives the deposition-time profile. Figure {f4} compares the profile with the '
        'simulation. The table gives the fractions. Time zero of the measurement is the start of the γ-flash in the '
        'scintillators, which is known to about ±50 ns.')
    d.table(['time after the first photons', 'neutron energy with this delay', 'measured', 'full simulation, capsule in the beam'], [
        ['−60 to 50 ns', 'photons, and neutrons above 200 MeV', 'below 1 %', f'{c["-60_50"] * 100:.0f} %'],
        ['50 to 400 ns', '200 to 10 MeV', f'{meas_t["50_400"] * 100:.0f} %', f'{c["50_400"] * 100:.0f} %'],
        ['0.4 to 1.5 µs', '10 to 0.8 MeV', f'{meas_t["400_1500"] * 100:.0f} %', f'{c["400_1500"] * 100:.0f} %'],
        ['above 1.5 µs', 'below 0.8 MeV', f'{meas_t["1500_18000"] * 100:.0f} %', f'{c["1500_18000"] * 100:.0f} %'],
    ], num_cols=(2, 3))
    d.p('About 70 % of the charge arrives at 50 to 400 ns, where neutrons of 10 to 200 MeV arrive. The measured '
        'profile has the width of the simulated one, the same tail, and the same bump at 1 to 2 µs, which is where '
        'neutrons of about 1 MeV arrive.',
        'The first 50 ns differ, and the leading edge of the strip pulse shows this without the fit and without any '
        'cable. The height of the pulse at a given time is the running sum of the charge deposited until then. The '
        'pulse reaches 2 % of its maximum 41 ns after its own first charge, 10 % after 72 ns and 20 % after 91 ns. '
        'The photons arrive within a few ns of each other. Therefore <b>the photons deposit less than 2 % of the '
        'charge</b> of the first microsecond (the fit gives 0.2 to 0.7 %). In the simulation with the capsule, 6 % '
        'is deposited in the first 10 ns, which is the photons in the beam that hit the capsule, 10 % in the first '
        '30 ns and 20 % in the first 50 ns. The simulation therefore has too much charge from the photons and from '
        'the fastest neutrons (above about 200 MeV), and its leading edge is about 40 ns earlier than the measured '
        'one. The number of photons in the FLUKA files has no measurement to check it, and the measured neutron '
        'flux has large uncertainties above 200 MeV.',
        'The fit itself is not good (χ²/ndf = 1.7): the model underestimates the first 300 ns of the pulse at '
        'high gain. The fractions in the table change by a few percent between variants of the fit. The conclusion '
        'that the bulk arrives at neutron times does not depend on the fit, because the cable-free delay of 110 ns '
        'shows it directly.')

    # ------------------------------------------------------------------ 3 deposits
    d.h2('deposits', '3. How large the individual deposits are')
    d.p('The charge of a strip changes from one pulse to the next. If the charge is the sum of many independent '
        'deposits, the variance of the charge divided by its mean gives the size of one deposit (Campbell\'s '
        'theorem), and the mean divided by that size gives the number of deposits. Many small deposits give a '
        'smooth pulse. Few large deposits give a pulse that fluctuates.')
    f5 = d.fig('strip_waveform/fluct_qeff.png',
               'Left: size of one deposit on the strip (variance over mean of the pulse charge) against the resist '
               'voltage, for dedicated and parasitic pulses. Middle: the same as a fraction of the pulse charge, '
               'which is one over the number of deposits. Right: ratios between dedicated and parasitic pulses. '
               'Independent deposits put the black points at 1 and the red points at 0.5.')
    d.p(f'Figure {f5} shows the result. One deposit carries {fl["deposit_over_ded_pulse_low"][0] * 100:.1f} % of the '
        f'charge of a dedicated pulse on the strip, so a dedicated pulse is {fl["N_eff_ded_low"][0]:.0f} ± '
        f'{fl["N_eff_ded_low"][1]:.0f} deposits and a parasitic pulse is {fl["N_eff_par_low"][0]:.0f} ± '
        f'{fl["N_eff_par_low"][1]:.0f}. The deposit has the same size for both pulse types, and the number of '
        'deposits follows the number of protons. This is what independent deposits do. A common fluctuation of the '
        'beam or of the gain would not do this.',
        'In primary electrons, one deposit is about 2 × 10³ to 9 × 10³ electrons in the 0.78 mm band of one strip. '
        'The lower number takes the deposit as a fraction of the average strip charge. The higher number takes the '
        'absolute charge of this strip, which is 4.2 times the average for a reason we do not know (see the open '
        'points). A muon that crosses the gap leaves about 260 electrons in total. The deposits are therefore 10 to '
        '30 times a muon crossing. In the Geant4 model, photons and relativistic charged particles give deposits of '
        '150 to 450 electrons per strip band, and neutrons give 2 × 10³ to 2 × 10⁴, because a recoil proton or a '
        'nuclear fragment ionises heavily. The measured size is the neutron size.',
        'The deposits in the first 300 ns are about twice as large as the average, and the deposits at 0.3 to '
        '1.5 µs are somewhat smaller. Early and late charges are not correlated.')

    # ------------------------------------------------------------------ 4 where
    d.h2('profile', '4. Where the charge lands on the chamber')
    f6 = d.fig('dream_lowgain/profile_AD_ded.png',
               'Flash charge per channel across chamber A (top) and chamber D (bottom) with DREAM at low gain '
               '(run_6, no target). Left: x view. Right: y view; y is the beam direction. The blue dotted line is '
               'the projection of the beam axis. The yellow bands are passivated. Chamber D is dominated by pickup '
               'and by steps between connectors and is not used.')
    d.p(f'At low gain the DREAM channels of chamber A do not saturate, and each channel measures the flash charge '
        f'above it. Figure {f6} shows the profile. The charge is flat over the 40 cm of the chamber in both views: '
        '9 % rms along x and 6 % along y. Run_6 had no target in the beam.',
        'A source on the beam axis at the height of the chambers, 24 cm away, would give a profile that falls by '
        'about a factor two from the centre to the edges. The flat profile therefore says that the particles do not '
        'come from a point in front of the chamber. They come from far away compared with the size of the chamber, or '
        'they are made over the whole chamber.',
        'The 25 mm at one edge of the x view carry 1.9 times the charge of the interior. We do not know the cause. '
        'A higher gain at the edge and particles made in the frame are both possible.')

    # ------------------------------------------------------------------ 5 configurations
    d.h2('configs', '5. What changes the charge: target, lead in the beam, lead shielding')
    d.p('The HV supply current was logged in every run, so the flash charge can be compared between configurations '
        'of the beam line. We reduced all 160 runs. Each comparison below uses runs with the same gas and the same '
        'resist voltage, and it carries a systematic error from control pairs, which are pairs of runs in the same '
        'configuration at two times.')
    f7 = d.fig('charge_configs/ratios_overview.png',
               'Ratio of the flash charge between two configurations, per chamber (colours) and combined (black '
               'bar, statistical and systematic error).')
    d.table(['change', 'charge ratio (68 % range)', 'what it says'], [
        ['20 mm Pb in the beam, far upstream', f'{r_pb[0]:.2f} ({r_pb[1]:.2f}–{r_pb[2]:.2f})',
         'The same in all four chambers. The charge went out, in, out as 1 / 0.79 / 1.04, so a drift of the gas '
         'cannot fake it.'],
        ['lead shielding removed on 4 August', f'{r_lead[0]:.3f} ({r_lead[1]:.2f}–{r_lead[2]:.2f})',
         'That lead did not stand between the source of the flash and the chambers.'],
        ['³He capsule in the beam / no target', f'{r_target[0]:.2f} ({r_target[1]:.2f}–{r_target[2]:.2f})',
         'The flash is there without a target. The runs are 6–8 days apart across a gas change, which limits the '
         'precision.'],
        ['B₄C target / ³He capsule', f'{r_b4c[0]:.2f} ({r_b4c[1]:.2f}–{r_b4c[2]:.2f})', 'The target matters a little.'],
    ])
    d.p(f'Figure {f7} and the table show the ratios. The lead in the beam is the most telling. 20 mm of lead '
        'transmits about 20 % of the photons of the flash and about 75–90 % of the neutrons above 10 MeV. The '
        f'flash charge falls to {r_pb[0]:.2f}. The flash therefore follows the neutrons. The Geant4 model of the '
        'hall, in which neutrons make the field, predicts 0.75–0.85.',
        'Two side results of this part: the estimator that the August note used for chambers with a leakage '
        'current reads 15–20 % too high (chamber A in run_79 is 125 nC per mean pulse of 6.6 × 10¹² protons, not 143–164 nC), and the charge per proton '
        'is 8–20 % higher at a pulse rate of 0.1 Hz than at 0.3 Hz. We have not separated a real rate effect from a '
        'bias of the estimator at low rate.')

    # ------------------------------------------------------------------ 6 sources
    d.h2('sources', '6. Where the particles come from: simulation and the charge budget')
    d.p("<b>What is in the beam.</b> n_TOF's FLUKA simulation of the target writes the neutrons and photons that leave the "
        'target toward EAR2. The files hold no charged particles, because the routine does not write '
        'them. The sweeping magnet removes the ones that leave the target. At 19.5 m the beam '
        'carries, per dedicated pulse, about 2 × 10⁶ neutrons of 10–100 MeV, 6 × 10⁵ of 100–200 MeV and about '
        '10⁶ prompt photons with a mean energy of 1.7 MeV. The neutrons above 10 MeV carry about 50 times more '
        'energy than the prompt photons.',
        '<b>Response of a chamber.</b> The Geant4 model of our setup gives the primary electrons that one particle '
        'in the beam leaves in a chamber. With the capsule in the beam, a neutron of 30 / 100 / 300 MeV leaves '
        '1.6 / 3.2 / 5.4 electrons per chamber on average, and a photon of 1–10 MeV leaves 1–2. With no target the '
        'numbers are 5 to 50 times smaller.')
    d.p(f'<b>Neutrons in the beam on the capsule.</b> The evaluated neutron flux folded with this response gives '
        f'{sci(n["cap"])} primary electrons per chamber per dedicated pulse. Two thirds come from neutrons above '
        f'10 MeV. In the data the capsule adds {sci(n["Ne_A"] - n["Ne_A_notarget"])} electrons '
        f'({sci(n["Ne_A"])} with the capsule against {sci(n["Ne_A_notarget"])} without). The fast neutrons that '
        'scatter and react in the capsule explain the part of the flash that the capsule adds.',
        '<b>The field with no target.</b> The second Geant4 model starts the FLUKA particles below the last '
        "collimator and follows them through the collimator, the floor plug, the pipe and the hall, with n_TOF's own "
        'geometry. It reproduces the beam at 19.5 m (size and spectrum), and its neutron fluence outside the beam '
        'agrees with the published FLUKA value (75–79 against about 80 neutrons per cm²). At the chambers it predicts, in the first '
        'microsecond, about 58 neutrons above 10 MeV per cm², 28 photons per cm² and 1 proton per cm² (with the '
        'absolute normalisation of the FLUKA files; 0.86 times these numbers after normalisation to the measured '
        'neutron flux). '
        'This field is made by neutrons above 20 MeV (92 %) that graze the walls of the collimator aperture, the '
        'floor plug and the lower pipe, or interact in the air. It goes upward. The walls, the roof and the beam '
        'dump give less than 1 %.')
    f8 = d.fig('hall_g4/prompt_fluence_vs_radius.png',
               'Fluence in the first microsecond against the distance from the beam axis at 19.5 m, from the Geant4 '
               'model of the collimator and the hall (no target). The grey band is where the chambers are. Outside '
               'the beam the field is flat in radius.')
    dn, dc = dr['none'], dr['capsule']
    sp = dn['deposit_by_species']; tot_sp = sum(sp.values())
    og = dn['deposit_by_origin']; tot_og = sum(og.values())
    d.p(f'Figure {f8} shows that this field is flat in radius outside the beam.',
        '<b>The full chain.</b> Finally we started every particle that the hall model sends into the region of the '
        'setup (the field outside the beam and the beam itself) in the Geant4 model of our setup, once with no target '
        'and once with the capsule. This is the complete prediction: FLUKA target, collimator and hall, chambers. '
        f'With no target, {dn["A_hall_abs"] / dn["A_abs"] * 100:.0f} % of the charge in chamber A comes from the '
        f'field outside the beam and {dn["A_inbeam_abs"] / dn["A_abs"] * 100:.0f} % from particles in the beam '
        f'that interact in the air. With the capsule, {dc["A_inbeam_abs"] / dc["A_abs"] * 100:.0f} % comes from '
        'particles in the beam. The field outside the beam is the same in both cases.',
        f'What deposits the charge in the gas, with no target: protons {sp["proton"] / tot_sp * 100:.0f} %, '
        f'electrons {sp["e-"] / tot_sp * 100:.0f} % (mostly knocked out by the protons, and from photons), light '
        f'ions (d, t, α) {sp["light ion (d,t,3He,alpha)"] / tot_sp * 100:.0f} % and heavier recoils '
        f'{sp["heavier nucleus (recoil/fragment)"] / tot_sp * 100:.0f} %. Where these tracks are born: in the gas '
        f'itself {og["gas (drift/amp)"] / tot_og * 100:.0f} %, in the air {og["air"] / tot_og * 100:.0f} %, in '
        f'the readout board, the frame and the field cage {og["readout PCB / frame / field cage"] / tot_og * 100:.0f} %, '
        f'and {og["entering particle itself"] / tot_og * 100:.0f} % is the charged particle that arrives from below. '
        f'The size of one deposit on a strip of the y view is {dn["bands_A_Y"]["q2_over_q_campbell"] / 1e3:.1f} × 10³ '
        'electrons in the simulation, inside the measured range of 2 × 10³ to 9 × 10³. The four chambers get the '
        'same charge within 5 % with no target.')
    f9 = d.fig('synthesis/budget.png',
               'Primary electrons in chamber A per dedicated pulse: measured (grey) and simulated (colours), with '
               'the capsule in the beam and with no target. The coloured bar is the simulation normalised to the '
               'measured neutron flux in the beam (factor 0.86). The error bar reaches the normalisation of '
               'the FLUKA files.')
    d.table(['chamber A, per dedicated pulse', 'primary electrons', 'simulation / measurement'], [
        ['measured, capsule in the beam', sci(n['Ne_A']), ''],
        ['simulated, capsule in the beam', f'{sci(cap_s)} to {sci(cap_a)}',
         f'{cap_s / n["Ne_A"]:.2f} to {cap_a / n["Ne_A"]:.2f}'],
        ['measured, no target', f'{sci(n["Ne_A_notarget"])} ({sci(n["Ne_A_notarget_lo"])} to {sci(n["Ne_A_notarget_hi"])})', ''],
        ['simulated, no target', f'{sci(non_s)} to {sci(non_a)}',
         f'{non_s / n["Ne_A_notarget"]:.2f} to {non_a / n["Ne_A_notarget"]:.2f}'],
        ['measured, what the capsule adds', sci(n['Ne_A'] - n['Ne_A_notarget']), ''],
        ['simulated, what the capsule adds', f'{sci(add_s)} to {sci(cap_a - non_a)}', ''],
    ], num_cols=(1, 2))
    d.p(f'Figure {f9} and the table give the budget. The lower number of each prediction is normalised to the '
        'measured neutron flux in the beam, and the higher number uses the FLUKA files as they are. The two '
        f'differ by 16 % only. With the capsule the simulation gives {cap_s / n["Ne_A"] * 100:.0f} to {cap_a / n["Ne_A"] * 100:.0f} % of '
        'the measurement. What the capsule adds agrees with the measurement within the errors. With no '
        f'target the simulation gives {non_s / n["Ne_A_notarget"] * 100:.0f} to '
        f'{non_a / n["Ne_A_notarget"] * 100:.0f} % of the measurement. The field outside the beam would have to be '
        'about three times stronger than in the model. The scale of the measured charge is uncertain by about 35 %, '
        'which does not cover this factor.',
        'The response-table fold is a cross-check of the full chain: the field of the hall model folded with the '
        f'response tables gives {sci(n["hall_a"])} electrons, and the full chain gives {sci(dn["A_hall_abs"])} for '
        'the same field.')
    f9b = d.fig('g4/hall_ps_profiles_A.png',
                'Simulated profile of the charge across chamber A, along x (left) and along the height y (right), '
                'with no target (blue) and with the capsule (red). The grey band is the measured flatness of ±10 % '
                '(no target).')
    pv = dn['profile_A']['v']
    d.p(f'<b>One thing the simulation gets wrong.</b> Figure {f9b} shows the simulated profile of the charge across '
        'chamber A. Along x the simulation is flat within its errors, as the data are. Along the height the '
        f'simulated charge falls by {abs(pv["slope_per_10cm"]) * 100:.0f} ± {pv["slope_err"] * 100:.0f} % per 10 cm with '
        f'no target, so the top 10 cm get {pv["upper10cm_over_lower10cm"]:.2f} times the charge of the bottom 10 cm. '
        'The reason is that the simulated field comes from the collimator, the floor and the pipe end, 0.5 to 1.5 m below. The '
        'measured profile along the height is flat within 10 % (section 4). The real field with no target is '
        'therefore more uniform than the simulated one. A component that is uniform over the chamber and is missing '
        'in the model would explain both this and the missing charge. The simulation also does not reproduce the '
        'excess at the edge of chamber A.',
        'What could be missing: we do not know where the beam pipe ended around our setup, and the three pipe '
        'configurations we tried differ by a factor 1.6; our supports are not in the hall model; the hall model has '
        'no door, maze or other equipment; the two hadronic models of Geant4 differ by 25 %; the measured charge '
        'with no target has a wide error; and the gain carries the uncalibrated charge scale of DREAM.')

    # ------------------------------------------------------------------ 7 detector
    d.h2('detector', '7. What the detector does during and after the flash')
    d.p('<b>During the burst.</b> The primary electrons are spread over the whole 30 mm gap (uniform to ±10 % from '
        'the fit of the strip pulses). They drift to the mesh in about 0.8 µs at 700 V and are amplified. The '
        'avalanche charge lands on the resistive anode as about 90 pC/cm². The anode cannot drain this charge '
        'within a microsecond, so the charge lowers the amplification voltage under it by about 2 V while the pulse '
        'is still arriving. The gain e-folds every 22 V, so the electrons that arrive last see a gain that is about '
        '8 % lower. This is why the top of the strip pulse droops, and droops more at higher gain.')
    f10 = d.fig('strip_waveform/shape_fit_rho4_self_gamma_waveforms.png',
                'Mean strip pulses for dedicated (blue) and parasitic (orange) bunches at twelve of the 25 voltage '
                'settings, with the model (lines). The pulse is a box as long as the drift time. At high resist '
                'voltage the top droops, because the charge already on the anode lowers the gain for the charge '
                'that follows.')
    d.p(f'Figure {f10} shows the pulses. The gain loss per unit charge that the fit needs is 0.8 to 2.1 times the '
        'value computed from the capacitance of the board, so the mechanism has the right size. The drift time is '
        '780 ± 10 ns at 700 V, 862 ± 25 ns at 600 V and 990 ± 35 ns at 500 V. We see no sign of space charge in '
        'the drift gap: the pulse shape at low gain does not change with the size of the flash.',
        '<b>After the burst.</b> The charge on the anode drains through the resistive strips, and the gain comes '
        'back. We measured this with the charge of tracks. A dedicated pulse puts twice the charge on the anode, so '
        'the ratio of the track charge after dedicated and after parasitic pulses, at the same time since the '
        'flash, isolates the effect.')
    f11 = d.fig('gain_recovery/fig_gain_ratio.png',
                'Gain after dedicated pulses divided by gain after parasitic pulses, against the time since the '
                'flash, for chambers A, C and D. Green dotted: the prediction from the board (4.5 % and a drain time '
                'of 17 ms). Red and blue: fits. Points left of the grey line are in the period where the readout is '
                'still recovering and are not used.')
    d.p(f'Figure {f11} shows the ratio. At 12 ms the gain after a dedicated pulse is lower by 5.4 ± 0.6 % in chamber '
        'A and by 2.7 ± 0.6 % in chamber C. The size agrees with the prediction of 4.5 % at t = 0 for a drain time '
        'of 17 ms. The time dependence does not: the ratio is still 0.98 at 66 ms. Either the drain is slower '
        f'(a single exponential with no offset fits with {sagA["c=1"]["tau_ms"]:.0f} ± '
        f'{sagA["c=1"]["tau_err"]:.0f} ms in chamber A), or there is a second, slower contribution. The gain loss '
        'at 1 ms after a dedicated pulse is not measured. Under the model it is about 9 % in A and 5 % in C.')

    # ------------------------------------------------------------------ 8 readout
    d.h2('readout', '8. What the readout does')
    d.p('<b>The input stage is filled 180 times over.</b> The pads collect 85 % of the avalanche charge, half on '
        'each view. One channel of chamber A therefore receives 129 nC × 0.85 × ½ / 512 ≈ 110 pC within a '
        'microsecond. The charge-sensitive amplifier of DREAM was set to its largest range, 600 fC. The flash is '
        '180 times this range. The primary charge alone, before any gain, is about 5 fC per channel.',
        '<b>The amplifier can only remove charge slowly.</b> The feedback of the DREAM amplifier can sink a few '
        'tens of nA (9–90 nA in the manual, depending on the setting). Removing 110 pC at 25 nA takes 4 ms. During '
        'this time the amplifier is against its rail and has almost no gain. The shaper after it is AC-coupled, so '
        'the ADC shows a flat, quiet baseline during this time. A flat baseline is not a recovered channel.',
        '<b>The measured blind time agrees.</b> The run_57 map of July gave a recovery time of 5 ms for chamber A at '
        '540 V, 0.9 ms at 520 V and 14 ms at 560 V. With the charge per channel at each voltage, these times '
        'correspond to a discharge current of 20–50 nA at every voltage. The blind time is therefore the charge '
        'divided by the largest current the amplifier can sink.')
    f12 = d.fig('gain_recovery/fig_q_vs_t.png',
                'Top: median charge of all reconstructed tracks against the time since the flash, relative to the '
                'late-time value, after parasitic (blue) and dedicated (red) pulses. Bottom: the gain fitted to the '
                'tracks with normal charge.')
    d.p(f'Figure {f12} shows the same thing in the production data. For the first milliseconds, 70–85 % of the '
        'reconstructed tracks have only 15–20 % of the normal charge, about twice the normal number of strips and '
        'almost no angle. The median charge then jumps to its normal value at 3.7 ms after a parasitic pulse and at '
        '8.5–9.8 ms after a dedicated pulse in chambers A and C (about 25 ms in D). Twice the charge gives 2.5 times '
        'the blind time. These low-charge objects are what the reconstruction finds while the channels come back. '
        'They are inside the time window used for physics, and their end depends on the pulse type.',
        '<b>Chambers B and C also saturate on pickup.</b> In run_6 the channels of B and C hit both rails at every '
        'resist voltage down to 220 V, and also in the runs with all voltages at 0 V. A trigger without a proton '
        'pulse shows nothing. The beam pulse therefore induces a signal on these chambers electromagnetically. This '
        'pickup alone rails the channels for about 2 µs. It does not explain the milliseconds, which need the '
        'avalanche charge. Chamber A has a pickup of a few fC per channel, and chamber D of 50–170 fC.',
        '<b>The mesh charge injection</b> reduced the supply-current charge of chamber C to 0.82 ± 0.01 and of '
        'chamber A to 0.93 ± 0.04 in run_71 (on/off pairs 15 minutes apart). Chambers B and D, which had no circuit, '
        'read 1.00.')

    # ------------------------------------------------------------------ production insulator
    # Numbers from ntof_processing/mm_flash/production_insulator.py (results_production_insulator.json).
    pf = HERE.parent / 'ntof_processing/mm_flash/results_production_insulator.json'
    if pf.exists():
        PI = json.load(open(pf))
        pr = {r['name'][:40]: r['text'] for r in PI['rows']}

        def pv(prefix, case):
            for r in PI['rows']:
                if r['name'].startswith(prefix):
                    return r['text'][case]
            raise KeyError(prefix)

        ins = PI['insulator']
        d.h2('production', 'Production insulator (2026-12-14)')
        d.p('<b>What changed.</b> The sections above use an insulator of 50 µm Kapton and 18.8 µm glue under the resistive '
            f'strips. This is {ins["shipped"]["d_eff_um"]:.1f} µm of Kapton-equivalent insulator and a capacitance per area of '
            f'the sheet c′ = {ins["shipped"]["cprime_uF_m2"]:.4f} µF/m². The production board has 25 µm of polyimide and 28 µm of '
            f'prepreg. This is {ins["prod_central"]["d_eff_um"]:.1f} µm (bracket {ins["prod_c_high"]["d_eff_um"]:.1f} to '
            f'{ins["prod_c_low"]["d_eff_um"]:.1f} µm) and c′ = {ins["prod_central"]["cprime_uF_m2"]:.3f} µF/m², which is '
            f'{ins["prod_central"]["ratio"]:.2f} times larger (bracket {ins["prod_c_low"]["ratio"]:.2f} to '
            f'{ins["prod_c_high"]["ratio"]:.2f}). The table gives every number of this report that depends on it. The full list is in '
            '<code>ntof_processing/mm_flash/report.html</code> and <code>production_insulator_table.md</code>.',
            '<b>The coupling.</b> The sheet resistance was inferred from the charge spread on the waveforms, with the old c′. The '
            'spread fixes the diffusivity D = 1/(ρ<sub>s</sub> c′). It does not fix ρ<sub>s</sub> and c′ separately. We keep D. Then '
            f'ρ<sub>s</sub> falls from {pv("sheet resistance rho_s", "shipped")} to {pv("sheet resistance rho_s", "prod_central")} MΩ/sq, '
            'and every quantity that depends on D alone keeps its value.')
        hd = ['quantity', 'depends on', 'shipped', 'production, central', 'production, bracket (smallest to largest c′)']
        sel = [
            ('drain time of the sheet (ms)', 'drain time tau', 'D'),
            ('spread of the charge in the 9 µs window (mm)', 'spread in the 9 us', 'D'),
            ('sag at the end of a 90 pC/cm² pulse (V)', 'sag at the end of a 90', 'c′'),
            ('gain lower for the last electrons (%)', 'gain lower for the last', 'c′'),
            ('predicted gain deficit after a dedicated pulse minus after a parasitic one, t = 0 (%)',
             'dedicated-minus-parasitic', 'c′'),
            ('predicted in-pulse sag coefficient k (10⁻⁴ per pC, band 3.10 cm²)', 'in-pulse sag coefficient k predicted', 'c′'),
            ('density at strip 32 over the chamber average, from the compression', 'enhancement over the chamber average, from the compression', 'c′'),
            ('sheet resistance ρ<sub>s</sub> that goes with the measured D (MΩ/sq)', 'sheet resistance rho_s', 'ρ<sub>s</sub>'),
            ('gain of chamber A at 540 V (10⁴), if the capture follows the pad share', 'gain of chamber A', 'capture'),
            ('primary electrons per dedicated pulse in A (10⁷), the same', 'primary electrons per dedicated', 'capture'),
            ('charge per readout channel in A (pC), the same', 'charge per readout channel', 'capture'),
            ('measured: gain deficit at t = 0, chamber A 4.6 ± 0.9 %, C 2.7 ± 1.2 %', None, 'none'),
        ]
        rws = []
        for lab, pre, dep in sel:
            if pre is None:
                rws.append([lab, dep, 'unchanged', 'unchanged', 'unchanged'])
                continue
            br = f'{pv(pre, "prod_c_low")} to {pv(pre, "prod_c_high")}'
            rws.append([lab, dep, pv(pre, 'shipped'), pv(pre, 'prod_central'), br])
        d.table(hd, rws)
        d.p('<b>Which conclusions change.</b> None of the headline results changes. The charge comes from fast-neutron '
            'secondaries and photons deposit less than 2 %. This follows from the deposition, the timing and the lead test, and '
            'none of them involves the insulator. The gas gain of chamber A, 2.5 × 10⁴ at 540 V, and the 3.2 × 10⁷ primary '
            'electrons per dedicated pulse come from the charge on the pads, the Heed ionisation and the capture fraction. They do '
            'not involve c′. If the capture fraction follows the pad share of the new capacitance, both change by 3 % and stay far '
            'inside the +35 / −25 % of the gain. The charge per flash is measured and does not change.',
            '<b>What changes.</b> The sag is smaller for the same charge. The drop of the amplification voltage '
            f'at the end of a 90 pC/cm² pulse is {pv("sag at the end of a 90", "prod_central")} V, and the gain of the last electrons is '
            f'lower by {pv("gain lower for the last", "prod_central")} % (before {pv("sag at the end of a 90", "shipped")} V and '
            f'{pv("gain lower for the last", "shipped")} %). The predicted gain deficit after a dedicated pulse falls from 4.5 % to '
            f'{pv("dedicated-minus-parasitic", "prod_central")} %. The measurement, 4.6 ± 0.9 % in A and 2.7 ± 1.2 % in C, agrees with both. '
            'The measured amplitude is what we use to extrapolate to 1 ms (9 % in A, 5 % in C), so that extrapolation does not change.',
            '<b>The recovery time does not change, and neither does its problem.</b> The drain time of the sheet depends on D, '
            'which the data fix. It stays at 17 ms. The fitted recovery of 58 ± 17 ms (A) would need ρ<sub>s</sub> of '
            f'{pv("rho_s needed for the fitted recovery tau = 58", "prod_central")} MΩ/sq with the new c′ '
            f'({pv("rho_s needed for the fitted recovery tau = 58", "shipped")} before), against a band of '
            f'{pv("rho_s band", "prod_central")}. If instead ρ<sub>s</sub> were held at 2 MΩ/sq, the drain time would be '
            f'{pv("ALTERNATIVE, rho_s held at 2 MOhm/sq: drain", "prod_central")} ms. We do not do this, since the data fix D and not ρ<sub>s</sub>.',
            '<b>The sag inside the pulse is under-predicted a little more.</b> The fitted coefficient is '
            f'{pv("fitted k (0.55", "shipped")} times the prediction with the old c′ and {pv("fitted k (0.55", "prod_central")} times with '
            'the new one. The unresolved collection band (3.10 or 5.65 cm²) matters more than the insulator.',
            '<b>What the new kernels will change.</b> The capture fraction of 0.85 is the value of the shipped kernels. It is a named '
            'input (<code>insulator.CAPTURE</code>). With the production kernels the prompt sum rule S(0)/C(0) goes from 0.882 to '
            'between 0.90 and 0.92, so the capture will rise by a few per cent. The Geant4 flash simulation also used the 1.70 mm '
            'board of the CAD, and 16 to 50 % of its charge comes from tracks born in the board. The production board is 0.53 mm. This is '
            'a separate question from c′ and it is not answered here.')

    # ------------------------------------------------------------------ open
    d.h2('open', 'What the result does not establish')
    d.add('<div class="verdict open">')
    d.ul([
        '<b>The size and the shape of the part with no target.</b> The simulation gives 30 to 70 % of it, and '
        'it predicts a fall of the charge with height that the data do not show. The missing part has the same '
        'timing, deposit size and response to lead as the explained part, so it is very likely also made by fast '
        'neutrons. Where it is made is not shown. A more uniform source than the collimator exit is needed.',
        '<b>The pipe and the material around our setup.</b> We do not know where the beam pipe ended below and '
        'above the setup, or what else stood near the beam. The prediction changes by a factor 1.6 between the '
        'configurations we tried.',
        '<b>The charge scale.</b> DREAM was never calibrated with a pulser. The gain and every number of primary '
        'electrons carry this scale (±15 % assumed, a factor 2 not excluded). The simulation and the data are '
        'compared through it.',
        '<b>The strip on the n_TOF digitiser carries 4.2 times the average charge.</b> The August note explained '
        'this with a locally denser flash. The low-gain profile shows that region only 8 % above the average (in '
        'another gas and at low gain). The excess is therefore open again. A higher gain near the passivated edge at '
        'full voltage, or charge collected from neighbouring strips that were not connected, are candidates. The '
        'timing and the relative fluctuations do not depend on it.',
        '<b>The first 50 ns.</b> The data have less than 2 % of the charge in the first 40 ns. The simulation has '
        '15 % there (photons in the beam on the capsule, and neutrons above about 200 MeV), and its leading edge is '
        'about 40 ns earlier than the measured one. The photon number in the FLUKA files and the neutron flux above '
        '200 MeV are not well known. The time against the scintillators cannot settle it, because the cables are '
        'known to ±50 ns only.',
        '<b>The gain in the first milliseconds.</b> The readout is blind there, so the gain loss right after the '
        'flash is an extrapolation. The time constant of the recovery is not determined (17 ms with an unexplained '
        '2 % offset, or 60–80 ms).',
        '<b>Chambers B and D.</b> B has no usable track charge and its supply current is dominated by leakage. D is '
        'dominated by pickup at low gain. Their flash is not characterised beyond the supply current.',
        '<b>The edge of chamber A</b> (1.9 times the charge in 25 mm), <b>the 10 % pulse-to-pulse variation of the '
        'whole chamber</b> in run_6, and <b>the dependence of the charge per proton on the pulse rate</b> have no '
        'explanation yet.',
        '<b>Through-going muons under beam</b> have 20–25 % less charge at 40–76 ms than in beam-off runs, for both '
        'pulse types. This does not behave like the gain loss described above, and its cause was not found.',
    ])
    d.add('</div>')

    # ------------------------------------------------------------------ where
    d.h2('files', 'Where things are')
    d.ul([
        'Code, tables and the findings of each part: <code>ntof_gamma_flash/&lt;part&gt;/</code> in the nTof_x17 '
        'repository (<code>FINDINGS.md</code>, <code>results/</code>).',
        'This report: <code>ntof_gamma_flash/make_report.py</code>, after <code>synthesis/time_profile.py</code> and '
        '<code>synthesis/budget.py</code>.',
        'The Geant4 code of the chamber response: <code>MX17_Full_Geant</code>, branch <code>gamma-flash</code> '
        '(two local commits, not pushed, not merged). The hall model is a standalone program in <code>ntof_gamma_flash/hall_g4/</code>.',
        'Figures and intermediate products: <code>$WORK_DATA/nTof_x17/gamma_flash/</code> on the desktop.',
    ])
    title = 'The γ-flash in the MX17 chambers at n_TOF: what deposits the charge, and what the detector and the readout do'
    sub = (f'nTof_x17 / ntof_gamma_flash · generated {datetime.date.today().isoformat()} by make_report.py · '
           'chambers A = det3, B = det2, C = det6, D = det7')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.html').write_text(d.render(title, sub), encoding='utf-8')
    return out / 'report.html'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = WORK / 'report' if WORK.parent.exists() else HERE / 'report_out'
    ap.add_argument('--out', default=str(default))
    a = ap.parse_args()
    print('wrote', build(Path(a.out)))


if __name__ == '__main__':
    main()
