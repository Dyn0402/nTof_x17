#!/usr/bin/env python3
"""
make_report.py -- report.html of the liquid study, generated from its tables.

Reads, under $WORK_DATA/ntof_liquid_study/:
  spe/spe_calib.json          the single-photoelectron calibration (data/spe_summary.py)
  compare/all/summary.csv     each model against the cosmic-muon data (compare_c4.py)
  pulse/pulse_A.json          the pulse shape, data against models (pulse_shape.py)
  design/designs.csv          the design candidates (design_ana.py)
  figures/*.png               make_figures.py
and the two hand-written paragraphs report/verdict.html and report/limits.html (this package).
and writes report.html next to figures/ (relative links, so the pair can be copied anywhere).

    python -m ntof_liquid_study.make_report
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import pandas as pd

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study'
HERE = Path(__file__).resolve().parent

LABELS = {
    'nom': 'clean Al liner (R₀ = 0.89 at 430 nm), as built',
    'R80': 'Al liner, R₀ = 0.80', 'R70': 'Al liner, R₀ = 0.70', 'R60': 'Al liner, R₀ = 0.60',
    'att2': 'clean Al, liquid attenuation 2 m', 'att07': 'clean Al, liquid attenuation 0.7 m',
    'ground': 'Al liner, rough (σα = 0.2)', 'flat': 'clean Al, no bulge (16 mm of liquid everywhere)',
    'C_air300': 'clean Al, 300 mL of air under the PMT', 'C_air1000': 'clean Al, 1 L of air under the PMT',
    'C_air2000': 'clean Al, 2 L of air under the PMT',
    'spec50': 'specular wall, R = 0.50', 'spec30': 'specular wall, R = 0.30', 'spec10': 'specular wall, R = 0.10',
    'spec03': 'specular wall, R = 0.03', 'lamb50': 'diffuse wall, R = 0.50', 'lamb10': 'diffuse wall, R = 0.10',
    'spec10_flat': 'specular wall R = 0.10, no bulge', 'C_spec10_air1000': 'specular wall R = 0.10, 1 L of air',
}


def esc(s) -> str:
    return html.escape(str(s))


def table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    h = '<table><tr>' + ''.join(f'<th>{esc(c)}</th>' for c in df.columns) + '</tr>'
    for _, r in df.iterrows():
        h += '<tr>' + ''.join(f'<td>{esc(fmt[c](r[c]) if c in fmt else r[c])}</td>' for c in df.columns) + '</tr>'
    return h + '</table>'


def fig(name: str, title: str, caption: str) -> str:
    if not (WORK / 'figures' / name).exists():
        return ''
    return (f'<figure><h3>{esc(title)}</h3><img src="figures/{name}" alt="{esc(title)}">'
            f'<figcaption>{caption}</figcaption></figure>')


def main():
    cal = json.loads((WORK / 'spe' / 'spe_calib.json').read_text())
    S = pd.read_csv(WORK / 'compare' / 'all' / 'summary.csv')
    pulse = json.loads((WORK / 'pulse' / 'pulse_A.json').read_text()) if (WORK / 'pulse' / 'pulse_A.json').exists() else {}
    D = pd.read_csv(WORK / 'design' / 'designs.csv') if (WORK / 'design' / 'designs.csv').exists() else None
    verdict = (HERE / 'report' / 'verdict.html').read_text() if (HERE / 'report' / 'verdict.html').exists() else ''
    limits = (HERE / 'report' / 'limits.html').read_text() if (HERE / 'report' / 'limits.html').exists() else ''

    # --- headline: per cell, the best model and its light
    best = S.loc[S.groupby('arm').m2lnL.idxmin()].set_index('arm')
    nom = S[S.config == 'nom'].set_index('arm')
    head = []
    for a in 'ACD':
        b = best.loc[a]
        head.append(dict(cell=a, best_model=LABELS.get(b.config, b.config),
                         light_scale=f'{b.s_best:.2f}',
                         pe_per_MeV_centre=f'{b.s_best * b.k_centre:.1f}',
                         clean_Al_pe_per_MeV=f'{nom.loc[a].k_centre:.1f}',
                         clean_Al_scale=f'{nom.loc[a].s_best:.3f}',
                         gain_over_clean_Al=f'{nom.loc[a].m2lnL - b.m2lnL:.0f}'))
    H = pd.DataFrame(head).rename(columns={
        'best_model': 'best model', 'light_scale': 'its light scale s', 'pe_per_MeV_centre': 'pe/MeV at the centre',
        'clean_Al_pe_per_MeV': 'clean-Al model pe/MeV (s = 1)', 'clean_Al_scale': 's for clean Al',
        'gain_over_clean_Al': 'Δ(−2 ln L) against clean Al'})

    spe = pd.DataFrame([dict(cell=a, spe_area=f"{cal[a]['thr1p3']['spe_area_mean']:.1f}",
                             gain=f"{cal[a]['pmt_gain']:.2g}", zs_pe=f"{cal[a]['zs_pe']:.0f}",
                             muon_pe=(f"{cal[a]['muon_mpv_pe']:.0f}" if cal[a].get('muon_mpv_pe') else '–'))
                        for a in 'ABCD']).rename(columns={'spe_area': 'SPE area (mV·ns)', 'gain': 'PMT gain',
                                                          'zs_pe': 'threshold (pe)', 'muon_pe': 'muon MPV (pe)'})

    full = S.copy()
    full['model'] = full.config.map(lambda c: LABELS.get(c, c))
    full = full[['arm', 'config', 'model', 's_best', 'd_m2lnL', 'eff_data', 'eff_model', 'amp_q50_data', 'amp_q50_model', 'amp_q90_data', 'amp_q90_model', 'k_centre']]
    full = full.sort_values(['arm', 'd_m2lnL'])
    f3 = lambda x: f'{x:.3f}'  # noqa: E731
    f1 = lambda x: f'{x:.1f}'  # noqa: E731

    ptab = ''
    if pulse:
        P = pd.DataFrame(pulse).T.reset_index().rename(columns={'index': 'source'})
        cols = [c for c in ('source', 'fwhm', 'w_5', 'w_10', 'w_20', 'w_50', 'f_10_30', 'f_30_60', 'f_60_150', 'rms_diff')
                if c in P.columns]
        ptab = table(P[cols].fillna(''), {c: (lambda x: f'{x:.3f}' if isinstance(x, float) else x) for c in cols[2:]})

    dtab = ''
    if D is not None:
        D = D.sort_values('pe_per_mev_nominal', ascending=False)
        dtab = table(D[['design', 'box', 'wall', 'wrap', 'n_pmt', 'r_pc', 'volume_l', 'pe_per_mev_nominal', 'rms_rel',
                        'end_ratio']],
                     {'pe_per_mev_nominal': lambda x: f'{x:.0f}', 'rms_rel': lambda x: f'{x:.2f}',
                      'end_ratio': lambda x: f'{x:.2f}', 'volume_l': lambda x: f'{x:.1f}'})

    css = """body{font-family:system-ui,sans-serif;max-width:1200px;margin:2em auto;padding:0 1em;line-height:1.45;color:#1a1a1a}
table{border-collapse:collapse;margin:1em 0;font-size:0.9em}td,th{border:1px solid #ccc;padding:3px 8px;text-align:right}
th{background:#f0f0f0}td:first-child,th:first-child{text-align:left}img{max-width:100%}
figure{margin:2em 0}figcaption{color:#444;font-size:0.95em}.verdict{background:#f5f8ff;border-left:4px solid #2a78d6;padding:0.5em 1em}
@media (prefers-color-scheme: dark){body{background:#161616;color:#e6e6e6}th{background:#2a2a2a}td,th{border-color:#444}
.verdict{background:#1c2433}figcaption{color:#bbb}}"""
    body = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>n_TOF liquid cells: what went wrong</title>
<style>{css}</style></head><body>
<h1>The n_TOF liquid scintillator cells: what went wrong, and how to build them right</h1>
<p>Generated by <code>ntof_liquid_study/make_report.py</code>. Code and notes: <code>nTof_x17/ntof_liquid_study/</code>
(README, LEDGER, PLAN, FINDINGS).</p>
<div class="verdict">{verdict}</div>

<h2>1. Headline numbers</h2>
<p>We fit each Geant4 model of the cell to the cosmic muons that crossed it, with one free factor s on the light.
The factor s multiplies everything the model does not know: the light yield of the liquid, the quantum efficiency of
the PMT and the coupling. A perfect model of a perfect cell would give s = 1.</p>
{table(H)}
<p>The single photoelectron of each PMT, measured from isolated small pulses in the raw waveforms, sets the scale
between millivolts and photoelectrons.</p>
{table(spe)}

<h2>2. Every model against the data</h2>
<p>Δ(−2 ln L) is the difference in likelihood to the best model of the same cell. A difference of 4 corresponds to
roughly two standard deviations for one parameter. The efficiencies are averaged over all the muons of the cell, so
they agree by construction once s is fitted. The shape along the PMT axis is what separates the models (figure 3).
The amplitudes are the median amplitude of the muons that passed the threshold.</p>
{table(full, {'s_best': f3, 'd_m2lnL': f1, 'eff_data': f3, 'eff_model': f3, 'amp_q50_data': f1, 'amp_q50_model': f1, 'amp_q90_data': f1, 'amp_q90_model': f1,
              'k_centre': f1})}

<h2>3. Figures</h2>
{fig('fig1_spe.png', 'Figure 1. The single photoelectron',
     'Left: the area of isolated small pulses in the tails of recorded pulses. C and D show a clean single-photoelectron '
     'peak; A and B have higher gain and a broader spectrum. Middle: the mean shape of a dark single photoelectron, '
     '3 ns wide. Right: the number of photoelectrons in a pulse against its amplitude. The dotted lines are the '
     'zero-suppression thresholds, which sit at 8 to 13 photoelectrons.')}
{fig('fig2_maps.png', 'Figure 2. The muon efficiency over the face of each cell (data)',
     'The fraction of tracked cosmic muons for which the cell recorded a pulse above threshold, in 5 cm squares. '
     'A and D lie flat with the PMT on the right. C stands with the PMT at the top.')}
{fig('fig3_profiles.png', 'Figure 3. Efficiency and amplitude along the PMT axis, data against models',
     'Top: the muon efficiency in 5 cm bands, from the far edge (left) to the PMT (right). Bottom: the median amplitude '
     'of the muons that passed the threshold. Each model has its own fitted light scale.')}
{fig('fig4_fits.png', 'Figure 4. The likelihood and the light scale of each model', 'Left: Δ(−2 ln L) to the best '
     'model of each cell (log scale above 10). Right: the fitted light scale s.')}
{fig('fig5_pulse.png', 'Figure 5. The mean muon-sized pulse of cell A, data against models',
     'Pulses of 20 to 60 mV, aligned on their peak sample and normalised to the peak. The models fold the simulated '
     'photoelectron arrival times with the measured single-photoelectron shape, a 50 % charge spread, 1 ns of transit-'
     'time jitter and the measured noise, and select and align the pulses as the data are.')}
{ptab}
{fig('fig6_designs.png', 'Figure 6. Light collection of the candidate designs',
     'Left: the photoelectrons per MeV along the bar, summed over the PMTs. Right: the mean over the volume. Nominal '
     'scale: 10 000 photons/MeV, a bialkali QE and 90 % collection; multiply by the light scale s of the n_TOF fit for a '
     'pessimistic estimate.')}

<h2>4. Designs for the new cells</h2>
{dtab}

<h2>5. What this does not rule out</h2>
{limits}
</body></html>"""
    out = WORK / 'report.html'
    out.write_text(body)
    print('wrote', out)


if __name__ == '__main__':
    main()
