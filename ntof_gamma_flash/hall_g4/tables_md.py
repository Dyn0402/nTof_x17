#!/usr/bin/env python3
"""Markdown versions of the result tables (results/*.json -> results/tables.md), for FINDINGS.md."""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parent / 'results'
TB = ['0-50 ns', '50-200 ns', '200-1000 ns', '1-10 us', '10-100 us']


def pe(v, e):
    if v == 0:
        return '0'
    return f'{v:.2g} ± {e:.1g}'


def main():
    out = []
    cf = json.load(open(RES / 'chamber_field.json'))
    for tag, rows in cf.items():
        if tag == 'directions_prompt':
            continue
        out.append(f'\n### Fluence at the chambers, {tag} [cm^-2 per pulse]\n')
        out.append('| species | ' + ' | '.join(TB) + ' |')
        out.append('|---' * (len(TB) + 1) + '|')
        for r in rows:
            out.append(f"| {r['group']} | " + ' | '.join(pe(r[f'phi {t}'], r[f'phi_err {t}']) for t in TB) + ' |')
        out.append(f'\n### Energy fluence at the chambers, {tag} [MeV cm^-2 per pulse]\n')
        out.append('| species | ' + ' | '.join(TB) + ' |')
        out.append('|---' * (len(TB) + 1) + '|')
        for r in rows:
            out.append(f"| {r['group']} | " + ' | '.join(pe(r[f'Ephi {t}'], r[f'Ephi_err {t}']) for t in TB) + ' |')
    out.append('\n### Directions of the prompt (< 1 us) field at the chambers (track-length fractions)\n')
    out.append('| species | up (uz>0.5) | down (uz<-0.5) | sideways | born below the floor-plug top | born above 20.1 m |')
    out.append('|---|---|---|---|---|---|')
    for g, r in cf['directions_prompt'].items():
        out.append(f"| {g} | {r['up_frac']:.2f} | {r['down_frac']:.2f} | {r['side_frac']:.2f} | "
                   f"{r['created_below_floor_top']:.2f} | {r['created_above_station']:.2f} |")
    el = json.load(open(RES / 'electrons_per_chamber.json'))
    for tag, d in el.items():
        out.append(f'\n### ESTIMATE: primary electrons per chamber per pulse, {tag} (photon k = 2e-3)\n')
        out.append('| species | ' + ' | '.join(TB + ['0-1000 ns']) + ' |')
        out.append('|---' * (len(TB) + 2) + '|')
        for r in d['k=0.002']:
            out.append(f"| {r['species']} | " + ' | '.join(pe(r[t], r[t + ' err']) for t in TB + ['0-1000 ns']) + ' |')
    o = json.load(open(RES / 'origins.json'))
    for key in ('first_interaction_of_source_particle', 'creation_volume'):
        out.append(f'\n### Origin ({key}) of the field at the chambers\n')
        cols = ['neutrons > 50 keV 50-200 ns', 'photons 50-200 ns', 'charged 50-200 ns', 'electrons 0-1000 ns']
        out.append('| origin | ' + ' | '.join(cols) + ' |')
        out.append('|---' * (len(cols) + 1) + '|')
        for vc, r in o[key].items():
            out.append(f'| {vc} | ' + ' | '.join(pe(*r[c]) for c in cols) + ' |')
    out.append('\n### Source particle that started the chain\n')
    cols = ['neutrons > 50 keV 0-50 ns', 'neutrons > 50 keV 50-200 ns', 'photons 0-50 ns', 'photons 50-200 ns',
            'charged 50-200 ns', 'electrons 0-1000 ns']
    out.append('| source | ' + ' | '.join(cols) + ' |')
    out.append('|---' * (len(cols) + 1) + '|')
    for vc, r in o['source_particle'].items():
        out.append(f'| {vc} | ' + ' | '.join(pe(*r[c]) for c in cols) + ' |')
    out.append('\n### Impact radius at the collimator entrance (prompt, < 1 us)\n')
    out.append('| r_disk | electrons | neutron fluence | photon fluence |')
    out.append('|---|---|---|---|')
    for k, r in o['disk_radius'].items():
        out.append(f"| {k} | {pe(*r['electrons_prompt'])} | {pe(*r['neutron_fluence_prompt'])} | {pe(*r['photon_fluence_prompt'])} |")
    ld = json.load(open(RES / 'lead_filter.json'))
    out.append('\n### 20 mm lead upstream: ratio with / without (neutrons: total cross section | nonelastic only)\n')
    out.append('| time band | electrons | photon fluence | neutron fluence > 50 keV | charged fluence |')
    out.append('|---|---|---|---|---|')
    for lab in TB + ['0-1000 ns']:
        r = ld[lab]
        cells = [f"{r[k]['factor_total']:.2f} \\| {r[k]['factor_nonelastic']:.2f}" for k in
                 ('electrons', 'photon fluence', 'neutron fluence >50 keV', 'charged fluence')]
        out.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
    for k in ('in-beam photons', 'in-beam neutrons'):
        out.append(f"\n{k} at 19.5 m: factor {ld[k]['factor_total']:.2f} (total) | {ld[k]['factor_nonelastic']:.2f} (nonelastic)")
    (RES / 'tables.md').write_text('\n'.join(out) + '\n')
    print('wrote', RES / 'tables.md')


if __name__ == '__main__':
    main()
