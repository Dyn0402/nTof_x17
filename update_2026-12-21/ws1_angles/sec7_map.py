#!/usr/bin/env python3
"""sec7_map.py -- the §7 statements of Paper II (angle dependence, drift field, gain scan) recomputed from the map products
(WS1 step 6), on Paper I's selection and statistic, both footings.

  angle     s68 per 2-deg bin of theta_ref, chamber A Runs 1+2 (and B), from Paper I's json
            (papers/paper1_v2/figs/out/angle_resolution_v2{,_pass1}.json, by_ref_bin, bins with >= 50 tracks)
  field     chamber A drift scan at 490 V (drift HV 100-1100 V) and the Run 1 operating point (1000 V): angles_cv.restat on
            each row's per_event.npz (Paper I's interior_good selection), variant cv (map) and p1 (bow block); field = drift
            HV / gap with the design gap 30 mm and with chamber A's measured gap 28.19 mm (Paper I 05_gas.tex)
  gain      chamber A gain scan (hv_scan 425-525 V, hv_scan2 460-520 V), the same restat; checked against Paper I's
            papers/paper1_v2/figs/out/gain_scan.csv (the TR's app:gainscan numbers)

    .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/sec7_map.py      -> results/sec7_map.json
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'rerun', 'calib', 'phimap', 'map1'))
import angles_cv as AC  # noqa: E402

P1OUT = os.path.join(REPO, 'papers', 'paper1_v2', 'figs', 'out')
RUN = 'mx17_det3_saturday_scan_6-27-26'
GAP_DESIGN, GAP_A = 30.0, 28.19          # mm; chamber A's geometric gap, Paper I v5 05_gas.tex:43,50 (28.19 +- 0.19)


def key(sub):
    return 'sat_det3' if sub == 'long_run_resist_490V_drift_1000V' else f'c26__{RUN}__{sub}__mx17_3'


def rs(sub):
    o = {}
    for var in ('cv', 'p1'):
        r = AC.restat(key(sub), variant=var, exclude_railed=True, boot=True)
        o[var] = {v: dict(n=r[v]['n'], s68=r[v]['s68'], s68_err=r[v]['s68_err'], scale=r[v]['scale'],
                          frac_map_used=r[v]['frac_used']) for v in 'xy'}
    return o


def angle_bins():
    out = {}
    for foot, name in (('map', 'angle_resolution_v2.json'), ('bow', 'angle_resolution_v2_pass1.json')):
        d = json.load(open(os.path.join(P1OUT, name)))
        out[foot] = {}
        for ch in ('A', 'B'):
            for v in 'xy':
                b = [x for x in d[ch][v]['by_ref_bin'] if x['s68'] is not None]
                inner = [x['s68'] for x in b if abs(x['center']) < 16]
                outer = [x for x in b if abs(x['center']) > 16]
                out[foot][f'{ch}_{v}'] = dict(inner_16=[min(inner), max(inner)],
                                              outer_4=[min(x['s68'] for x in outer), max(x['s68'] for x in outer)] if outer else None,
                                              outer_n=[x['n'] for x in outer], all=d[ch][v]['s68'])
    return out


def main():
    res = dict(definition='Paper I selection (per_event.npz, interior_good), s68 of theta_fit - theta_ref, no clip; '
                          'cv = map1 cross-validated (Paper I angle), p1 = pass-1 bow block',
               angle=angle_bins(), field={}, gain={})
    for hv in (100, 300, 500, 700, 900, 1000, 1100):
        sub = 'long_run_resist_490V_drift_1000V' if hv == 1000 else f'drift_scan_resist_490V_drift_{hv}V'
        e = rs(sub)
        e.update(drift_HV=hv, E_design_Vcm=hv / (GAP_DESIGN / 10), E_gapA_Vcm=hv / (GAP_A / 10), row=key(sub))
        res['field'][str(hv)] = e
        print('drift', hv, f"{hv / 3.0:.0f}/{hv / 2.819:.0f} V/cm", {v: (e['cv'][v]['n'], round(e['cv'][v]['s68'], 3),
                                                                        round(e['p1'][v]['s68'], 3)) for v in 'xy'})
    for sub in sorted(os.listdir(os.path.join(AC.MAP1, RUN))):
        if not sub.startswith('hv_scan'):
            continue
        V = int(sub.split('resist_')[1].split('V')[0])
        e = rs(sub)
        e.update(resist_V=V, row=key(sub))
        res['gain'][sub] = e
        print(sub, {v: (e['cv'][v]['n'], round(e['cv'][v]['s68'], 3), round(e['p1'][v]['s68'], 3)) for v in 'xy'})
    # Paper I's gain-scan csv (panel b,c rows), for the check
    g = [r for r in csv.DictReader(open(os.path.join(P1OUT, 'gain_scan.csv'))) if r['panel'] == 'b,c']
    res['gain_scan_csv'] = {r['resist_V']: dict(s68_x=float(r['s68_x']), s68_y=float(r['s68_y'])) for r in g}
    json.dump(res, open(os.path.join(HERE, 'results', 'sec7_map.json'), 'w'), indent=1, default=float)
    print(json.dumps(res['angle'], indent=0))


if __name__ == '__main__':
    main()
